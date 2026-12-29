"""Reproducible tracking comparison: cache detections; vary one setting at a time."""
import csv
import hashlib
import json
import time
import uuid
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from detector_tracker import PersonTracker
from video_processor import inspect_video, SourceClock
from zone_logic import DwellMonitor, validate_zone
from trajectory_analytics import zone_membership


def sha256_file(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): digest.update(block)
    return digest.hexdigest()


def replay_detections(cache_path, config, retention, sample_fps, shape):
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    args=SimpleNamespace(track_high_thresh=config.confidence,track_low_thresh=.1,new_track_thresh=config.confidence,
                         track_buffer=max(1,round(retention*sample_fps)),match_thresh=.8,fuse_score=True)
    tracker=BYTETracker(args,frame_rate=30)
    monitor=DwellMonitor(config.threshold,config.grace,config.zone_name)
    polygon=np.rint(np.array(config.zone)*[shape[1]-1,shape[0]-1]).astype(np.int32)
    stats={}; gaps=[]; samples=0
    start=time.perf_counter()
    with Path(cache_path).open(encoding='utf-8') as f:
        for line in f:
            sample=json.loads(line); ts=sample['timestamp_seconds']
            boxes=Boxes(np.asarray(sample['detections'],dtype=np.float32).reshape(-1,6),shape)
            tracks=tracker.update(boxes)
            observations={}
            for row in tracks:
                tid=int(row[4]); point=(float((row[0]+row[2])/2),float(row[3]))
                previous=monitor.tracks.get(tid)
                prior=bool(previous and previous.last_inside and (previous.last_step==monitor.step-1 or ts-previous.last_observed<=config.grace))
                inside=zone_membership(polygon,point,prior,config.boundary_margin)
                observations[tid]=(inside,point)
                if tid not in stats: stats[tid]=dict(tracking_id=tid,first_seconds=ts,last_seconds=ts,observations=0,last_sample=samples)
                state=stats[tid]
                if samples-state['last_sample']>1:
                    gaps.append(dict(tracking_id=tid,last_seen_seconds=state['last_seconds'],next_seen_seconds=ts,missing_samples=samples-state['last_sample']-1))
                state.update(last_seconds=ts,observations=state['observations']+1,last_sample=samples)
            monitor.update(ts,observations); samples+=1
    elapsed=time.perf_counter()-start
    short=sum(s['last_seconds']-s['first_seconds']<1 for s in stats.values())
    rows=[dict(tracking_id=s['tracking_id'],first_seconds=s['first_seconds'],last_seconds=s['last_seconds'],span_seconds=s['last_seconds']-s['first_seconds'],observations=s['observations']) for s in stats.values()]
    metrics=dict(unique_tracking_ids=len(stats),short_tracklets=short,short_tracklet_fraction=short/len(stats) if stats else None,
                 internal_missing_intervals=len(gaps),alerts=len(monitor.events),association_seconds=elapsed,samples=samples)
    return metrics,rows,gaps


def compare_tracking(path, config, max_seconds=20, output_root='outputs/studies', progress=None, cancel=None):
    if not np.isfinite(max_seconds) or not 1<=max_seconds<=120: raise ValueError('Study duration must be 1 to 120 source seconds.')
    config.zone=validate_zone(config.zone)
    if not np.isfinite(config.confidence) or not .1<config.confidence<=.95: raise ValueError('Confidence must be greater than 0.1 and at most 0.95.')
    if config.stride not in range(1,11): raise ValueError('Stride must be 1 to 10.')
    DwellMonitor(config.threshold,config.grace,config.zone_name)
    meta,_=inspect_video(path,config.fps_override)
    directory=Path(output_root)/('study_'+uuid.uuid4().hex[:10]); directory.mkdir(parents=True)
    report=dict(input_filename=Path(path).name,input_sha256=sha256_file(path),metadata=meta,
                configuration=dict(vars(config)),max_seconds=max_seconds,
                scope='Same clip and sampling, resolution 480/640 and retention 1/2 seconds. Within a resolution, both trackers replay exactly the same cached detections. Counts are diagnostics, not identity accuracy; fewer IDs can also mean missed detections or incorrect merges.',results=[],detection_caches={})
    weights=Path('models/yolov8n.pt')
    if weights.is_file(): report['weights_sha256']=sha256_file(weights)
    status='completed'
    try:
        for resolution in [480,640]:
            if cancel is not None and cancel.is_set(): status='cancelled'; break
            detector=PersonTracker(config.confidence,resolution,meta['fps']/config.stride,config.grace,2,empty_scene_reference=config.empty_scene_reference)
            cache=directory/f'detections_{resolution}.jsonl'
            capture=cv2.VideoCapture(str(path)); count=0; samples=0
            clock=SourceClock(meta['fps']); started=time.perf_counter()
            try:
                with cache.open('w',encoding='utf-8') as f:
                    while count/meta['fps']<max_seconds:
                        if cancel is not None and cancel.is_set(): status='cancelled'; break
                        ok,frame=capture.read()
                        if not ok: break
                        timestamp=clock.timestamp(count,float(capture.get(cv2.CAP_PROP_POS_MSEC)))
                        if count%config.stride==0:
                            boxes=detector.detect(frame)
                            f.write(json.dumps(dict(frame_index=count,timestamp_seconds=timestamp,detections=boxes.data.tolist()))+'\n')
                            samples+=1
                        count+=1
                        if progress and count%30==0: progress(f'Detecting at {resolution}px: {count} source frames; identical detections will be replayed for both retention settings.')
            finally: capture.release()
            detection_seconds=time.perf_counter()-started
            if status=='cancelled': break
            if samples==0: raise ValueError('No inference samples in study clip.')
            report['detection_caches'][str(resolution)]=dict(filename=cache.name,sha256=sha256_file(cache),samples=samples,source_frames=count)
            expected_frames=min(round(max_seconds*meta['fps']),meta['total_frames'] or count)
            if count<expected_frames-1: raise ValueError('Study source decoding stopped early; comparison aborted.')
            for retention in [1.,2.]:
                if cancel is not None and cancel.is_set(): status='cancelled'; break
                if progress: progress(f'Replaying {resolution}px detections with {retention:g}s lost-ID retention.')
                metrics,tracklets,gaps=replay_detections(cache,config,retention,meta['fps']/config.stride,(meta['height'],meta['width']))
                item=dict(resolution=resolution,retention_seconds=retention,detection_seconds=detection_seconds,
                          combined_samples_per_second=samples/max(detection_seconds+metrics['association_seconds'],1e-6),**metrics)
                report['results'].append(item)
                for suffix,rows,fields in [('tracklets',tracklets,['tracking_id','first_seconds','last_seconds','span_seconds','observations']),('gaps',gaps,['tracking_id','last_seen_seconds','next_seen_seconds','missing_samples'])]:
                    with (directory/f'{resolution}_{retention:g}s_{suffix}.csv').open('w',newline='',encoding='utf-8') as f:
                        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    except Exception as e:
        report['error']=str(e); status='error'
    report['status']=status
    (directory/'comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (directory/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        fields=['resolution','retention_seconds','unique_tracking_ids','short_tracklets','short_tracklet_fraction','internal_missing_intervals','alerts','combined_samples_per_second','detection_seconds','association_seconds','samples']
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(report['results'])
    archive=directory/'tracking_study.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for file in directory.iterdir():
            if file!=archive: z.write(file,file.name)
    return report,[str(directory/'comparison.csv'),str(directory/'comparison.json'),str(archive)]
