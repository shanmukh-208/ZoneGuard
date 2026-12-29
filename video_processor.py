"""UI-independent decoding, tracking, annotations and run exports."""
from dataclasses import dataclass, asdict
from pathlib import Path
from datetime import datetime
import importlib.metadata
import math
import os
import platform
import shutil
import subprocess
import time
import uuid
import cv2
import numpy as np
from zone_logic import DwellMonitor, validate_zone, readable_time
from exports import write_exports
from trajectory_analytics import TrajectoryAnalytics, CameraMotionCheck, zone_membership


def inspect_video(path, fps_override=None):
    if not path or not Path(path).is_file():
        raise ValueError("Upload a local video first.")
    cap=cv2.VideoCapture(str(path))
    try:
        ok,frame=cap.read()
        if not cap.isOpened() or not ok or frame is None:
            raise ValueError("Video cannot be decoded. Try exporting an H.264 MP4 using your video editor.")
        reported=float(cap.get(cv2.CAP_PROP_FPS))
        fps=float(fps_override) if fps_override else reported
        if not math.isfinite(fps) or not 0.1 <= fps <= 240:
            raise ValueError("Video has invalid FPS metadata. Supply a known source FPS override in Advanced settings and reload.")
        reported_count=float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        count=int(reported_count) if math.isfinite(reported_count) and reported_count>0 else 0
        h,w=frame.shape[:2]
        return dict(width=w,height=h,fps=fps,reported_fps=reported if math.isfinite(reported) else None,total_frames=count,duration_seconds=count/fps if count else None,fps_override=bool(fps_override)),frame
    finally:
        cap.release()


class SourceClock:
    """Use decoder PTS when consistent with CFR; otherwise source frame/FPS.

    The CFR output is intentional. Variable-frame-rate sources are rejected when
    monotonic PTS diverge materially; transcode to CFR before analysis.
    """
    def __init__(self,fps):
        if not math.isfinite(fps) or fps<=0: raise ValueError("Invalid source FPS")
        self.fps=fps
        self.last=-1.0
        self.fallback_count=0
        self.previous_pts=None

    def timestamp(self,index,pts_ms):
        expected=index/self.fps
        pts=pts_ms/1000
        increasing=math.isfinite(pts) and pts>=0 and (self.previous_pts is None or pts>self.previous_pts)
        if increasing and abs(pts-expected)>max(.25,3/self.fps):
            raise ValueError("Source timestamps disagree with FPS (possibly variable-frame-rate). Export a constant-frame-rate MP4 before analysis.")
        reliable=increasing and abs(pts-expected)<.5/self.fps and pts>self.last
        value=pts if reliable else expected
        if not reliable: self.fallback_count+=1
        if math.isfinite(pts): self.previous_pts=pts
        if value<=self.last: value=expected
        if value<=self.last: raise ValueError("Non-monotonic video timeline")
        self.last=value
        return value


@dataclass
class RunConfig:
    zone: list
    zone_name: str="Monitoring zone"
    threshold: float=10
    confidence: float=.3
    resolution: int=640
    stride: int=1
    grace: float=1
    fps_override: float | None=None
    boundary_margin: float=0.0
    stationary_threshold: float=.01
    camera_check: bool=True
    tracker_retention: float=2.0
    show_confidence: bool=False
    show_motion: bool=False
    show_trails: bool=True
    emphasize_zone: bool=True
    compact_video: bool=False
    empty_scene_reference: bool=False


def paint(frame, polygon, detections, monitor, timestamp, held=False, config=None):
    config=config or RunConfig([])
    image=frame.copy()
    overlay=image.copy()
    cv2.fillPoly(overlay,[polygon],(115,85,25))
    cv2.addWeighted(overlay,.2,image,.8,0,image)
    cv2.polylines(image,[polygon],True,(220,185,70),2,cv2.LINE_AA)
    label_rects=[]
    # Zone occupants get the clearest labels first.
    ordered=sorted(detections,key=lambda d:not monitor.tracks[d['tracking_id']].last_inside)
    for d in ordered:
        tid=d['tracking_id']; s=monitor.tracks[tid]
        color=(65,85,240) if s.alerted and s.last_inside else (40,185,245) if s.last_inside else (225,155,75)
        x1,y1,x2,y2=map(int,d['box'])
        if config.emphasize_zone and not s.last_inside: color=(150,140,120)
        cv2.rectangle(image,(x1,y1),(x2,y2),color,2 if s.last_inside else 1)
        point=((x1+x2)//2,y2)
        cv2.circle(image,point,5,color,-1)
        if config.show_trails and len(s.trajectory)>1 and (s.last_inside or not config.emphasize_zone):
            cv2.polylines(image,[np.array(s.trajectory,np.int32)],False,color,2,cv2.LINE_AA)
        label=f"ID {tid} | {s.dwell:.1f}s" if s.last_inside or not config.emphasize_zone else f"ID {tid}"
        if config.show_confidence: label+=f" | {d['confidence']:.2f}"
        if s.alerted and s.last_inside: label+=' ALERT'
        if config.show_motion and 'motion_state' in d:
            label+=f" | {d['motion_state']}"
            if d.get('image_speed') is not None: label+=f" {d['image_speed']:.3f} diag/s"
        scale=.44 if s.last_inside else .38
        (tw,th),base=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,scale,1)
        x=max(0,min(x1,image.shape[1]-tw-8)); y=max(58,min(y1-th-9,image.shape[0]-th-base-8))
        # Try nearby rows before accepting unavoidable overlap in dense scenes.
        candidates=[y]+[max(58,min(y+delta,image.shape[0]-th-base-8)) for delta in [-22,22,-44,44,-66,66]]
        def overlap(candidate):
            rect=(x,candidate,x+tw+8,candidate+th+base+6)
            area=sum(max(0,min(rect[2],r[2])-max(rect[0],r[0]))*max(0,min(rect[3],r[3])-max(rect[1],r[1])) for r in label_rects)
            return area
        chosen=min(candidates,key=overlap)
        rect=(x,chosen,x+tw+8,chosen+th+base+6); label_rects.append(rect)
        if chosen!=y: cv2.line(image,(x+4,chosen+th+base),(max(0,x1),max(58,y1)),color,1)
        cv2.rectangle(image,rect[:2],rect[2:],(24,28,32),-1)
        cv2.putText(image,label,(x+4,chosen+th+2),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
    cv2.rectangle(image,(0,0),(image.shape[1],56),(26,22,17),-1)
    text=f"ZoneGuard  {readable_time(timestamp)} | alerts {len(monitor.events)}"
    cv2.putText(image,text,(12,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(240,240,240),1,cv2.LINE_AA)
    text="Blue: outside | Amber: inside | Red: dwell violation"
    if held: text="Skipped inference: last observation held; timer paused until next sample"
    cv2.putText(image,text,(12,44),cv2.FONT_HERSHEY_SIMPLEX,.42,(200,200,200),1,cv2.LINE_AA)
    return image


def browser_encode(raw, directory, playback_fps=None):
    output=Path(directory)/"annotated.mp4"
    try:
        exe=os.environ.get("IMAGEIO_FFMPEG_EXE") or shutil.which("ffmpeg")
        if not exe:
            import imageio_ffmpeg
            exe=imageio_ffmpeg.get_ffmpeg_exe()
        filters="pad=ceil(iw/2)*2:ceil(ih/2)*2"
        rate=[]
        if playback_fps:
            filters=f"setpts=N/({playback_fps:.12f}*TB),"+filters
            rate=['-r',f'{playback_fps:.12f}']
        result=subprocess.run([exe,"-y","-loglevel","error","-i",str(raw),"-an","-c:v","libx264","-preset","veryfast","-crf","23","-pix_fmt","yuv420p","-vf",filters,*rate,"-movflags","+faststart",str(output)],capture_output=True,text=True,timeout=1800)
        if result.returncode!=0: raise RuntimeError(result.stderr[-500:])
        raw.unlink()
        return str(output),None
    except Exception as e:
        if output.exists(): output.unlink()
        return str(raw),f"Browser H.264 encoding failed: {e}. Download the AVI and play in VLC, or install imageio-ffmpeg and rerun."


def process_video(path, config, output_root="outputs", cancel=None, progress=None, tracker_factory=None):
    """Return actual outputs. cancel is threading.Event; progress receives dicts.

    tracker_factory exists for controlled pipeline tests, never used by the UI.
    Default output writes every source frame. Optional compact output writes
    inference samples only and adjusts H.264 FPS to preserve clip duration.
    Detection and dwell always use the original source timeline; audio omitted.
    """
    config.zone=validate_zone(config.zone)
    if not .1 < config.confidence <= .95: raise ValueError("Confidence must be greater than 0.1 and at most 0.95.")
    if config.stride not in range(1,11): raise ValueError("Stride must be 1 to 10.")
    if not math.isfinite(config.boundary_margin) or not 0<=config.boundary_margin<=50: raise ValueError("Boundary margin must be 0 to 50 source pixels.")
    if not math.isfinite(config.stationary_threshold) or not 0<config.stationary_threshold<=1: raise ValueError("Stationary threshold must be greater than 0 and at most 1 frame diagonal/second.")
    if not math.isfinite(config.tracker_retention) or not 0<=config.tracker_retention<=10: raise ValueError("Tracker retention must be 0 to 10 video seconds.")
    meta,first_frame=inspect_video(path,config.fps_override)
    monitor=DwellMonitor(config.threshold,config.grace,config.zone_name)
    directory=Path(output_root)/(datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8])
    directory.mkdir(parents=True)
    (directory/"evidence").mkdir()
    cv2.imwrite(str(directory/'first_frame.jpg'),first_frame)
    polygon=np.rint(np.array(config.zone)*[meta['width']-1,meta['height']-1]).astype(np.int32)
    analytics=TrajectoryAnalytics(directory,meta['width'],meta['height'],config.stationary_threshold)
    camera=CameraMotionCheck()
    cap=None; writer=None; detections=[]; written=0; processed=0; current_inside=0; output_written=0
    timings=dict(decode_seconds=0.,detection_tracking_seconds=0.,annotation_write_seconds=0.)
    status="completed"; error=None; start=time.perf_counter(); loop_start=start; clock=SourceClock(meta['fps'])
    try:
        if tracker_factory is None:
            from detector_tracker import PersonTracker
            tracker_factory=PersonTracker
        if progress: progress(dict(stage="Loading YOLOv8n and ByteTrack",progress=0,processed=0,inside=0,unique=0,alerts=0,fps=0))
        tracker=tracker_factory(confidence=config.confidence,resolution=config.resolution,sample_fps=meta['fps']/config.stride,grace=config.grace,tracker_retention=config.tracker_retention,empty_scene_reference=config.empty_scene_reference)
        if cancel is not None and cancel.is_set(): status="cancelled"
        cap=cv2.VideoCapture(str(path))
        raw=directory/"annotated_fallback.avi"
        raw_fps=meta['fps']/config.stride if config.compact_video else meta['fps']
        writer=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*"MJPG"),raw_fps,(meta['width'],meta['height']))
        if not writer.isOpened(): raise RuntimeError("OpenCV cannot open the MJPEG video writer. Check disk space and codec installation.")
        loop_start=time.perf_counter()
        while True:
            if cancel is not None and cancel.is_set(): status="cancelled"; break
            tick=time.perf_counter(); ok,frame=cap.read()
            timings['decode_seconds']+=time.perf_counter()-tick
            if not ok: break
            ts=clock.timestamp(written,float(cap.get(cv2.CAP_PROP_POS_MSEC)))
            new=[]
            if written%config.stride==0:
                tick=time.perf_counter(); detections=tracker.update(frame)
                timings['detection_tracking_seconds']+=time.perf_counter()-tick
                observations={}
                for d in detections:
                    x1,y1,x2,y2=d['box']; point=((x1+x2)/2,y2)
                    previous=monitor.tracks.get(d['tracking_id'])
                    # An expired missing track must enter afresh, not inherit the exit margin.
                    prior=bool(previous and previous.last_inside and (previous.last_step==monitor.step-1 or ts-previous.last_observed<=config.grace))
                    inside=zone_membership(polygon,point,prior,config.boundary_margin)
                    observations[d['tracking_id']]=(inside,point)
                new=monitor.update(ts,observations)
                analytics.update(ts,observations,monitor)
                if config.camera_check: camera.update(frame,detections,ts)
                for d in detections:
                    speed=analytics.tracks[d['tracking_id']]['speed']
                    d['motion_state']='warming up' if speed is None else ('stationary' if speed<=config.stationary_threshold else 'moving')
                    d['image_speed']=speed
                current_inside=sum(inside for inside,_ in observations.values())
                processed+=1
            if not config.compact_video or written%config.stride==0:
                tick=time.perf_counter()
                annotated=paint(frame,polygon,detections,monitor,ts,written%config.stride!=0,config)
                for event in new:
                    filename=f"evidence/{event['event_id']}_id{event['tracking_id']}.jpg"
                    if cv2.imwrite(str(directory/filename),annotated): event['evidence_image']=filename
                writer.write(annotated); output_written+=1
                timings['annotation_write_seconds']+=time.perf_counter()-tick
            written+=1
            if progress and (written==1 or written%max(1,round(meta['fps']/2))==0):
                progress(dict(stage="Analyzing video",progress=min(written/meta['total_frames'],1) if meta['total_frames'] else 0,processed=processed,inside=current_inside,unique=len(monitor.tracks),alerts=len(monitor.events),fps=processed/max(time.perf_counter()-loop_start,1e-6)))
        if status=="completed" and meta['total_frames'] and written<meta['total_frames']-1:
            raise RuntimeError(f"Decoding stopped early at frame {written}/{meta['total_frames']}. Partial outputs saved; re-export the source video.")
        if written==0 and status!="cancelled": raise ValueError("No video frames could be processed.")
    except Exception as e:
        status="error"; error=str(e)
    finally:
        if cap is not None: cap.release()
        if writer is not None: writer.release()
        analytics.close(max(clock.last,0),'video_end' if status=='completed' else status)
    analysis_seconds=time.perf_counter()-loop_start
    video=None; warning=None
    if written:
        if progress: progress(dict(stage="Encoding browser video and packaging outputs",progress=written/max(meta['total_frames'],written),processed=processed,inside=current_inside,unique=len(monitor.tracks),alerts=len(monitor.events),fps=processed/max(analysis_seconds,1e-6)))
        tick=time.perf_counter()
        playback_fps=output_written/(written/meta['fps']) if config.compact_video else None
        video,warning=browser_encode(directory/"annotated_fallback.avi",directory,playback_fps)
        timings['encode_seconds']=time.perf_counter()-tick
        if warning and config.compact_video: warning+=' Compact AVI fallback duration may differ by less than one inference sampling interval; exact duration adjustment requires H.264 encoding.'
    versions={}
    for name in ['ultralytics','torch','torchvision','gradio','opencv-python','numpy','pandas','lap','imageio-ffmpeg']:
        try: versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name]="not installed"
    summary=dict(status=status,error=error,codec_warning=warning,input_filename=Path(path).name,metadata=meta,configuration=asdict(config),frames_written=written,inference_frames=processed,people_currently_observed_in_zone=current_inside,unique_tracking_ids=len(monitor.tracks),dwell_violations=len(monitor.events),analysis_seconds=analysis_seconds,processing_fps=processed/max(analysis_seconds,1e-6),source_frames_per_processing_second=written/max(analysis_seconds,1e-6),total_runtime_seconds=time.perf_counter()-start,timestamp_fallback_frames=clock.fallback_count,output_duration_seconds=written/meta['fps'],hardware=dict(platform=platform.platform(),processor=platform.processor(),device="cpu"),versions=versions,tracks={str(tid):dict(last_observed_timestamp=s.last_observed,last_zone_membership=s.last_inside,visit_start=s.visit_start,current_observed_dwell=s.dwell,total_observed_inside_seconds=s.total_inside,alerted_current_visit=s.alerted) for tid,s in monitor.tracks.items()},timing_semantics="Credit only adjacent sampled observations both inside. Pause across missing detections, including return interval. Grace preserves visit, not unobserved time. Boundary counts inside. Output holds annotations on skipped frames; audio omitted.",evaluation="No manual event labels supplied; no event precision, recall or timing accuracy claimed.")
    trajectory_summary,plots,extra_files=analytics.export(first_frame,polygon)
    summary['frames_read']=written
    summary['frames_written']=output_written
    summary['output_fps']=output_written/(written/meta['fps']) if written else None
    summary['stage_timings']=timings
    summary['detector_diagnostics']=getattr(locals().get('tracker'), 'diagnostics',{})
    if config.compact_video: summary['timing_semantics']=summary['timing_semantics'].replace('Output holds annotations on skipped frames; audio omitted.','Compact output saves inference samples; audio omitted.')+' Playback FPS is adjusted to retain clip duration; dwell and CSV timestamps remain on the source timeline. Output is temporally sampled, not equally smooth.'
    summary['trajectory_analytics']=trajectory_summary
    summary['camera_motion']=camera.summary() if config.camera_check else dict(enabled=False)
    summary['timing_semantics']+=f' Boundary hysteresis margin: {config.boundary_margin} source pixels; enter at +margin, exit below -margin.'
    csv_file,json_file,zip_file=write_exports(directory,monitor.events,summary)
    return dict(directory=str(directory),video=video,csv=csv_file,json=json_file,zip=zip_file,events=monitor.events,evidence=[str(directory/e['evidence_image']) for e in monitor.events if e['evidence_image']],summary=summary,analytics_images=plots,analytics_files=extra_files)
