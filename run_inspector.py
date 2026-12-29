"""Read saved observations to explain an individual temporary tracking ID."""
import csv
import json
import math
import uuid
import zipfile
from pathlib import Path

import cv2
import numpy as np


def read_rows(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def resolve_run(path):
    root=Path('outputs').resolve(); folder=Path(path or '').resolve()
    if not folder.is_relative_to(root) or not (folder/'summary.json').is_file():
        raise ValueError('Select a saved ZoneGuard run from outputs.')
    return folder


def saved_runs():
    root=Path('outputs')
    return [str(p.resolve()) for p in sorted(root.glob('*'),reverse=True) if (p/'summary.json').is_file() and (p/'trajectories.csv').is_file()]


def track_options(path):
    folder=resolve_run(path)
    rows=read_rows(folder/'track_statistics.csv')
    rows.sort(key=lambda row:(-float(row['total_inside_seconds']),int(row['tracking_id'])))
    return [str(r['tracking_id']) for r in rows],rows


def observation_gaps(rows, sample_interval):
    gaps=[]
    for a,b in zip(rows,rows[1:]):
        left,right=float(a['timestamp_seconds']),float(b['timestamp_seconds'])
        missing=max(0,round((right-left)/sample_interval)-1)
        if missing:
            gaps.append(dict(last_seen_seconds=left,next_seen_seconds=right,missing_samples=missing,uncredited_interval_seconds=round(right-left,6)))
    return gaps


def inspect_track(path, tracking_id):
    folder=resolve_run(path); tracking_id=str(int(tracking_id))
    summary=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    rows=[r for r in read_rows(folder/'trajectories.csv') if r['tracking_id']==tracking_id]
    rows.sort(key=lambda r:float(r['timestamp_seconds']))
    if not rows: raise ValueError('This ID has no saved trajectory observations.')
    visits=[r for r in read_rows(folder/'visits.csv') if r['tracking_id']==tracking_id]
    interval=summary['configuration']['stride']/summary['metadata']['fps']
    gaps=observation_gaps(rows,interval)
    width,height=summary['metadata']['width'],summary['metadata']['height']
    image=cv2.imread(str(folder/'first_frame.jpg')) if (folder/'first_frame.jpg').is_file() else None
    if image is None: image=np.full((height,width,3),32,np.uint8)
    polygon=np.rint(np.asarray(summary['configuration']['zone'])*[width-1,height-1]).astype(np.int32)
    cv2.polylines(image,[polygon],True,(210,160,65),2)
    for i,row in enumerate(rows):
        point=tuple(round(float(row[k])) for k in ['foot_x','foot_y'])
        inside=row['inside'].lower()=='true'; color=(30,190,240) if inside else (240,170,65)
        cv2.circle(image,point,2,color,-1)
        if i:
            previous=rows[i-1]
            if float(row['timestamp_seconds'])-float(previous['timestamp_seconds'])<=interval*1.5:
                prev=tuple(round(float(previous[k])) for k in ['foot_x','foot_y'])
                cv2.line(image,prev,point,color,2,cv2.LINE_AA)
        if i in [0,len(rows)-1]:
            cv2.putText(image,f"{'Start' if i==0 else 'End'} {float(row['timestamp_seconds']):.2f}s",point,cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),2,cv2.LINE_AA)
    cv2.rectangle(image,(0,0),(width,60),(25,28,32),-1)
    cv2.putText(image,f'ID {tracking_id} | observed trajectory; gaps are disconnected',(12,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(240,240,240),1,cv2.LINE_AA)
    cv2.putText(image,'Amber: inside | Blue: outside | Coordinates in source pixels',(12,47),cv2.FONT_HERSHEY_SIMPLEX,.4,(210,210,210),1,cv2.LINE_AA)
    chart=np.full((420,960,3),(32,28,25),np.uint8)
    duration=summary['output_duration_seconds'] or float(rows[-1]['timestamp_seconds']) or 1
    threshold=float(summary['configuration']['threshold'])
    ymax=max(threshold*1.2,max(float(r['observed_dwell_seconds']) for r in rows)*1.1,1)
    def xy(t,d): return round(65+860*t/duration),round(340-260*d/ymax)
    for gap in gaps:
        x1,_=xy(gap['last_seen_seconds'],0); x2,_=xy(gap['next_seen_seconds'],0)
        cv2.rectangle(chart,(x1,70),(x2,340),(60,45,85),-1)
    # Visit bands show observed spans, not an assertion of unseen continuity.
    for visit in visits:
        x1,_=xy(float(visit['entry_seconds']),0); x2,_=xy(float(visit['last_inside_seconds']),0)
        cv2.rectangle(chart,(x1,350),(max(x1+2,x2),358),(70,170,210),-1)
    for i,row in enumerate(rows):
        p=xy(float(row['timestamp_seconds']),float(row['observed_dwell_seconds']))
        if i and float(row['timestamp_seconds'])-float(rows[i-1]['timestamp_seconds'])<=interval*1.5:
            prev=rows[i-1]; cv2.line(chart,xy(float(prev['timestamp_seconds']),float(prev['observed_dwell_seconds'])),p,(200,230,80),2)
        else: cv2.circle(chart,p,3,(200,230,80),-1)
    _,threshold_y=xy(0,threshold)
    for x in range(65,925,16): cv2.line(chart,(x,threshold_y),(min(x+8,925),threshold_y),(70,90,240),1)
    cv2.line(chart,(65,340),(925,340),(160,160,160),1)
    for t in [0,duration/4,duration/2,duration*.75,duration]:
        x,_=xy(t,0); cv2.putText(chart,f'{t:.1f}',(min(x-8,906),380),cv2.FONT_HERSHEY_SIMPLEX,.42,(220,220,220),1)
    for d in [0,ymax/2,ymax]:
        _,y=xy(0,d); cv2.putText(chart,f'{d:.1f}',(20,y+5),cv2.FONT_HERSHEY_SIMPLEX,.4,(220,220,220),1)
    cv2.putText(chart,f'ID {tracking_id} | observed dwell (s) vs video time (s)',(65,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(240,240,240),1)
    cv2.putText(chart,'Red dashes: threshold | purple: missing interval | amber bar: visit span',(65,52),cv2.FONT_HERSHEY_SIMPLEX,.45,(210,210,210),1)
    directory=folder/'inspections'/f'id{tracking_id}_{uuid.uuid4().hex[:8]}'
    directory.mkdir(parents=True)
    trajectory_path=directory/'trajectory.jpg'; curve_path=directory/'dwell_curve.jpg'
    cv2.imwrite(str(trajectory_path),image); cv2.imwrite(str(curve_path),chart)
    report=dict(tracking_id=tracking_id,run=folder.name,observations=len(rows),visits=visits,missing_intervals=gaps,
                note='No trajectory/dwell line connects missing observations. Missing intervals are uncredited, not observed exits. Visits ending by expiry or video end are censored.')
    (directory/'inspection.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    archive=directory/'inspection.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for file in [trajectory_path,curve_path,directory/'inspection.json']: z.write(file,file.name)
    text=f"**ID {tracking_id}:** {len(rows)} observations, {len(visits)} zone visits, {len(gaps)} internal missing intervals. Lines do not bridge missing observations. Censored visits have no confirmed observed exit."
    return text,[str(trajectory_path),str(curve_path)],visits,gaps,str(archive)
