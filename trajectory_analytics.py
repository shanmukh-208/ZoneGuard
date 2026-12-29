"""Image-space trajectory measurements and background camera-motion diagnostics.

No real-world speed, intent inference or person re-identification is performed.
"""
import csv
import math
from pathlib import Path

import cv2
import numpy as np


def zone_membership(polygon, point, previous_inside=False, margin=0.0):
    """Signed-distance hysteresis: enter deep inside; exit clearly outside.

    Margin is in source pixels. Zero preserves the original inclusive boundary.
    """
    distance = cv2.pointPolygonTest(polygon, tuple(map(float, point)), True)
    return distance >= (-margin if previous_inside else margin)


class CameraMotionCheck:
    """Shi–Tomasi corners -> Lucas–Kanade flow -> RANSAC affine background fit.

    Excludes observed person boxes. A warning is a diagnostic, not proof of
    camera movement; insufficient background texture is reported as unknown.
    """
    def __init__(self):
        self.previous = None
        self.previous_mask = None
        self.previous_time = None
        self.samples = []
        self.attempts = 0

    def update(self, frame, detections, timestamp):
        if self.previous_time is not None and timestamp-self.previous_time < .5-1e-6:
            return
        scale = min(1.0, 480/frame.shape[1])
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
        mask = np.full(gray.shape, 255, np.uint8)
        for d in detections:
            x1,y1,x2,y2 = np.rint(np.asarray(d['box'])*scale).astype(int)
            cv2.rectangle(mask, (x1-8,y1-8), (x2+8,y2+8), 0, -1)
        if self.previous is not None:
            self.attempts += 1
            points = cv2.goodFeaturesToTrack(self.previous, 250, .015, 8, mask=self.previous_mask)
            if points is not None and len(points) >= 12:
                moved, status, _ = cv2.calcOpticalFlowPyrLK(self.previous, gray, points, None)
                if moved is not None:
                    old = points.reshape(-1,2); new = moved.reshape(-1,2)
                    valid = status.ravel().astype(bool) & np.isfinite(new).all(axis=1)
                    valid &= (new[:,0]>=0) & (new[:,0]<gray.shape[1]) & (new[:,1]>=0) & (new[:,1]<gray.shape[0])
                    # Remove matches ending in a foreground person or outside the image.
                    ix = np.clip(np.nan_to_num(new[:,0]),0,gray.shape[1]-1).astype(int)
                    iy = np.clip(np.nan_to_num(new[:,1]),0,gray.shape[0]-1).astype(int)
                    valid &= (mask[iy,ix] > 0)
                    if valid.sum() >= 12:
                        transform, inliers = cv2.estimateAffinePartial2D(old[valid],new[valid],method=cv2.RANSAC,ransacReprojThreshold=2)
                        if transform is not None and inliers is not None and inliers.sum() >= 12 and inliers.mean() >= .5:
                            h,w=gray.shape
                            anchors=np.array([[0,0],[w,0],[w,h],[0,h],[w/2,h/2]],np.float32)
                            projected=anchors @ transform[:,:2].T + transform[:,2]
                            fraction=float(np.median(np.linalg.norm(projected-anchors,axis=1))/math.hypot(w,h))
                            self.samples.append(dict(timestamp=timestamp,displacement_diagonals=fraction,inlier_fraction=float(inliers.mean())))
        self.previous, self.previous_mask, self.previous_time = gray, mask, timestamp

    def summary(self):
        moving=sum(s['displacement_diagonals'] > .003 for s in self.samples)
        return dict(attempted_pairs=self.attempts,reliable_pairs=len(self.samples),moving_pairs=moving,
                    warning=moving >= 2, max_displacement_diagonals=max((s['displacement_diagonals'] for s in self.samples),default=None),
                    interpretation='Background image motion diagnostic only. Fixed zones and image-space speeds can be unreliable if camera motion is flagged. No polygon stabilization is applied.')


class TrajectoryAnalytics:
    def __init__(self, directory, width, height, stationary_threshold=.01):
        self.directory=Path(directory)
        self.width,self.height=width,height
        self.diagonal=math.hypot(width,height)
        self.stationary_threshold=stationary_threshold
        self.heat=np.zeros((max(1,height//4),max(1,width//4)),np.float32)
        self.tracks={}; self.active={}; self.visits=[]; self.occupancy=[]
        self.file=(self.directory/'trajectories.csv').open('w',newline='',encoding='utf-8')
        self.writer=csv.DictWriter(self.file,fieldnames=['timestamp_seconds','tracking_id','foot_x','foot_y','inside','observed_dwell_seconds','speed_diagonals_per_second','motion_state'])
        self.writer.writeheader()

    def update(self, timestamp, observations, monitor):
        for tid,visit in list(self.active.items()):
            s=monitor.tracks[tid]
            if s.visit_start != visit['entry_seconds']:
                self._end(tid, timestamp, 'observed_exit' if tid in observations and not observations[tid][0] else 'missing_grace_expired')
        self.occupancy.append((timestamp,sum(inside for inside,_ in observations.values())))
        for tid,(inside,point) in observations.items():
            s=monitor.tracks[tid]
            t=self.tracks.setdefault(tid,dict(first=timestamp,last=timestamp,point=point,step=-2,speed=None,path=0.,observed=0.,stationary=0.,samples=0,total_inside=0.))
            adjacent=t['step']==monitor.step-2
            dt=timestamp-t['last']
            motion='warming up'; speed=None
            if adjacent and dt>0:
                distance=math.dist(point,t['point'])/self.diagonal
                instantaneous=distance/dt
                alpha=1-math.exp(-dt/.35)
                speed=instantaneous if t['speed'] is None else t['speed']+alpha*(instantaneous-t['speed'])
                t['path']+=distance; t['observed']+=dt
                motion='stationary' if speed<=self.stationary_threshold else 'moving'
            credited=max(0.,s.total_inside-t['total_inside'])
            if inside:
                if tid not in self.active:
                    self.active[tid]=dict(tracking_id=tid,entry_seconds=s.visit_start,last_inside_seconds=timestamp,observed_dwell_seconds=0.,stationary_inside_seconds=0.,violation=False)
                visit=self.active[tid]
                visit.update(last_inside_seconds=timestamp,observed_dwell_seconds=s.dwell,violation=s.alerted)
                if speed is not None and motion=='stationary':
                    visit['stationary_inside_seconds']+=credited
                    t['stationary']+=credited
                if credited:
                    x=int(np.clip(point[0]/self.width*self.heat.shape[1],0,self.heat.shape[1]-1))
                    y=int(np.clip(point[1]/self.height*self.heat.shape[0],0,self.heat.shape[0]-1))
                    self.heat[y,x]+=credited
            t.update(last=timestamp,point=point,step=monitor.step-1,speed=speed,samples=t['samples']+1,total_inside=s.total_inside)
            self.writer.writerow(dict(timestamp_seconds=round(timestamp,6),tracking_id=tid,foot_x=round(point[0],2),foot_y=round(point[1],2),inside=inside,observed_dwell_seconds=round(s.dwell,6),speed_diagonals_per_second='' if speed is None else round(speed,6),motion_state=motion))

    def _end(self, tid, timestamp, reason):
        visit=self.active.pop(tid)
        visit.update(end_seconds=timestamp,end_reason=reason,censored=reason!='observed_exit')
        self.visits.append(visit)

    def close(self, timestamp, reason):
        for tid in list(self.active): self._end(tid,timestamp,reason)
        self.file.close()

    def export(self, background, polygon):
        def write(name,fields,rows):
            path=self.directory/name
            with path.open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
            return str(path)
        visits=write('visits.csv',['tracking_id','entry_seconds','last_inside_seconds','observed_dwell_seconds','stationary_inside_seconds','violation','end_seconds','end_reason','censored'],self.visits)
        tracks=[]
        for tid,t in self.tracks.items():
            tracks.append(dict(tracking_id=tid,first_seen_seconds=t['first'],last_seen_seconds=t['last'],observations=t['samples'],observed_duration_seconds=t['observed'],path_length_frame_diagonals=t['path'],mean_speed_diagonals_per_second=t['path']/t['observed'] if t['observed'] else 0,total_inside_seconds=t['total_inside'],stationary_inside_seconds=t['stationary']))
        track_file=write('track_statistics.csv',['tracking_id','first_seen_seconds','last_seen_seconds','observations','observed_duration_seconds','path_length_frame_diagonals','mean_speed_diagonals_per_second','total_inside_seconds','stationary_inside_seconds'],tracks)
        occupancy_file=write('occupancy.csv',['timestamp_seconds','observed_people_inside'],[dict(zip(['timestamp_seconds','observed_people_inside'],row)) for row in self.occupancy])
        image=background.copy()
        blurred=cv2.GaussianBlur(self.heat,(0,0),3)
        density=cv2.resize(blurred,(self.width,self.height))
        if density.max()>0:
            normalized=(density/density.max()*255).astype(np.uint8)
            color=cv2.applyColorMap(normalized,cv2.COLORMAP_TURBO)
            alpha=(normalized/255*.7)[...,None]
            image=(image*(1-alpha)+color*alpha).astype(np.uint8)
        cv2.polylines(image,[polygon],True,(255,255,255),2)
        cv2.rectangle(image,(0,0),(self.width,62),(25,30,35),-1)
        cv2.putText(image,'Observed foot-position heatmap inside zone',(12,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
        cv2.putText(image,'Relative observed-time density; uncalibrated image coordinates',(12,48),cv2.FONT_HERSHEY_SIMPLEX,.4,(210,220,230),1,cv2.LINE_AA)
        heat_path=self.directory/'foot_heatmap.jpg'; cv2.imwrite(str(heat_path),image)
        chart=np.full((360,960,3),(35,30,25),np.uint8)
        cv2.putText(chart,'Observed zone occupancy over source-video time',(60,32),cv2.FONT_HERSHEY_SIMPLEX,.65,(240,240,240),1,cv2.LINE_AA)
        cv2.line(chart,(60,300),(920,300),(150,150,150),1)
        cv2.line(chart,(60,60),(60,300),(150,150,150),1)
        maximum=max((n for _,n in self.occupancy),default=0)
        duration=max((t for t,_ in self.occupancy),default=1) or 1
        for n in range(0,maximum+1,max(1,math.ceil(maximum/5))):
            y=round(300-230*n/max(1,maximum))
            cv2.putText(chart,str(n),(30,y+5),cv2.FONT_HERSHEY_SIMPLEX,.45,(200,200,200),1)
        for fraction in [.25,.5,.75]:
            x=round(60+860*fraction)
            cv2.line(chart,(x,300),(x,305),(150,150,150),1)
            cv2.putText(chart,f'{duration*fraction:.1f}',(x-12,322),cv2.FONT_HERSHEY_SIMPLEX,.4,(200,200,200),1)
        points=[]
        for ts,n in self.occupancy:
            p=(round(60+860*ts/duration),round(300-230*n/max(1,maximum)))
            if points: points.append((p[0],points[-1][1]))
            points.append(p)
        if len(points)>1: cv2.polylines(chart,[np.array(points,np.int32)],False,(190,215,60),2)
        cv2.putText(chart,f'0 s                        Video time (seconds)                        {duration:.2f} s',(60,335),cv2.FONT_HERSHEY_SIMPLEX,.5,(220,220,220),1)
        cv2.putText(chart,f'Peak: {maximum} observed IDs',(600,60),cv2.FONT_HERSHEY_SIMPLEX,.5,(220,220,220),1)
        chart_path=self.directory/'occupancy_timeline.jpg'; cv2.imwrite(str(chart_path),chart)
        short=sum(t['last']-t['first']<1 for t in self.tracks.values())
        summary=dict(zone_visits=len(self.visits),peak_observed_occupancy=maximum,short_tracklets_under_one_second=short,tracklets=len(self.tracks),
                     stationary_threshold_diagonals_per_second=self.stationary_threshold,observed_stationary_inside_seconds=sum(t['stationary'] for t in self.tracks.values()),
                     heatmap_observed_person_seconds=float(self.heat.sum()),interpretation='Speeds are frame diagonals/second, smoothed for display. Stationary is a displacement heuristic, not an activity classifier. Short tracklets are a diagnostic, not a measured ID-switch count. Censored visits have no confirmed observed exit.')
        return summary,[str(heat_path),str(chart_path)],[visits,track_file,occupancy_file,str(self.directory/'trajectories.csv')]
