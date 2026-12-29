"""Geometry and observed-time visit state. No detector or UI dependency."""
from dataclasses import dataclass, field
from collections import deque
import math


def validate_zone(points):
    """Return normalized polygon; reject duplicates, intersections and zero area."""
    p = [tuple(map(float, xy)) for xy in points]
    if len(p) < 3 or any(len(xy) != 2 for xy in p):
        raise ValueError("A zone needs at least three vertices.")
    if any(not math.isfinite(v) or not 0 <= v <= 1 for xy in p for v in xy):
        raise ValueError("Zone coordinates must be finite and normalized to [0, 1].")
    if len(set(p)) != len(p):
        raise ValueError("Remove duplicate vertices (do not click the first point twice).")
    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    def on(a,b,c):
        return abs(cross(a,b,c)) < 1e-10 and min(a[0],b[0])-1e-10 <= c[0] <= max(a[0],b[0])+1e-10 and min(a[1],b[1])-1e-10 <= c[1] <= max(a[1],b[1])+1e-10
    def intersect(a,b,c,d):
        return (cross(a,b,c)*cross(a,b,d)<0 and cross(c,d,a)*cross(c,d,b)<0) or on(a,b,c) or on(a,b,d) or on(c,d,a) or on(c,d,b)
    n=len(p)
    for i in range(n):
        for j in range(i+1,n):
            if j == i+1 or (i==0 and j==n-1):
                continue
            if intersect(p[i],p[(i+1)%n],p[j],p[(j+1)%n]):
                raise ValueError("Zone edges intersect. Undo points or clear and redraw.")
    if abs(sum(p[i][0]*p[(i+1)%n][1]-p[(i+1)%n][0]*p[i][1] for i in range(n))) < 1e-7:
        raise ValueError("Zone has zero or negligible area.")
    # Adjacent edges may not reverse and overlap.
    for i in range(n):
        a,b,c=p[i-1],p[i],p[(i+1)%n]
        if abs(cross(a,b,c)) < 1e-10 and ((a[0]-b[0])*(c[0]-b[0])+(a[1]-b[1])*(c[1]-b[1]))>0:
            raise ValueError("Zone edges overlap.")
    return p


def readable_time(seconds):
    ms=round(seconds*1000)
    return f"{ms//3600000:02d}:{ms//60000%60:02d}:{ms//1000%60:02d}.{ms%1000:03d}"


@dataclass
class TrackState:
    last_observed: float | None = None
    last_inside: bool = False
    visit_start: float | None = None
    dwell: float = 0.0
    total_inside: float = 0.0
    alerted: bool = False
    last_step: int = -2
    trajectory: deque = field(default_factory=lambda: deque(maxlen=35))

    def end_visit(self):
        self.last_inside=False
        self.visit_start=None
        self.dwell=0.0
        self.alerted=False


class DwellMonitor:
    """Credit dt only between adjacent sampled observations both inside.

    An absent observation credits no interval, including the interval on return.
    A short gap preserves a visit but pauses its observed-time clock. Expiry
    ends the visit. Scheduled frame skipping is sampling, not a missing detection.
    """
    def __init__(self, threshold=10.0, grace=1.0, zone_name="Monitoring zone"):
        if not math.isfinite(threshold) or threshold<=0 or not math.isfinite(grace) or grace<0:
            raise ValueError("Threshold must be positive; grace must be nonnegative.")
        self.threshold=float(threshold)
        self.grace=float(grace)
        self.zone_name=zone_name
        self.tracks={}
        self.events=[]
        self.step=0
        self.last_timestamp=None

    def update(self, timestamp, observations):
        """observations: {track_id: (inside: bool, (x,y))}. Return new alerts."""
        if not math.isfinite(timestamp) or timestamp<0 or (self.last_timestamp is not None and timestamp<=self.last_timestamp):
            raise ValueError("Observation timestamps must be finite, nonnegative and strictly increasing.")
        self.last_timestamp=timestamp
        new=[]
        for tid,s in self.tracks.items():
            missed = tid not in observations or s.last_step != self.step-1
            if missed and timestamp-s.last_observed>self.grace:
                s.end_visit()
                s.trajectory.clear()
        for tid,(inside,point) in observations.items():
            s=self.tracks.setdefault(int(tid),TrackState())
            if inside:
                if s.visit_start is None:
                    s.visit_start=timestamp
                    s.dwell=0.0
                    s.alerted=False
                elif s.last_inside and s.last_step==self.step-1:
                    dt=timestamp-s.last_observed
                    s.dwell+=dt
                    s.total_inside+=dt
                if s.dwell+1e-9>=self.threshold and not s.alerted:
                    event=dict(event_id=f"EVT-{len(self.events)+1:05d}",event_type="dwell_violation",tracking_id=int(tid),zone_name=self.zone_name,video_timestamp_seconds=round(timestamp,6),readable_timestamp=readable_time(timestamp),dwell_duration_seconds=round(s.dwell,6),evidence_image="")
                    self.events.append(event)
                    new.append(event)
                    s.alerted=True
            else:
                s.end_visit()
            s.last_inside=bool(inside)
            s.last_observed=timestamp
            s.last_step=self.step
            s.trajectory.append(tuple(map(int,point)))
        self.step+=1
        return new
