"""Pretrained YOLOv8n + an explicit, fresh Ultralytics ByteTrack per run."""
import os
import cv2
import numpy as np
from pathlib import Path
from types import SimpleNamespace


def align_empty_reference(reference,frame):
    """Compensate small image translations and global brightness for comparison.

    This aligns the background verifier only, not the monitoring polygon.
    Large motion/weak correlation is unknown and must not suppress people.
    """
    h,w=frame.shape[:2]; size=(min(320,w),max(1,round(h*min(320,w)/w)))
    original=cv2.resize(reference,size); current=cv2.resize(frame,size)
    a=cv2.cvtColor(original,cv2.COLOR_BGR2GRAY).astype(np.float32)
    b=cv2.cvtColor(current,cv2.COLOR_BGR2GRAY).astype(np.float32)
    shift,response=cv2.phaseCorrelate(a,b)
    if not np.isfinite([*shift,response]).all() or response<.3 or abs(shift[0])>size[0]*.12 or abs(shift[1])>size[1]*.12:
        return None
    transform=np.float32([[1,0,shift[0]*w/size[0]],[0,1,shift[1]*h/size[1]]])
    aligned=cv2.warpAffine(reference,transform,(w,h),borderMode=cv2.BORDER_REPLICATE)
    offset=np.median(current.astype(np.float32)-cv2.resize(aligned,size),axis=(0,1))
    return np.clip(aligned.astype(np.float32)+offset,0,255).astype(np.uint8)


def person_candidates(rows, frame, reference=None):
    """Class filtering, duplicate suppression, optional fixed empty-scene check.

    The reference check is an image-change heuristic, not semantic proof of a
    person. It is invalid if the reference contains people or the camera moves.
    """
    rows=np.asarray(rows,dtype=np.float32).reshape(-1,6)
    people=rows[rows[:,5]==0]
    people=people[np.argsort(-people[:,4],kind='stable')]
    kept=[]; duplicate_rejections=0; reference_rejections=0
    for box in people:
        duplicate=False
        for other in kept:
            left,top=np.maximum(box[:2],other[:2]); right,bottom=np.minimum(box[2:4],other[2:4])
            intersection=max(0,right-left)*max(0,bottom-top)
            area=max(0,box[2]-box[0])*max(0,box[3]-box[1])
            other_area=max(0,other[2]-other[0])*max(0,other[3]-other[1])
            if intersection/max(area+other_area-intersection,1e-6)>.5:
                duplicate=True; break
        if duplicate: duplicate_rejections+=1; continue
        if reference is not None:
            h,w=frame.shape[:2]
            x1,y1,x2,y2=np.rint(box[:4]).astype(int)
            x1,x2=np.clip([x1,x2],0,w); y1,y2=np.clip([y1,y2],0,h)
            if x2<=x1 or y2<=y1: continue
            current=cv2.GaussianBlur(frame[y1:y2,x1:x2],(5,5),0)
            original=cv2.GaussianBlur(reference[y1:y2,x1:x2],(5,5),0)
            changed=np.max(cv2.absdiff(current,original),axis=2)>25
            if changed.mean()<.18:
                reference_rejections+=1; continue
        kept.append(box)
    return np.asarray(kept,dtype=np.float32).reshape(-1,6),dict(duplicate_rejections=duplicate_rejections,reference_rejections=reference_rejections)

# Keep model settings and downloaded files within this project.
os.environ.setdefault("YOLO_CONFIG_DIR",str(Path.cwd()/".yolo"))
os.environ.setdefault("YOLO_AUTOINSTALL","false")


class PersonTracker:
    def __init__(self, confidence=.3, resolution=640, sample_fps=30, grace=1, tracker_retention=2,empty_scene_reference=False):
        from ultralytics import YOLO
        from ultralytics.trackers.byte_tracker import BYTETracker
        weights=Path("models/yolov8n.pt")
        weights.parent.mkdir(exist_ok=True)
        try:
            self.model=YOLO(str(weights))
        except Exception as e:
            raise RuntimeError("Could not load YOLOv8n. First use requires internet to download weights. Download yolov8n.pt from https://github.com/ultralytics/assets/releases and place it in models/, then retry. " + str(e)) from e
        # Identity association can retain lost tracks longer than the dwell visit.
        # This never credits invisible dwell time or joins already-expired visits.
        args=SimpleNamespace(track_high_thresh=float(confidence),track_low_thresh=.1,new_track_thresh=float(confidence),track_buffer=max(1,round(tracker_retention*sample_fps)),match_thresh=.8,fuse_score=True)
        self.tracker=BYTETracker(args,frame_rate=30)
        self.confidence=confidence
        self.resolution=int(resolution)
        self.empty_scene_reference=bool(empty_scene_reference)
        self.reference=None
        self.diagnostics=dict(duplicate_rejections=0,reference_rejections=0,unverified_reference_frames=0)

    def detect(self, frame):
        # Retain low-score detections for ByteTrack's second association pass.
        from ultralytics.engine.results import Boxes
        # Explicit None prevents persistent predict overrides retaining classes=[0].
        result=self.model.predict(frame,classes=None,conf=.1,iou=.45,imgsz=self.resolution,device="cpu",verbose=False)[0]
        if self.empty_scene_reference and self.reference is None: self.reference=frame.copy()
        reference=align_empty_reference(self.reference,frame) if self.empty_scene_reference else None
        if self.empty_scene_reference and reference is None: self.diagnostics['unverified_reference_frames']+=1
        rows,counts=person_candidates(result.boxes.data.cpu().numpy(),frame,reference)
        for key,value in counts.items(): self.diagnostics[key]+=value
        return Boxes(rows,frame.shape[:2])

    def associate(self, boxes, frame=None):
        rows=self.tracker.update(boxes,frame)
        return [dict(box=row[:4].tolist(),tracking_id=int(row[4]),confidence=float(row[5])) for row in rows]

    def update(self, frame):
        return self.associate(self.detect(frame),frame)
