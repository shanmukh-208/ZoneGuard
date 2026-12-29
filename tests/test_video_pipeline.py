"""Controlled observation integration checks, NOT detector validation."""
import tempfile
import threading
import unittest
from pathlib import Path
import cv2
import numpy as np
from video_processor import process_video,RunConfig,SourceClock,inspect_video


class ControlledTracker:
    def __init__(self,**kwargs): pass
    def update(self,frame):
        return [dict(box=[40,15,80,80],tracking_id=1,confidence=.9)]


class EmptyTracker(ControlledTracker):
    def update(self,frame): return []


class PipelineTests(unittest.TestCase):
    def test_compact_video_preserves_duration_and_event_time(self):
        with tempfile.TemporaryDirectory() as d:
            result=process_video(self.make_video(d),RunConfig([(0,0),(1,0),(1,1),(0,1)],threshold=1,stride=3,compact_video=True),Path(d)/'out',tracker_factory=ControlledTracker)
            summary=result['summary']
            self.assertEqual(summary['status'],'completed',summary['error'])
            self.assertEqual(summary['frames_read'],25)
            self.assertEqual(summary['frames_written'],9)
            self.assertAlmostEqual(result['events'][0]['video_timestamp_seconds'],1.2)
            output,_=inspect_video(result['video'])
            self.assertEqual(output['total_frames'],9)
            self.assertAlmostEqual(output['duration_seconds'],2.5,places=2)

    def make_video(self,d):
        path=str(Path(d)/'input.avi')
        w=cv2.VideoWriter(path,cv2.VideoWriter_fourcc(*'MJPG'),10,(160,120))
        self.assertTrue(w.isOpened())
        for i in range(25): w.write(np.full((120,160,3),50+i,np.uint8))
        w.release()
        return path

    def test_stride_duration_event_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            path=self.make_video(d)
            result=process_video(path,RunConfig([(0,0),(1,0),(1,1),(0,1)],threshold=1,stride=3),Path(d)/'out',tracker_factory=ControlledTracker)
            s=result['summary']
            self.assertEqual(s['status'],'completed',s['error'])
            self.assertEqual(s['frames_written'],25)
            self.assertEqual(s['inference_frames'],9)
            self.assertAlmostEqual(s['output_duration_seconds'],2.5)
            self.assertEqual(len(result['events']),1)
            self.assertAlmostEqual(result['events'][0]['video_timestamp_seconds'],1.2)
            self.assertTrue(Path(result['evidence'][0]).is_file())
            self.assertEqual(len(result['analytics_images']),2)
            self.assertEqual(len(result['analytics_files']),4)
            self.assertEqual(s['trajectory_analytics']['zone_visits'],1)
            self.assertAlmostEqual(s['trajectory_analytics']['heatmap_observed_person_seconds'],2.4,places=5)
            import zipfile
            with zipfile.ZipFile(result['zip']) as archive:
                self.assertIn('trajectories.csv',archive.namelist())
                self.assertIn('foot_heatmap.jpg',archive.namelist())
            output,_=inspect_video(result['video'])
            self.assertEqual(output['total_frames'],25)
            self.assertAlmostEqual(output['duration_seconds'],2.5,places=2)

    def test_no_detections(self):
        with tempfile.TemporaryDirectory() as d:
            result=process_video(self.make_video(d),RunConfig([(0,0),(1,0),(1,1),(0,1)]),Path(d)/'out',tracker_factory=EmptyTracker)
            self.assertEqual(result['events'],[])
            self.assertEqual(result['summary']['unique_tracking_ids'],0)
            self.assertEqual(result['summary']['status'],'completed')

    def test_cancellation_partial_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            event=threading.Event()
            def progress(s):
                if s['processed']>=1: event.set()
            result=process_video(self.make_video(d),RunConfig([(0,0),(1,0),(1,1),(0,1)]),Path(d)/'out',cancel=event,progress=progress,tracker_factory=EmptyTracker)
            self.assertEqual(result['summary']['status'],'cancelled')
            self.assertEqual(result['summary']['frames_written'],1)
            self.assertTrue(Path(result['zip']).is_file())

    def test_corrupted_video(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'bad.mp4'; path.write_text('broken')
            with self.assertRaises(ValueError): inspect_video(path)

    def test_clock_fallback(self):
        clock=SourceClock(30)
        times=[clock.timestamp(i,0) for i in range(61)]
        self.assertEqual(times[-1],2)
        self.assertEqual(clock.fallback_count,60)

    def test_clock_rejects_vfr(self):
        clock=SourceClock(30); clock.timestamp(0,0)
        with self.assertRaises(ValueError): clock.timestamp(1,1000)


if __name__=='__main__': unittest.main()
