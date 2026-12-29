import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from trajectory_analytics import CameraMotionCheck, TrajectoryAnalytics, zone_membership
from zone_logic import DwellMonitor


class AnalyticsTests(unittest.TestCase):
    def test_boundary_hysteresis(self):
        p=np.array([[10,10],[90,10],[90,90],[10,90]],np.int32)
        self.assertFalse(zone_membership(p,(11,50),False,3))
        self.assertTrue(zone_membership(p,(14,50),False,3))
        self.assertTrue(zone_membership(p,(8,50),True,3))
        self.assertFalse(zone_membership(p,(6,50),True,3))
        self.assertTrue(zone_membership(p,(10,50),False,0))

    def test_gap_pauses_motion_heatmap_and_preserves_visit(self):
        with tempfile.TemporaryDirectory() as d:
            analytics=TrajectoryAnalytics(d,160,120)
            monitor=DwellMonitor(threshold=1,grace=2)
            for ts,obs in [(0,{1:(True,(60,60))}),(.5,{1:(True,(60,60))}),(1,{}),(1.5,{1:(True,(60,60))}),(2,{1:(True,(60,60))}),(2.5,{1:(False,(10,10))})]:
                monitor.update(ts,obs); analytics.update(ts,obs,monitor)
            analytics.close(2.5,'video_end')
            stats,images,files=analytics.export(np.zeros((120,160,3),np.uint8),np.array([[20,20],[100,20],[100,100]],np.int32))
            self.assertAlmostEqual(stats['heatmap_observed_person_seconds'],1)
            self.assertAlmostEqual(stats['observed_stationary_inside_seconds'],1)
            self.assertEqual(stats['zone_visits'],1)
            self.assertFalse(analytics.visits[0]['censored'])
            self.assertEqual(analytics.visits[0]['end_reason'],'observed_exit')
            self.assertTrue(all(Path(p).is_file() for p in images+files))
            with open(Path(d)/'trajectories.csv',newline='') as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(rows[2]['speed_diagonals_per_second'],'')

    def test_expired_and_reentered_visits_stay_separate(self):
        with tempfile.TemporaryDirectory() as d:
            a=TrajectoryAnalytics(d,100,100); m=DwellMonitor(grace=.5)
            for ts,obs in [(0,{1:(True,(50,50))}),(1,{}),(2,{1:(True,(50,50))})]:
                m.update(ts,obs); a.update(ts,obs,m)
            a.close(2,'video_end')
            self.assertEqual(len(a.visits),2)
            self.assertEqual(a.visits[0]['end_reason'],'missing_grace_expired')
            self.assertTrue(all(v['censored'] for v in a.visits))

    def test_normalized_speed_uses_source_time(self):
        with tempfile.TemporaryDirectory() as d:
            a=TrajectoryAnalytics(d,300,400); m=DwellMonitor(grace=0)
            for ts,x in [(0,50),(2,150)]:
                obs={1:(True,(x,50))}; m.update(ts,obs); a.update(ts,obs,m)
            self.assertAlmostEqual(a.tracks[1]['speed'],.1)
            a.close(2,'video_end')

    def test_no_tracks_exports_valid_empty_files(self):
        with tempfile.TemporaryDirectory() as d:
            a=TrajectoryAnalytics(d,160,120); a.close(0,'cancelled')
            stats,images,files=a.export(np.zeros((120,160,3),np.uint8),np.array([[0,0],[50,0],[50,50]],np.int32))
            self.assertEqual(stats['zone_visits'],0)
            self.assertEqual(stats['peak_observed_occupancy'],0)
            self.assertTrue(all(Path(p).stat().st_size>0 for p in images+files))

    def test_optical_flow_static_and_shifted_background(self):
        rng=np.random.default_rng(42)
        frame=rng.integers(0,256,(240,400,3),dtype=np.uint8)
        static=CameraMotionCheck(); moving=CameraMotionCheck()
        for i in range(3):
            static.update(frame,[],i*.5)
            shifted=cv2.warpAffine(frame,np.float32([[1,0,i*6],[0,1,0]]),(400,240))
            moving.update(shifted,[],i*.5)
        self.assertGreater(static.summary()['reliable_pairs'],0)
        self.assertFalse(static.summary()['warning'])
        self.assertTrue(moving.summary()['warning'])

    def test_textureless_camera_check_is_unknown(self):
        c=CameraMotionCheck()
        for ts in [0,.5,1]: c.update(np.zeros((120,160,3),np.uint8),[],ts)
        self.assertEqual(c.summary()['reliable_pairs'],0)
        self.assertIsNone(c.summary()['max_displacement_diagonals'])


if __name__=='__main__': unittest.main()
