import json
import tempfile
import unittest
from pathlib import Path

from tracking_study import replay_detections
from video_processor import RunConfig


class TrackingStudyTests(unittest.TestCase):
    def test_retention_comparison_replays_same_boxes(self):
        # Controlled detections, not detector/identity accuracy on real footage.
        with tempfile.TemporaryDirectory() as d:
            cache=Path(d)/'detections.jsonl'
            with cache.open('w') as f:
                for i in range(75):
                    boxes=[[40,20,80,100,.9,0]] if i<15 or i>=60 else []
                    f.write(json.dumps(dict(timestamp_seconds=i/30,detections=boxes))+'\n')
            config=RunConfig([(0,0),(1,0),(1,1),(0,1)])
            short,_,_=replay_detections(cache,config,1,30,(120,160))
            long,_,gaps=replay_detections(cache,config,2,30,(120,160))
            self.assertEqual(short['samples'],long['samples'])
            self.assertEqual(short['unique_tracking_ids'],2)
            self.assertEqual(long['unique_tracking_ids'],1)
            self.assertEqual(gaps[0]['missing_samples'],45)
            self.assertEqual(long['alerts'],0)


if __name__=='__main__': unittest.main()
