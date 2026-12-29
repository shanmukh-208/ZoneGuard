import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from scenario_evaluation import SCENARIOS, controlled_scenarios, evaluate_scenario_rows
from run_inspector import inspect_track, observation_gaps, resolve_run
from trajectory_analytics import TrajectoryAnalytics
from zone_logic import DwellMonitor
from video_processor import RunConfig, paint


class WorkbenchTests(unittest.TestCase):
    def test_five_controlled_scenarios(self):
        result=controlled_scenarios()
        self.assertTrue(result['all_passed'])
        self.assertEqual(len(result['scenarios']),5)
        self.assertIn('Synthetic',result['scope'])

    def test_manual_windows_include_unmapped_false_positives(self):
        rows=[dict(scenario='outside_pass',window_start_seconds=0,window_end_seconds=3,tracking_id='',expected_alert_seconds='',reviewed=True)]
        result=evaluate_scenario_rows([dict(tracking_id=9,video_timestamp_seconds=1)],rows)
        self.assertEqual(result['false_positives'],1)
        self.assertFalse(result['scenarios'][0]['negative_scenario_passed'])
        self.assertFalse(result['all_five_reviewed'])

    def test_five_manual_scenarios_one_to_one(self):
        rows=[]; predictions=[]
        data=[('outside_pass',0,1,[]),('short_visit',1,2,[]),('long_visit',2,5,[(1,4)]),('exit_reentry',5,12,[(2,7),(2,11)]),('two_people',12,16,[(3,14),(4,14)])]
        for name,start,end,events in data:
            for tid,expected in events or [('', '')]:
                rows.append(dict(scenario=name,window_start_seconds=start,window_end_seconds=end,tracking_id=str(tid),expected_alert_seconds=expected,reviewed=True))
                if expected!='': predictions.append(dict(tracking_id=str(tid),video_timestamp_seconds=expected))
        result=evaluate_scenario_rows(predictions,rows)
        self.assertTrue(result['all_five_reviewed'])
        self.assertEqual(result['true_positives'],5)
        self.assertEqual(result['precision'],1)

    def test_unreviewed_rows_are_not_successes(self):
        with self.assertRaises(ValueError): evaluate_scenario_rows([], [dict(scenario='outside_pass',reviewed=False)])

    def test_overlapping_scenario_windows_rejected(self):
        rows=[dict(scenario=name,window_start_seconds=0,window_end_seconds=3,expected_alert_seconds='',reviewed=True) for name in ['outside_pass','short_visit']]
        with self.assertRaisesRegex(ValueError,'non-overlapping'): evaluate_scenario_rows([],rows)

    def test_positive_scenario_needs_ground_truth(self):
        rows=[dict(scenario='long_visit',window_start_seconds=0,window_end_seconds=3,expected_alert_seconds='',reviewed=True)]
        with self.assertRaises(ValueError): evaluate_scenario_rows([],rows)

    def test_missed_person_can_be_labelled_without_a_predicted_id(self):
        rows=[dict(scenario='long_visit',window_start_seconds=0,window_end_seconds=4,tracking_id='untracked_A',expected_alert_seconds=2,reviewed=True)]
        result=evaluate_scenario_rows([],rows)
        self.assertEqual(result['false_negatives'],1)
        self.assertEqual(result['recall'],0)

    def test_inspector_distinguishes_sampling_from_missing(self):
        rows=[dict(timestamp_seconds=t) for t in [0,.2,.6,.8]]
        gaps=observation_gaps(rows,.2)
        self.assertEqual(len(gaps),1)
        self.assertEqual(gaps[0]['missing_samples'],1)
        self.assertAlmostEqual(gaps[0]['uncredited_interval_seconds'],.4)

    def test_inspector_exports_visits_gaps_and_images(self):
        Path('outputs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=Path('outputs').resolve()) as directory:
            folder=Path(directory); analytics=TrajectoryAnalytics(folder,160,120)
            monitor=DwellMonitor(threshold=1,grace=2)
            for ts,observations in [(0,{1:(True,(60,60))}),(.5,{1:(True,(60,60))}),(1,{}),(1.5,{1:(True,(70,60))}),(2,{1:(False,(0,0))})]:
                monitor.update(ts,observations); analytics.update(ts,observations,monitor)
            analytics.close(2,'video_end')
            frame=np.zeros((120,160,3),np.uint8)
            analytics.export(frame,np.array([[20,20],[100,20],[100,100]],np.int32))
            cv2.imwrite(str(folder/'first_frame.jpg'),frame)
            summary=dict(metadata=dict(width=160,height=120,fps=2),configuration=dict(zone=[(.1,.1),(.9,.1),(.9,.9)],stride=1,threshold=1),output_duration_seconds=2.5)
            (folder/'summary.json').write_text(json.dumps(summary))
            text,images,visits,gaps,archive=inspect_track(folder,1)
            self.assertEqual(len(gaps),1)
            self.assertEqual(len(visits),1)
            self.assertTrue(all(Path(p).is_file() for p in images+[archive]))
            self.assertIn('Lines do not bridge',text)

    def test_inspection_rejects_paths_outside_outputs(self):
        with self.assertRaises(ValueError): resolve_run('data')

    def test_annotation_defaults_hide_extra_text(self):
        monitor=DwellMonitor(); monitor.update(0,{1:(True,(100,200))})
        detector=[dict(tracking_id=1,box=[80,70,120,200],confidence=.87,motion_state='moving',image_speed=.02)]
        frame=np.zeros((240,400,3),np.uint8); polygon=np.array([[0,0],[300,0],[300,220]],np.int32)
        with patch.object(cv2,'putText',wraps=cv2.putText) as draw:
            paint(frame,polygon,detector,monitor,0)
        labels=[call.args[1] for call in draw.call_args_list]
        self.assertIn('ID 1 | 0.0s',labels)
        self.assertFalse(any('0.87' in s or 'diag/s' in s for s in labels))


if __name__=='__main__': unittest.main()
