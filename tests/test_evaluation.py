import unittest
from evaluate_events import evaluate


class EvaluationTests(unittest.TestCase):
    def test_one_prediction_cannot_match_two_labels(self):
        result=evaluate([dict(tracking_id=1,video_timestamp_seconds=2)],
                        [dict(tracking_id=1,expected_alert_seconds=2),dict(tracking_id=1,expected_alert_seconds=2.1)],.2)
        self.assertEqual(result['true_positives'],1)
        self.assertEqual(result['false_negatives'],1)

    def test_time_order_matching_retains_two_events(self):
        result=evaluate([dict(tracking_id=1,video_timestamp_seconds=t) for t in [1,2]],
                        [dict(tracking_id=1,expected_alert_seconds=t) for t in [.2,1.3]],1)
        self.assertEqual(result['true_positives'],2)
        self.assertAlmostEqual(result['mean_absolute_timing_error_seconds'],.75)

    def test_empty_labels_do_not_invent_recall(self):
        result=evaluate([],[])
        self.assertIsNone(result['precision'])
        self.assertIsNone(result['recall'])


if __name__=='__main__': unittest.main()
