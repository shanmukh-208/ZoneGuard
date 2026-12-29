import csv
import tempfile
import unittest
from pathlib import Path
from zone_logic import DwellMonitor,validate_zone
from exports import write_exports,EVENT_COLUMNS


def obs(*items):
    return {tid:(inside,(10,20)) for tid,inside in items}


class TimingTests(unittest.TestCase):
    def test_outside_never_alerts(self):
        m=DwellMonitor(2)
        for t in range(10): m.update(t,obs((1,False)))
        self.assertEqual(m.events,[])

    def test_entry_starts_zero(self):
        m=DwellMonitor(2); m.update(5,obs((1,True)))
        self.assertEqual(m.tracks[1].visit_start,5)
        self.assertEqual(m.tracks[1].dwell,0)

    def test_short_visit(self):
        m=DwellMonitor(2)
        m.update(0,obs((1,True))); m.update(1,obs((1,True))); m.update(2,obs((1,False)))
        self.assertEqual(m.events,[])
        self.assertIsNone(m.tracks[1].visit_start)

    def test_exact_threshold_and_deduplication(self):
        m=DwellMonitor(2)
        for t in range(6): m.update(t,obs((1,True)))
        self.assertEqual(len(m.events),1)
        self.assertEqual(m.events[0]['video_timestamp_seconds'],2)
        self.assertEqual(m.events[0]['dwell_duration_seconds'],2)

    def test_exit_reentry_new_alert(self):
        m=DwellMonitor(1)
        for t,inside in enumerate([True,True,True,False,True,True]): m.update(t,obs((1,inside)))
        self.assertEqual(len(m.events),2)
        self.assertEqual(m.tracks[1].total_inside,3)

    def test_independent_ids(self):
        m=DwellMonitor(2)
        m.update(0,obs((1,True),(2,False)))
        m.update(1,obs((1,True),(2,True)))
        m.update(2,obs((1,True),(2,True)))
        self.assertEqual([e['tracking_id'] for e in m.events],[1])
        self.assertEqual(m.tracks[2].dwell,1)

    def test_missing_pauses_including_return(self):
        m=DwellMonitor(2,grace=3)
        m.update(0,obs((1,True))); m.update(1,obs((1,True)))
        m.update(2,{}); m.update(3,obs((1,True)))
        self.assertEqual(m.tracks[1].dwell,1)
        self.assertEqual(m.events,[])
        m.update(4,obs((1,True)))
        self.assertEqual(m.events[0]['video_timestamp_seconds'],4)

    def test_no_alert_while_unobserved(self):
        m=DwellMonitor(1,grace=5)
        m.update(0,obs((1,True))); m.update(.5,obs((1,True))); m.update(4,{})
        self.assertEqual(m.events,[])

    def test_expiry_resets_visit_but_retains_totals(self):
        m=DwellMonitor(2,grace=1)
        m.update(0,obs((1,True))); m.update(.5,obs((1,True))); m.update(2,{})
        self.assertIsNone(m.tracks[1].visit_start)
        self.assertEqual(m.tracks[1].total_inside,.5)
        m.update(3,obs((1,True)))
        self.assertEqual(m.tracks[1].dwell,0)

    def test_expiry_on_return_after_missing_step(self):
        m=DwellMonitor(2,grace=1)
        m.update(0,obs((1,True))); m.update(.1,{}); m.update(2,obs((1,True)))
        self.assertEqual(m.tracks[1].visit_start,2)

    def test_new_run_clean(self):
        a=DwellMonitor(1); a.update(0,obs((1,True))); a.update(1,obs((1,True)))
        b=DwellMonitor(1)
        self.assertEqual(b.events,[]); self.assertEqual(b.tracks,{})

    def test_sampling_uses_source_time_not_processed_index(self):
        m=DwellMonitor(1,grace=.1)
        for index in [0,15,30]: m.update(index/30,obs((1,True)))
        self.assertEqual(m.events[0]['video_timestamp_seconds'],1)
        self.assertEqual(m.events[0]['dwell_duration_seconds'],1)

    def test_invalid_timestamps(self):
        m=DwellMonitor(); m.update(1,{})
        for t in [1,0,float('nan')]:
            with self.assertRaises(ValueError): m.update(t,{})

    def test_invalid_configuration(self):
        for threshold,grace in [(0,1),(-1,1),(2,-1),(float('inf'),1)]:
            with self.assertRaises(ValueError): DwellMonitor(threshold,grace)


class GeometryExportTests(unittest.TestCase):
    def test_valid_concave_zone(self):
        self.assertEqual(len(validate_zone([(0,0),(1,0),(.4,.4),(1,1),(0,1)])),5)

    def test_invalid_zones(self):
        bad=[[],[(0,0),(1,1)],[(0,0),(.5,.5),(1,1)],[(0,0),(1,1),(0,1),(1,0)],[(0,0),(1,0),(1,1),(0,0)],[(0,0),(2,0),(1,1)],[(0,0),(.8,0),(.4,0),(.4,1)],[(0,0),(float('nan'),0),(1,1)]]
        for points in bad:
            with self.subTest(points=points):
                with self.assertRaises(ValueError): validate_zone(points)

    def test_empty_export_has_headers_and_zip(self):
        import zipfile
        with tempfile.TemporaryDirectory() as d:
            csv_path,json_path,archive=write_exports(d,[],{'status':'completed'})
            with open(csv_path,newline='',encoding='utf-8') as f:
                reader=csv.DictReader(f)
                self.assertEqual(reader.fieldnames,EVENT_COLUMNS); self.assertEqual(list(reader),[])
            self.assertTrue(Path(json_path).exists())
            with zipfile.ZipFile(archive) as z: self.assertEqual(set(z.namelist()),{'events.csv','summary.json'})


if __name__=='__main__': unittest.main()
