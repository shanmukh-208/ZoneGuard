"""Five controlled software scenarios and an independent manual-label workflow."""
import csv
import json
import math
import uuid
from pathlib import Path

from evaluate_events import evaluate
from zone_logic import DwellMonitor


SCENARIOS=['outside_pass','short_visit','long_visit','exit_reentry','two_people']
SCENARIO_COLUMNS=['scenario','window_start_seconds','window_end_seconds','tracking_id','expected_alert_seconds','reviewed']


def controlled_scenarios():
    """Known tracking observations; deliberately bypass detection and association."""
    cases={
        'outside_pass': ([(i*.5,{1:(False,(10,10))}) for i in range(7)],[]),
        'short_visit': ([(0,{1:(False,(10,10))}),(.5,{1:(True,(50,50))}),(1,{1:(True,(50,50))}),(1.5,{1:(False,(10,10))})],[]),
        'long_visit': ([(i*.5,{1:(True,(50,50))}) for i in range(7)],[(1,2.)]),
        'exit_reentry': ([(i*.5,{1:(i!=5,(50,50))}) for i in range(11)],[(1,2.),(1,5.)]),
        'two_people': ([(i*.5,{1:(True,(50,50)),2:(True,(60,60))}) for i in range(7)],[(1,2.),(2,2.)]),
    }
    results=[]
    for name,(samples,expected) in cases.items():
        monitor=DwellMonitor(threshold=2,grace=1)
        for timestamp,observations in samples: monitor.update(timestamp,observations)
        actual=[(e['tracking_id'],e['video_timestamp_seconds']) for e in monitor.events]
        results.append(dict(scenario=name,expected_alerts=expected,actual_alerts=actual,passed=actual==expected))
    return dict(scope='Synthetic tracking observations only; no YOLO/ByteTrack or real-video accuracy is tested.',threshold_seconds=2,all_passed=all(r['passed'] for r in results),scenarios=results)


def evaluate_scenario_rows(predictions, rows, tolerance=1, duration=None):
    """Reviewed rows define disjoint half-open windows on one real clip.

    All predictions in a window are considered, including unmapped/false IDs.
    A blank expected time explicitly means a negative scenario. Several rows
    with identical scenario/window describe re-entry or simultaneous people.
    """
    windows={}; labels={}
    for row in rows:
        reviewed=str(row.get('reviewed','')).strip().lower() in {'true','1','yes'}
        if not reviewed: continue
        scenario=str(row.get('scenario','')).strip()
        if scenario not in SCENARIOS: raise ValueError('Unknown scenario: '+scenario)
        start=float(row['window_start_seconds']); end=float(row['window_end_seconds'])
        if not math.isfinite(start) or not math.isfinite(end) or start<0 or end<=start:
            raise ValueError('Reviewed scenario windows must have 0 <= start < end.')
        if duration is not None and end>duration+1e-6: raise ValueError('Scenario window exceeds the saved video duration.')
        window=(start,end)
        if scenario in windows and windows[scenario]!=window: raise ValueError('Rows in one scenario must share the same time window.')
        windows[scenario]=window
        labels.setdefault(scenario,[])
        expected=row.get('expected_alert_seconds')
        if expected is not None and str(expected).strip() not in {'','None','nan'}:
            expected=float(expected)
            if not math.isfinite(expected) or not start<=expected<end: raise ValueError('Expected alerts must fall within their half-open scenario window.')
            tid=str(row.get('tracking_id','')).strip()
            if not tid: raise ValueError('A positive label needs a visually mapped tracking ID, or an explicit untracked-person label for a missed person.')
            labels[scenario].append(dict(tracking_id=tid,expected_alert_seconds=expected))
    if not windows: raise ValueError('Manually review and complete at least one scenario row first.')
    for name,truth in labels.items():
        pairs=[(r['tracking_id'],r['expected_alert_seconds']) for r in truth]
        if len(set(pairs))!=len(pairs): raise ValueError('Duplicate manual event labels would count one expected alert twice.')
        if name in ['outside_pass','short_visit'] and truth: raise ValueError('Outside-pass and short-visit scenarios should have no expected dwell alerts.')
        if name=='long_visit' and not truth: raise ValueError('A reviewed long-visit scenario needs an expected alert.')
        if name=='exit_reentry' and len(truth)<2: raise ValueError('Exit/re-entry evaluation needs at least two expected alert times.')
        if name=='two_people' and len({r['tracking_id'] for r in truth})<2: raise ValueError('Two-person evaluation needs two distinct mapped IDs or explicit missed-person labels.')
    for prediction in predictions:
        timestamp=float(prediction['video_timestamp_seconds'])
        if not math.isfinite(timestamp) or timestamp<0: raise ValueError('Prediction timestamps must be finite and nonnegative.')
    names=list(windows)
    for i,name in enumerate(names):
        for other in names[i+1:]:
            if max(windows[name][0],windows[other][0])<min(windows[name][1],windows[other][1]):
                raise ValueError('Different scenarios must have non-overlapping time windows to avoid counting one alert twice.')
    results=[]; tp=fp=fn=0; absolute_errors=[]; assigned=0
    for name in SCENARIOS:
        if name not in windows:
            results.append(dict(scenario=name,status='not reviewed')); continue
        start,end=windows[name]
        selected=[p for p in predictions if start<=float(p['video_timestamp_seconds'])<end]
        measured=evaluate(selected,labels[name],tolerance)
        tp+=measured['true_positives']; fp+=measured['false_positives']; fn+=measured['false_negatives']
        absolute_errors.extend(abs(e) for e in measured['timing_errors_seconds']); assigned+=len(selected)
        results.append(dict(scenario=name,status='reviewed',window_start_seconds=start,window_end_seconds=end,negative_scenario_passed=(not selected) if not labels[name] else None,**measured))
    return dict(scope='Manual scenario evaluation on the selected clip, conditional on visual ID mapping. Unreviewed periods are excluded; not a MOT benchmark.',
                reviewed_scenarios=len(windows),all_five_reviewed=len(windows)==5,unassigned_predictions=len(predictions)-assigned,
                true_positives=tp,false_positives=fp,false_negatives=fn,precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,mean_absolute_timing_error_seconds=sum(absolute_errors)/len(absolute_errors) if absolute_errors else None,
                scenarios=results)


def save_scenario_evaluation(run_folder, rows, tolerance=1):
    folder=Path(run_folder)
    with (folder/'events.csv').open(newline='',encoding='utf-8-sig') as f: predictions=list(csv.DictReader(f))
    summary=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    result=evaluate_scenario_rows(predictions,rows,tolerance,summary['output_duration_seconds'])
    result.update(run=folder.name,configuration=summary['configuration'],input_filename=summary['input_filename'])
    directory=folder/'evaluations'/uuid.uuid4().hex[:8]; directory.mkdir(parents=True)
    labels_path=directory/'manual_scenario_labels.csv'
    with labels_path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=SCENARIO_COLUMNS); writer.writeheader(); writer.writerows(rows)
    result_path=directory/'evaluation.json'; result_path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result,[str(labels_path),str(result_path)]
