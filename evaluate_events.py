"""One-to-one event matching against manually labeled demonstration events.

Label CSV: event_id,tracking_id,expected_alert_seconds. Assign predicted IDs
by visual inspection of annotated video; this evaluates events conditional on
that mapping, not identity accuracy. IDs must never be guessed automatically.
"""
import argparse
import csv
import json
import math
import statistics


def evaluate(predictions,labels,tolerance=1):
    if not math.isfinite(tolerance) or tolerance<0:
        raise ValueError('Tolerance must be finite and nonnegative.')
    errors=[]
    ids={str(row['tracking_id']) for row in predictions+labels}
    for tid in sorted(ids):
        p=sorted(float(row['video_timestamp_seconds']) for row in predictions if str(row['tracking_id'])==tid)
        g=sorted(float(row['expected_alert_seconds']) for row in labels if str(row['tracking_id'])==tid)
        if any(not math.isfinite(t) or t<0 for t in p+g):
            raise ValueError('Event times must be finite and nonnegative.')
        # Time-ordered dynamic programming: maximize one-to-one matches, then
        # minimize absolute timing error. A nearest-first greedy match can
        # incorrectly discard a second valid event when visits are close.
        previous=[(0,0.0,()) for _ in range(len(g)+1)]
        for predicted_time in p:
            current=[(0,0.0,())]
            for j,expected_time in enumerate(g,1):
                choices=[previous[j],current[j-1]]
                delta=predicted_time-expected_time
                if abs(delta)<=tolerance:
                    count,cost,matches=previous[j-1]
                    choices.append((count+1,cost+abs(delta),matches+(delta,)))
                current.append(max(choices,key=lambda item:(item[0],-item[1])))
            previous=current
        errors.extend(previous[-1][2])
    tp=len(errors); fp=len(predictions)-tp; fn=len(labels)-tp
    return dict(labeled_events=len(labels),predicted_events=len(predictions),true_positives=tp,false_positives=fp,false_negatives=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,mean_absolute_timing_error_seconds=statistics.mean(map(abs,errors)) if errors else None,timing_errors_seconds=errors,tolerance_seconds=tolerance,scope="Small demonstration evaluation; manually mapped video tracking IDs, not MOT accuracy or a loitering benchmark.")


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events'); parser.add_argument('labels'); parser.add_argument('--tolerance',type=float,default=1)
    args=parser.parse_args()
    with open(args.events,newline='',encoding='utf-8') as f: predictions=list(csv.DictReader(f))
    with open(args.labels,newline='',encoding='utf-8') as f: labels=list(csv.DictReader(f))
    print(json.dumps(evaluate(predictions,labels,args.tolerance),indent=2))
