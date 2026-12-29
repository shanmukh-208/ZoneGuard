"""Optional CLI for reproducible runs independent of the dashboard."""
import argparse
import json
from video_processor import RunConfig,process_video


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('video')
    parser.add_argument('--zone',required=True,help='JSON list of normalized [x,y] vertices')
    parser.add_argument('--threshold',type=float,default=10)
    parser.add_argument('--stride',type=int,default=1)
    parser.add_argument('--resolution',type=int,default=640)
    parser.add_argument('--confidence',type=float,default=.3)
    parser.add_argument('--grace',type=float,default=1)
    args=parser.parse_args()
    config=RunConfig(json.loads(args.zone),threshold=args.threshold,stride=args.stride,resolution=args.resolution,confidence=args.confidence,grace=args.grace)
    result=process_video(args.video,config,progress=lambda x:print(f"{x['stage']} | {x['progress']:.0%} | {x['fps']:.2f} inference frames/s",flush=True))
    print(json.dumps(result['summary'],indent=2))
    print('Outputs:',result['directory'])
    if result['summary']['status']=='error': raise SystemExit(1)
