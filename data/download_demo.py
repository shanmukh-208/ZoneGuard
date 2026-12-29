"""Download the official small MOT17-02 raw sequence video on demand.

This is a visual demo video, not a replacement for MOT17 images and gt files.
No custom zone/event ground truth is included. Review source terms before use.
"""
from pathlib import Path
from urllib.request import urlopen
import shutil


if __name__=='__main__':
    destination=Path(__file__).parent/'MOT17-02-raw.mp4'
    if destination.exists(): raise SystemExit(f'Already exists: {destination}')
    temp=destination.with_suffix('.part')
    try:
        with urlopen('https://motchallenge.net/sequenceVideos/MOT17-02-DPM-raw.mp4',timeout=60) as response,temp.open('wb') as f:
            shutil.copyfileobj(response,f)
        temp.replace(destination)
        print('Saved',destination)
    except Exception as e:
        if temp.exists(): temp.unlink()
        raise SystemExit(f'Download unavailable: {e}. Upload a self-recorded clip, or visit https://motchallenge.net/data/MOT17/')
