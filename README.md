# ZoneGuard

**Computer vision course project · September–December 2026**

ZoneGuard measures how long people are observed inside a polygon drawn on a recorded video. It combines pretrained YOLOv8n person detection, ByteTrack, and a timestamp-based dwell state machine. The local Gradio workbench lets the operator draw a zone, review alerts against annotated footage, and export the evidence for a run.

## Run it

Use Python **3.12** and a short constant-frame-rate video you have permission to process. The CPU setup needs internet for packages and, on first use, pretrained weights.

On Windows, run `setup.cmd` to create the virtual environment and run the tests. Then run `launch.cmd`. The workbench opens on loopback, usually at `http://127.0.0.1:7860`.

For manual setup in Windows PowerShell, run the following commands from the repository root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

1. Upload a stationary-camera clip. On the first-frame preview, draw and close a polygon around the area to monitor.
2. Set a dwell threshold. Start with stride 1 when reviewing timing, or use the fast CPU preset for a quick first pass.
3. Start the analysis, then inspect the annotated video, event table, per-track traces, and occupancy or heatmap views. Download the report files or run ZIP as needed.

For batch processing, supply normalized `[x, y]` vertices and a threshold in seconds:

```powershell
.\.venv\Scripts\python.exe run_video.py path/to/clip.mp4 --zone '[[0.2,0.3],[0.75,0.3],[0.75,0.85],[0.2,0.85]]' --threshold 5
```

The [standalone notebook](submission/ZoneGuard.ipynb) embeds the core modules. It still needs dependencies, model weights, and a video. See [model setup](models/README.md) and [demo inputs](data/README.md) for sources.

## How it works

| Stage | Implementation |
| --- | --- |
| Detect and associate | OpenCV decodes the clip. Pretrained YOLOv8n detects people, and ByteTrack associates boxes into temporary track IDs. |
| Locate and time | The box’s bottom-center is tested against the selected polygon. The state machine uses source-video timestamps and emits one threshold event per visit. |
| Handle gaps | A missing detection pauses observed dwell. A short gap can preserve the visit without crediting the gap or return interval. An observed exit or expired gap ends it. |
| Inspect and export | The app writes annotated video, evidence frames, events, trajectories, visits, occupancy, and a configuration and timing summary. |
| Evaluate | The inspector replays an individual track. The tracking study reuses cached detections when comparing retention settings at a given resolution. Event scoring accepts manually labelled visits. |

For example, with a two-second threshold, inside observations at 0 and 1 seconds credit one second. A missed sample at 2 followed by inside observations at 3 and 4 brings the cumulative observed dwell to two seconds at the 4-second mark, assuming the gap is within the grace period.

## Verification and limits

- The recorded project verification reports **53 modular tests** and **five controlled dwell scenarios**. The synthetic scenarios exercise event logic independently of YOLO and ByteTrack.
- One measured **20-second, 600-frame** fixed-camera preview completed in **7.26 seconds** with the fast CPU preset at 320 px, stride 5, compact video, and camera checking disabled. The output retained the 20-second duration at 6 FPS. Timing depends on the clip, hardware, and preset.
- The [tracking comparison](submission/tracking_comparison.csv) reports throughput and fragmentation indicators on one clip. Temporary track IDs can split across occlusion and should be interpreted as tracklets. The project has no manually labelled real-video dwell precision or recall benchmark.
- The implementation is designed for recorded fixed-camera footage. Sampling, detector misses, and boundary jitter can all affect dwell estimates. Events describe observed time in a zone.

Run the test suite from the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Repository map

| Path | Contents |
| --- | --- |
| `app.py`, `run_video.py` | Gradio and command-line entry points |
| `detector_tracker.py`, `zone_logic.py`, `video_processor.py` | Detection, visit state, and video processing |
| `trajectory_analytics.py`, `run_inspector.py`, `tracking_study.py` | Measurements and inspection tools |
| `evaluate_events.py`, `scenario_evaluation.py`, `tests/` | Label-based scoring and automated checks |
| `data/`, `submission/`, `models/` | Demo instructions, blank worksheets, verified comparison summaries, and notebook |

The project uses [Ultralytics YOLO](https://docs.ultralytics.com/modes/track/), [ByteTrack](https://arxiv.org/abs/2110.06864), and [Gradio](https://www.gradio.app/). [MOT17](https://motchallenge.net/data/MOT17/) served as a source for a short tracking preview. Source footage, detector weights, and generated evidence are obtained or produced locally.
