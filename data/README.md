# Demonstration inputs and MOT17 reference

No benchmark video or event annotations have been bundled or fabricated.

Official dataset: https://motchallenge.net/data/MOT17/
Full image/annotation archive: https://motchallenge.net/data/MOT17.zip (listed as 5.5 GB).
Annotation-only archive: https://motchallenge.net/data/MOT17Labels.zip (listed as 9.7 MB).
The official page also links raw sequence MP4s, including the approximately 20-second MOT17-02 scene:
https://motchallenge.net/sequenceVideos/MOT17-02-DPM-raw.mp4

The page and its download entries were checked on 12 November 2026. It currently describes the benchmark as an archive with submission/evaluation closed. The development shell could not resolve external download hosts; the video and archive bytes were not downloaded or validated. Links can change. Use `python data/download_demo.py` to try the raw sequence download from your own environment. Inspect the scene for camera stability before selecting a zone. MOT17-05, -10, -11 and -13 are described as moving-camera sequences and are unsuitable for a fixed image-space zone.

MOT17-02 has 600 frames at 30 FPS, 1920x1080, showing pedestrians in a square. DPM/FRCNN/SDP variants share the scene but differ in supplied detections. Our detector uses the raw frames, not those supplied detections. The raw MP4 is convenient for a presentation; use the original `img1`, `gt/gt.txt`, and `seqinfo.ini` for rigorous tracking evaluation. MOT17 labels describe object tracks, not custom zone visits or loitering events. Review original dataset/source usage terms; public access does not imply unrestricted redistribution.

## Self-recorded demonstration (recommended)

Keep the camera fixed and show the floor and feet. Record 25-40 seconds at constant FPS. Use a 3-5 second threshold for a short classroom demo. Include:

1. Walk outside the zone.
2. Enter and leave in less than the threshold.
3. Remain inside for longer than the threshold.
4. Exit visibly, then re-enter and remain again.
5. Have two people in the zone at once.

## Manual event evaluation

Watch the source frame by frame, record entry/exit and missing-visibility intervals for each person, and define the polygon and threshold before inspecting predictions. Mark expected threshold crossings under the documented observed-time rule. Save the clip name, duration, FPS, normalized polygon, threshold, stride and number of labeled events with your labels. Record negative visits too so false alarms can be identified.

Run ZoneGuard, visually match each labeled person/visit to the predicted temporary tracking ID, and fill `event_labels_template.csv` with `event_id,tracking_id,expected_alert_seconds`. Keep an explicit mapping and disclose ID switches; this event evaluation does not measure identity accuracy. If a labeled person has no predicted track, use a distinct unmatched ID to retain the false negative. Never remove undetected events. Evaluate with:

```powershell
.\.venv\Scripts\python.exe evaluate_events.py outputs\RUN\events.csv data\my_event_labels.csv --tolerance 1
```

This performs one-to-one timestamp matching within one second and reports precision, recall and absolute timing error for matched events. Report the tolerance and clip properties. A small clip is a demonstration evaluation, not a loitering benchmark. No manually labeled results are presently claimed.
