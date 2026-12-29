"""Stable export schema, including zero-event runs."""
import csv
import json
from pathlib import Path
import zipfile

EVENT_COLUMNS=["event_id","event_type","tracking_id","zone_name","video_timestamp_seconds","readable_timestamp","dwell_duration_seconds","evidence_image"]


def write_exports(directory, events, summary):
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    csv_path=directory/"events.csv"
    with csv_path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=EVENT_COLUMNS)
        writer.writeheader()
        writer.writerows(events)
    json_path=directory/"summary.json"
    json_path.write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    archive=directory/"zoneguard_outputs.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for file in sorted(directory.rglob("*")):
            if file.is_file() and file != archive:
                z.write(file,file.relative_to(directory))
    return str(csv_path),str(json_path),str(archive)
