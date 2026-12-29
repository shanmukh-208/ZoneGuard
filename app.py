"""Local Gradio dashboard. Run: python app.py"""
import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED","False")
from pathlib import Path
import queue
import threading
import uuid
import csv
import json
import cv2
import numpy as np
import gradio as gr
from exports import EVENT_COLUMNS
from zone_logic import validate_zone
from video_processor import inspect_video, RunConfig, process_video
from evaluate_events import evaluate
from run_inspector import saved_runs, resolve_run, track_options, inspect_track
from scenario_evaluation import SCENARIOS, SCENARIO_COLUMNS, controlled_scenarios, save_scenario_evaluation
from tracking_study import compare_tracking

ACTIVE={}
ACTIVE_LOCK=threading.Lock()
CSS="""
.gradio-container {max-width:1440px!important; font-family:Inter,Segoe UI,sans-serif!important}
#hero {padding:28px 30px; border:1px solid #29434b; border-radius:18px; background:linear-gradient(120deg,#102d36,#172735);color:#e5f8f7;margin-bottom:20px}
#hero h1 {font-size:38px;margin:0;color:#f0fffd} #hero p {color:#b2d7d6}
.stats {display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:10px 0 18px}
.metric {padding:18px;border:1px solid #36525b;border-radius:12px;background:#132e38;color:#c1d9de}
.metric strong {display:block;font-size:28px;color:#f1fffd;margin-bottom:5px}
.note {color:#708894;font-size:13px} footer {display:none!important}
@media(max-width:700px){.stats{grid-template-columns:repeat(2,1fr)}}
"""


def cards(inside=0,unique=0,alerts=0,fps=0):
    values=[(inside,"Currently observed in zone"),(unique,"Unique tracking IDs"),(alerts,"Dwell violations"),(f"{fps:.1f}","Measured inference frames/s")]
    return '<div class="stats">'+''.join(f'<div class="metric"><strong>{v}</strong>{label}</div>' for v,label in values)+'</div>'


def render_zone(state):
    if not state: return None
    image=state['frame'].copy(); h,w=image.shape[:2]
    # Keep the coordinate axis even before the first click: (0, 2).
    p=np.rint(np.asarray(state['points'],dtype=float).reshape(-1,2)*[w-1,h-1]).astype(np.int32)
    if len(p)>=3 and state['closed']:
        overlay=image.copy(); cv2.fillPoly(overlay,[p],(30,165,150)); image=cv2.addWeighted(overlay,.24,image,.76,0)
    if len(p)>1: cv2.polylines(image,[p],state['closed'],(50,220,200),2,cv2.LINE_AA)
    for i,(x,y) in enumerate(p):
        cv2.circle(image,(int(x),int(y)),5,(250,180,35),-1)
        cv2.putText(image,str(i+1),(int(x)+7,int(y)-7),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,230,180),1,cv2.LINE_AA)
    return image


def load_video(path,fps_override):
    try:
        meta,frame=inspect_video(path,fps_override or None)
        # Explicit preview array size: Gradio select indices refer to these pixels.
        scale=min(1,960/meta['width']); preview=cv2.resize(frame,(round(meta['width']*scale),round(meta['height']*scale)))
        state=dict(frame=cv2.cvtColor(preview,cv2.COLOR_BGR2RGB),points=[],closed=False,path=path)
        duration=f"{meta['duration_seconds']:.2f}s" if meta['duration_seconds'] is not None else "unknown duration"
        info=f"**{meta['width']} × {meta['height']}** · {meta['fps']:.3f} FPS · {duration} · {meta['total_frames'] or 'unknown'} frames"
        return state,render_zone(state),info,"Click at least three vertices, then Close polygon.",gr.update(interactive=False)
    except Exception as e:
        return None,None,"Video unavailable",str(e),gr.update(interactive=False)


def select_point(state,evt: gr.SelectData):
    if not state: raise gr.Error("Upload and load a readable video first.")
    if state['closed']: raise gr.Error("Undo or Clear to edit the closed polygon.")
    x,y=evt.index; h,w=state['frame'].shape[:2]
    state['points']=state['points']+[(min(max(x/(w-1),0),1),min(max(y/(h-1),0),1))]
    return state,render_zone(state),f"{len(state['points'])} vertices. Close polygon when ready.",gr.update(interactive=False)


def edit_zone(state,action):
    if not state: raise gr.Error("Upload a video first.")
    state=dict(state)
    if action=='clear': state.update(points=[],closed=False)
    elif action=='undo': state.update(points=state['points'][:-1],closed=False)
    elif action=='default': state.update(points=[(.15,.25),(.85,.25),(.85,.92),(.15,.92)],closed=True)
    elif action=='close':
        try: validate_zone(state['points'])
        except ValueError as e: raise gr.Error(str(e))
        state['closed']=True
    message="Zone ready. Processing uses the boundary margin in Advanced settings." if state['closed'] else f"{len(state['points'])} vertices. Click to add points, then Close polygon."
    if action=='default': message="Optional default zone selected (central 70%). Adjust it to suit your scene."
    return state,render_zone(state),message,gr.update(interactive=state['closed'])


def cancel_run(session):
    with ACTIVE_LOCK:
        event=ACTIVE.get(session)
        if event: event.set()
    return "Cancellation requested. The current inference completes, then partial outputs are finalized." if event else "No active run."


def evaluate_uploaded_events(predictions_path, labels_path, tolerance):
    if not predictions_path or not labels_path:
        raise gr.Error("Upload the run's events.csv and your manually labelled events CSV.")
    try:
        datasets=[]
        for path,required in [(predictions_path,{'tracking_id','video_timestamp_seconds'}),(labels_path,{'tracking_id','expected_alert_seconds'})]:
            with open(path,newline='',encoding='utf-8-sig') as f:
                reader=csv.DictReader(f)
                if not required.issubset(reader.fieldnames or []):
                    raise ValueError('Required CSV columns: '+', '.join(sorted(required)))
                datasets.append(list(reader))
        return evaluate(*datasets,float(tolerance))
    except (ValueError,KeyError,OSError) as e:
        raise gr.Error(f"Evaluation input error: {e}") from e


def analyze(path,state,zone_name,threshold,confidence,resolution,stride,grace,fps_override,session,boundary_margin=0,stationary_threshold=.01,camera_check=True,tracker_retention=2,show_confidence=False,show_motion=False,show_trails=True,emphasize_zone=True,compact_video=False,empty_scene_reference=False):
    if not state or not state['closed'] or state['path']!=path: raise gr.Error("Load a video and close a valid polygon first.")
    try: polygon=validate_zone(state['points'])
    except ValueError as e: raise gr.Error(str(e))
    with ACTIVE_LOCK:
        if session in ACTIVE: raise gr.Error("An analysis is already running in this session.")
        event=threading.Event(); ACTIVE[session]=event
    updates=queue.Queue()
    config=RunConfig(polygon,zone_name.strip() or "Monitoring zone",float(threshold),float(confidence),int(resolution),int(stride),float(grace),fps_override or None,boundary_margin=float(boundary_margin),stationary_threshold=float(stationary_threshold),camera_check=bool(camera_check),tracker_retention=float(tracker_retention),show_confidence=bool(show_confidence),show_motion=bool(show_motion),show_trails=bool(show_trails),emphasize_zone=bool(emphasize_zone),compact_video=bool(compact_video),empty_scene_reference=bool(empty_scene_reference))
    def work():
        try: updates.put(('result',process_video(path,config,cancel=event,progress=lambda d:updates.put(('progress',d)))))
        except Exception as e: updates.put(('error',str(e)))
    worker=threading.Thread(target=work,daemon=True)
    # outputs: status, metrics, video, table, gallery, files, start, cancel, upload
    try:
        yield "Preparing analysis…",cards(),None,[],[],[],gr.update(interactive=False),gr.update(interactive=True),gr.update(interactive=False)
        worker.start()
        while True:
            try: kind,data=updates.get(timeout=.5)
            except queue.Empty: continue
            if kind=='progress':
                remaining=None
                if 0<data['progress']<1 and data['fps']>0:
                    remaining=round(data['processed']/data['fps']*(1-data['progress'])/data['progress'])
                msg=f"**{data['stage']}** · {data['progress']*100:.1f}% · {data['processed']} inference frames"
                if remaining is not None: msg+=f" | estimated {remaining//60}m {remaining%60}s remaining before export"
                yield msg,cards(data['inside'],data['unique'],data['alerts'],data['fps']),gr.skip(),gr.skip(),gr.skip(),gr.skip(),gr.update(interactive=False),gr.update(interactive=True),gr.update(interactive=False)
            elif kind=='error':
                yield f"Analysis failed: {data}",gr.skip(),None,[],[],[],gr.update(interactive=True),gr.update(interactive=False),gr.update(interactive=True)
                break
            else:
                s=data['summary']; msg=f"**{s['status'].capitalize()}** · {s['frames_written']} frames saved · {s['processing_fps']:.2f} inference frames/s"
                if s['error']: msg+="\n\n"+s['error']
                if s['codec_warning']: msg+="\n\n"+s['codec_warning']
                t=s.get('stage_timings',{})
                if t: msg+=f"\n\n**Measured stages:** decode {t.get('decode_seconds',0):.1f}s; detector/tracker {t.get('detection_tracking_seconds',0):.1f}s; annotations/write {t.get('annotation_write_seconds',0):.1f}s; video encoding {t.get('encode_seconds',0):.1f}s."
                a=s['trajectory_analytics']
                msg+=f"\n\n**Trajectory analysis:** {a['zone_visits']} visits; peak occupancy {a['peak_observed_occupancy']}; {a['observed_stationary_inside_seconds']:.2f} observed stationary person-seconds inside."
                msg+=f"\n\n**Tracking diagnostic:** {a['short_tracklets_under_one_second']} of {a['tracklets']} tracklets lasted under 1 second. This is a fragmentation indicator, not an ID-switch measurement."
                camera=s['camera_motion']
                if camera.get('warning'): msg+="\n\n**Camera-motion warning:** background optical flow suggests camera movement. Fixed-zone membership and image-space speed may be unreliable."
                elif camera.get('reliable_pairs',0): msg+=f"\n\n**Camera check:** {camera['reliable_pairs']} reliable background-motion pairs; no sustained movement warning."
                else: msg+="\n\n**Camera check:** disabled or insufficient background matches; camera stability is unverified."
                files=[data['csv'],data['json'],data['zip']]+([data['video']] if data['video'] else [])
                files+=data['analytics_files']+data['analytics_images']
                rows=[[e[c] for c in EVENT_COLUMNS] for e in data['events']]
                playable=data['video'] if data['video'] and data['video'].endswith('.mp4') else None
                yield msg,cards(s['people_currently_observed_in_zone'],s['unique_tracking_ids'],s['dwell_violations'],s['processing_fps']),playable,rows,data['evidence']+data['analytics_images'],files,gr.update(interactive=True),gr.update(interactive=False),gr.update(interactive=True)
                break
    finally:
        event.set()
        if worker.is_alive(): worker.join()
        with ACTIVE_LOCK: ACTIVE.pop(session,None)


VISIT_COLUMNS=['entry_seconds','last_inside_seconds','observed_dwell_seconds','stationary_inside_seconds','violation','end_seconds','end_reason','censored']
GAP_COLUMNS=['last_seen_seconds','next_seen_seconds','missing_samples','uncredited_interval_seconds']
STUDY_COLUMNS=['resolution','retention_seconds','unique_tracking_ids','short_tracklets','short_tracklet_fraction','internal_missing_intervals','alerts','combined_samples_per_second']


def refresh_runs():
    return gr.update(choices=saved_runs(),value=None)


def open_inspection_run(path):
    try:
        folder=resolve_run(path); ids,stats=track_options(path)
        summary=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        text=f"**{summary['input_filename']}** | {summary['output_duration_seconds']:.2f} s | threshold {summary['configuration']['threshold']:g} s | {len(ids)} observed tracking IDs. IDs are sorted by time inside."
        columns=['tracking_id','observations','total_inside_seconds','observed_duration_seconds','mean_speed_diagonals_per_second']
        return text,gr.update(choices=ids,value=ids[0] if ids else None),[[r[c] for c in columns] for r in stats]
    except (ValueError,OSError,KeyError) as e: raise gr.Error(str(e)) from e


def inspect_id_ui(path,tid):
    if tid is None: raise gr.Error('Load a saved run and select a tracking ID.')
    try:
        text,images,visits,gaps,archive=inspect_track(path,tid)
        return text,images,[[r[c] for c in VISIT_COLUMNS] for r in visits],[[r[c] for c in GAP_COLUMNS] for r in gaps],archive
    except (ValueError,OSError,KeyError) as e: raise gr.Error(str(e)) from e


def scenario_evaluation_ui(path,table,tolerance):
    try:
        rows=[dict(zip(SCENARIO_COLUMNS,row)) for row in (table or [])]
        if not any(str(r.get('reviewed','')).strip().lower() in {'true','1','yes'} for r in rows):
            return dict(status='needs_manual_labels',message='No scenario rows are reviewed. Enter a valid start/end window, independently label any expected alerts, then check reviewed for that row. The main video analysis has already completed; this optional evaluation needs ground truth.',next_step='To check timing without manual labels, open Controlled timing checks below and run the five synthetic scenarios. Those are software checks, not detection accuracy.'),[]
        if not np.isfinite(float(tolerance)) or not 0<=float(tolerance)<=3:
            return dict(status='check_tolerance',message='Choose an event-match tolerance from 0 to 3 seconds (1 second is the default). This is allowable timestamp error, not the dwell threshold or video duration.'),[]
        folder=resolve_run(path)
        return save_scenario_evaluation(folder,rows,float(tolerance))
    except (ValueError,TypeError,OSError,KeyError) as e:
        return dict(status='check_inputs',message=str(e),accuracy_claimed=False),[]


def selected_run_context(path):
    if not path: return 'Select the saved run you want to inspect or evaluate. Current analysis controls do not change a saved run.'
    try:
        folder=resolve_run(path)
        summary=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        return f"**Selected saved run:** {folder.name} | **{summary['input_filename']}** | dwell threshold **{summary['configuration']['threshold']:g} s** | **{summary['dwell_violations']} alerts**. These are the saved run's settings; make sure they match the source clip and zone you are labelling."
    except (ValueError,OSError,KeyError) as e: return 'Could not load saved-run details: '+str(e)


def load_scenario_labels(path):
    if not path: raise gr.Error('Upload a manual scenario-label CSV.')
    try:
        with open(path,newline='',encoding='utf-8-sig') as f:
            reader=csv.DictReader(f)
            if not set(SCENARIO_COLUMNS).issubset(reader.fieldnames or []): raise ValueError('CSV must contain: '+', '.join(SCENARIO_COLUMNS))
            return [[r[c] if c!='reviewed' else r[c].lower() in ['true','1','yes'] for c in SCENARIO_COLUMNS] for r in reader]
    except (ValueError,OSError) as e: raise gr.Error(str(e)) from e


def tracking_study_ui(path,state,threshold,confidence,stride,grace,margin,fps_override,session,max_seconds):
    if not state or not state['closed'] or state['path']!=path: raise gr.Error('Load a video and close the zone before running a comparison.')
    config=RunConfig(validate_zone(state['points']),threshold=float(threshold),confidence=float(confidence),stride=int(stride),grace=float(grace),boundary_margin=float(margin),fps_override=fps_override or None)
    with ACTIVE_LOCK:
        if session in ACTIVE: raise gr.Error('Wait for or cancel the active analysis/study first.')
        event=threading.Event(); ACTIVE[session]=event
    updates=queue.Queue()
    def work():
        try: updates.put(('done',compare_tracking(path,config,float(max_seconds),progress=lambda s:updates.put(('progress',s)),cancel=event)))
        except Exception as e: updates.put(('error',str(e)))
    worker=threading.Thread(target=work,daemon=True)
    try:
        yield 'Preparing controlled tracking comparison. No accuracy ranking is inferred from counts.',[],[],gr.update(interactive=False)
        worker.start()
        while True:
            try: kind,data=updates.get(timeout=.5)
            except queue.Empty: continue
            if kind=='progress': yield data,gr.skip(),gr.skip(),gr.update(interactive=False)
            elif kind=='error':
                yield 'Study failed: '+data,[],[],gr.update(interactive=True); break
            else:
                report,files=data
                msg=f"**Study {report['status']}**. Same source clip, polygon, confidence and stride. Throughput below includes detection/decoding plus association, excluding video rendering. Fewer IDs alone do not prove better tracking."
                if report.get('error'): msg+='\n\n'+report['error']
                yield msg,[[r[c] for c in STUDY_COLUMNS] for r in report['results']],files,gr.update(interactive=True)
                break
    finally:
        event.set()
        if worker.is_alive(): worker.join()
        with ACTIVE_LOCK: ACTIVE.pop(session,None)


def build_app():
    with gr.Blocks(title="ZoneGuard",theme=gr.themes.Soft(primary_hue="teal",neutral_hue="slate"),css=CSS) as demo:
        session=gr.State(value=lambda:uuid.uuid4().hex)
        zone_state=gr.State(None)
        gr.HTML('<div id="hero"><h1>ZoneGuard</h1><p>Person Tracking and Dwell-Time Monitoring</p><p>01 Upload a clip &nbsp; → &nbsp; 02 Draw a zone &nbsp; → &nbsp; 03 Analyze observed dwell</p></div>')
        with gr.Row():
            with gr.Column(scale=6):
                gr.Markdown("### 1 · Define the monitoring zone")
                upload=gr.File(label="Recorded video",file_types=['video'],type="filepath")
                metadata=gr.Markdown("Upload a short stationary-camera clip to begin.")
                preview=gr.Image(label="First frame · click polygon vertices",type="numpy",interactive=False,sources=[],height=420)
                with gr.Row():
                    close=gr.Button("Close polygon",variant="secondary")
                    undo=gr.Button("Undo")
                    clear=gr.Button("Clear")
                    default=gr.Button("Use optional default zone")
                zone_status=gr.Markdown("No zone selected.")
            with gr.Column(scale=3):
                gr.Markdown("### 2 · Configure analysis")
                name=gr.Textbox(label="Zone name",value="Doorway zone")
                threshold=gr.Slider(1,120,value=10,step=.5,label="Dwell threshold (video seconds)")
                confidence=gr.Slider(.15,.9,value=.3,step=.05,label="High-confidence association / new-track threshold")
                resolution=gr.Dropdown([320,480,640,960],value=640,label="Detector input size (pixels)")
                with gr.Accordion("Advanced · timing and performance",open=False):
                    stride=gr.Slider(1,10,value=1,step=1,label="Infer every Nth frame (1 recommended)")
                    grace=gr.Slider(0,5,value=1,step=.1,label="Missing-detection grace (video seconds)")
                    fps_override=gr.Number(value=0,label="Known source FPS override (0 = metadata)")
                    boundary_margin=gr.Slider(0,30,value=3,step=1,label="Boundary hysteresis (source pixels; 0 = exact polygon)")
                    stationary_threshold=gr.Slider(.002,.05,value=.01,step=.002,label="Stationary speed threshold (frame diagonals / second)")
                    camera_check=gr.Checkbox(value=True,label="Check camera motion using background optical flow")
                    empty_scene_reference=gr.Checkbox(value=False,label='First frame is an EMPTY scene: reject unchanged background objects')
                    gr.Markdown('Enable the empty-scene filter only when no people are visible in the first frame and the camera stays fixed. Shadows, lighting changes and occlusion can still cause mistakes. A person already present at the start may be missed.')
                    tracker_retention=gr.Slider(0,5,value=2,step=.5,label="ByteTrack lost-ID retention (video seconds)")
                    compact_video=gr.Checkbox(value=False,label='Fast video export: save inference samples only, preserve playback duration')
                    gr.Markdown('Compact video is less smooth. Event timing still uses source timestamps. Best used with stride greater than 1.')
                    gr.Markdown("Boundary margin: enter at least this far inside; exit this far outside. Speed is an image-space motion heuristic, not metres/second. Heatmap and visit/trajectory reports are generated automatically.")
                    reload=gr.Button("Reload video with FPS override")
                    gr.Markdown("Low-confidence boxes down to 0.10 remain available to ByteTrack. Missing observations add no dwell time. Skipped inference samples preserve source time; normal export retains every source frame; compact export saves inference samples.")
                with gr.Accordion('Annotation display',open=False):
                    show_confidence=gr.Checkbox(value=False,label='Show detection confidence')
                    show_motion=gr.Checkbox(value=False,label='Show motion/speed text')
                    show_trails=gr.Checkbox(value=True,label='Show movement trails')
                    emphasize_zone=gr.Checkbox(value=True,label='Emphasize zone occupants; quiet outside labels')
                    gr.Markdown('Default labels show ID and dwell inside, compact ID outside. Labels try nearby rows to reduce overlap. Changes affect the next analysis run.')
                with gr.Row():
                    fast_preset=gr.Button('Fast CPU preset')
                    quality_preset=gr.Button('Detailed preset')
                fast_preset.click(lambda:(320,5,False,True),outputs=[resolution,stride,camera_check,compact_video],queue=False)
                quality_preset.click(lambda:(640,1,True,False),outputs=[resolution,stride,camera_check,compact_video],queue=False)
                empty_scene_preset=gr.Button('Empty-start parking scene preset (first frame must have no people)')
                empty_scene_preset.click(lambda:(640,5,True,True,.4),outputs=[resolution,stride,compact_video,empty_scene_reference,confidence],queue=False)
                gr.Markdown('Fast preset: 320px, every 5th frame, compact output, camera check off. Fewer observations can reduce tracking/event accuracy. Settings apply to the next run.')
                with gr.Row():
                    start=gr.Button("Start analysis",variant="primary",interactive=False)
                    cancel=gr.Button("Cancel",interactive=False)
                reset=gr.Button("Reset for another video")
                gr.Markdown("Temporary tracking IDs are video identities. ID switches can inflate counts. Events indicate observed dwell, not intent.")
        gr.Markdown("### 3 · Review the results")
        metrics=gr.HTML(cards())
        status=gr.Markdown("Ready when you are. No analysis has been run.")
        with gr.Row():
            video=gr.Video(label="Annotated result · source playback timing",interactive=False)
            evidence=gr.Gallery(label="Evidence, foot heatmap and occupancy",columns=2,height=360)
        table=gr.Dataframe(headers=EVENT_COLUMNS,datatype=['str','str','number','str','number','str','number','str'],value=[],label="Observed dwell violations",interactive=False)
        files=gr.File(label="Download video, CSV, JSON, or complete ZIP",file_count="multiple",interactive=False)
        with gr.Accordion("Evaluate alerts against manually labelled events",open=False):
            gr.Markdown("Replay the video and mark expected threshold-crossing times. Visually map each labelled person to a tracking ID; include missed events. Labels need columns `tracking_id,expected_alert_seconds`. Matching is one-to-one within the tolerance. This evaluates events conditional on your ID mapping, not identity accuracy.")
            with gr.Row():
                predicted_csv=gr.File(label="Run events.csv",file_types=['.csv'],type='filepath')
                labels_csv=gr.File(label="Your manual labels CSV",file_types=['.csv'],type='filepath')
            tolerance=gr.Number(value=1,label="Event matching tolerance (video seconds)")
            evaluation_button=gr.Button("Measure event precision, recall and timing error")
            evaluation_result=gr.JSON(label="Measured evaluation (no labels = no accuracy claim)")
            evaluation_button.click(evaluate_uploaded_events,[predicted_csv,labels_csv,tolerance],[evaluation_result])
        gr.Markdown("**Timing rule:** only intervals between consecutive sampled observations inside the zone are credited. Occlusion pauses the clock; return within grace continues the visit without credit for the gap. An observed exit or expired gap ends the visit. Blue = outside · amber = inside · red = threshold reached. Videos are exported without audio.")
        gr.Markdown('### 4 - Inspect, evaluate and compare')
        with gr.Row():
            saved_run=gr.Dropdown(choices=saved_runs(),label='Saved run for inspection / manual evaluation',value=None,scale=5)
            refresh=gr.Button('Refresh saved runs',scale=1)
        refresh.click(refresh_runs,outputs=[saved_run],queue=False)
        saved_context=gr.Markdown(selected_run_context(None))
        saved_run.change(selected_run_context,[saved_run],[saved_context],queue=False)
        with gr.Tabs():
            with gr.Tab('Person / visit inspector'):
                load_saved=gr.Button('Load selected run')
                inspected_run_info=gr.Markdown('Select a saved run. Older runs without a saved first frame use a coordinate canvas.')
                track_stats=gr.Dataframe(headers=['tracking_id','observations','total_inside_seconds','observed_duration_seconds','mean_speed_diagonals_per_second'],interactive=False,value=[])
                person_id=gr.Dropdown(choices=[],label='Temporary tracking ID (sorted by time inside)')
                inspect_button=gr.Button('Explain selected person and visits')
                inspector_info=gr.Markdown('No person selected.')
                inspector_images=gr.Gallery(label='Individual trajectory and dwell curve',columns=2)
                inspector_visits=gr.Dataframe(headers=VISIT_COLUMNS,value=[],interactive=False,label='Visits - inspect censored endings carefully')
                inspector_gaps=gr.Dataframe(headers=GAP_COLUMNS,value=[],interactive=False,label='Internal missing-observation intervals')
                inspector_zip=gr.File(label='Download individual inspection',interactive=False)
                load_saved.click(open_inspection_run,[saved_run],[inspected_run_info,person_id,track_stats])
                inspect_button.click(inspect_id_ui,[saved_run,person_id],[inspector_info,inspector_images,inspector_visits,inspector_gaps,inspector_zip])
            with gr.Tab('Five-scenario evaluation'):
                gr.Markdown('Record one clip containing outside pass, short visit, long visit, exit/re-entry, and two people. Review the **original source footage corresponding to the selected saved run**. Enter non-overlapping **[start, end)** scenario windows. Leave expected time blank for a negative scenario. Add rows sharing the same window for re-entry or multiple people. Map IDs visually; use an explicit label such as `untracked_A` for a missed person. Check reviewed only after completing ground truth. Unreviewed rows are excluded, never treated as successful tests.')
                source_review_button=gr.Button('Load currently uploaded source clip for independent review')
                source_review=gr.Video(label='Original uploaded footage - confirm it matches the selected saved run',interactive=False)
                source_review_button.click(lambda path:path,[upload],[source_review])
                scenario_table=gr.Dataframe(headers=SCENARIO_COLUMNS,datatype=['str','str','str','str','str','bool'],value=[[s,'','','','',False] for s in SCENARIOS],type='array',interactive=True,row_count=(5,'dynamic'),col_count=(6,'fixed'),label='Manual ground-truth worksheet - fill times in seconds, then mark reviewed')
                scenario_upload=gr.File(label='Or load a previously saved manual scenario CSV',file_types=['.csv'],type='filepath')
                scenario_upload.change(load_scenario_labels,[scenario_upload],[scenario_table])
                scenario_tolerance=gr.Slider(0,3,value=1,step=.1,label='Allowable event timestamp error (seconds; default 1, not dwell duration)')
                scenario_button=gr.Button('Evaluate reviewed scenarios for selected saved run')
                scenario_report=gr.JSON(label='Measured manual evaluation')
                scenario_files=gr.File(label='Download labels and evaluation JSON',file_count='multiple',interactive=False)
                scenario_button.click(scenario_evaluation_ui,[saved_run,scenario_table,scenario_tolerance],[scenario_report,scenario_files])
                with gr.Accordion('Controlled timing checks (synthetic observations; no detector accuracy)',open=False):
                    controlled_button=gr.Button('Run the five controlled timing scenarios')
                    controlled_report=gr.JSON(label='Software checks only - not real-video evaluation')
                    controlled_button.click(controlled_scenarios,outputs=[controlled_report])
            with gr.Tab('Tracking stability comparison'):
                gr.Markdown('Uses the video and polygon currently loaded above. Compares detector size **480 vs 640** and lost-ID retention **1 vs 2 seconds**, holding confidence, stride, dwell grace and zone fixed. Detections are cached per resolution and reused across retention settings. Inspect short tracklets and gaps alongside the video; fewer IDs can also result from missed detections or incorrect associations. This study has no identity ground truth and does not select an accuracy winner.')
                study_seconds=gr.Slider(1,120,value=20,step=1,label='First N source-video seconds to compare (up to clip length)')
                with gr.Row():
                    study_button=gr.Button('Run four-setting tracking study',variant='primary')
                    study_cancel=gr.Button('Cancel study')
                study_status=gr.Markdown('No comparison has been run in this session.')
                study_table=gr.Dataframe(headers=STUDY_COLUMNS,value=[],interactive=False)
                study_files=gr.File(label='Comparison CSV, JSON and ZIP (includes detection caches and tracklets)',file_count='multiple',interactive=False)
                study_button.click(tracking_study_ui,[upload,zone_state,threshold,confidence,stride,grace,boundary_margin,fps_override,session,study_seconds],[study_status,study_table,study_files,study_button],concurrency_limit=1,concurrency_id='analysis',trigger_mode='once')
                study_cancel.click(cancel_run,[session],[study_status],queue=False)
        def reset_saved_views():
            return gr.update(choices=[],value=None),[],[],[],[],None,'Load the selected run before inspecting an ID.',[[s,'','','','',False] for s in SCENARIOS],None,[]
        saved_run.change(reset_saved_views,outputs=[person_id,track_stats,inspector_images,inspector_visits,inspector_gaps,inspector_zip,inspected_run_info,scenario_table,scenario_report,scenario_files],queue=False)
        load_outputs=[zone_state,preview,metadata,zone_status,start]
        upload.change(load_video,[upload,fps_override],load_outputs)
        upload.change(lambda:gr.update(value=False),outputs=[empty_scene_reference],queue=False)
        reload.click(load_video,[upload,fps_override],load_outputs)
        zone_outputs=[zone_state,preview,zone_status,start]
        preview.select(select_point,[zone_state],zone_outputs)
        for button,action in [(close,'close'),(undo,'undo'),(clear,'clear'),(default,'default')]:
            button.click(lambda s,a=action:edit_zone(s,a),[zone_state],zone_outputs)
        results=[status,metrics,video,table,evidence,files,start,cancel,upload]
        start.click(analyze,[upload,zone_state,name,threshold,confidence,resolution,stride,grace,fps_override,session,boundary_margin,stationary_threshold,camera_check,tracker_retention,show_confidence,show_motion,show_trails,emphasize_zone,compact_video,empty_scene_reference],results,concurrency_limit=1,concurrency_id="analysis",trigger_mode="once")
        cancel.click(cancel_run,[session],[status],queue=False)
        def reset_ui(sid):
            with ACTIVE_LOCK:
                if sid in ACTIVE: raise gr.Error("Cancel the active run and wait for outputs before resetting.")
            return None,None,None,"Upload a short stationary-camera clip to begin.","No zone selected.","Ready when you are.",cards(),None,[],[],[],gr.update(interactive=False),gr.update(interactive=False)
        reset.click(reset_ui,[session],[upload,zone_state,preview,metadata,zone_status,status,metrics,video,table,evidence,files,start,cancel],queue=False)
    return demo


if __name__=="__main__":
    build_app().queue(max_size=8).launch(server_name="127.0.0.1",inbrowser=True,allowed_paths=[str(Path("outputs").resolve())])
