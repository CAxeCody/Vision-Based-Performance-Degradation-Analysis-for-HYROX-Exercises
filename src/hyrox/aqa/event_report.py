"""Local, prediction-blind event annotation and an explicitly provisional comparison."""
import html
import json
from pathlib import Path
from .event_review import EVENT_DEFINITIONS


STYLE='''body{font:16px/1.5 system-ui;color:#172537;background:#f3f5f7;margin:26px auto;max-width:1150px;padding:0 20px}h1,h2{line-height:1.25}section,.panel{background:white;padding:20px;border-radius:12px;margin:18px 0}button,select,input,textarea{font:inherit;margin:5px;padding:6px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ced5de;padding:8px;text-align:left;vertical-align:top}a{color:#075b9c}.note{background:#fff5d7;padding:15px;border-left:5px solid #c38d18}.viewer{display:flex;gap:20px;align-items:flex-start}.viewer img{max-width:400px;max-height:650px;object-fit:contain;background:#111}pre{white-space:pre-wrap;overflow-wrap:anywhere}small{color:#465c72}'''


def _url(path):
    return Path(path).resolve().as_uri()


def _json(data):
    return json.dumps(data,allow_nan=False).replace('<','\\u003c').replace('>','\\u003e')


def write_annotation_page(output,cases,annotations):
    output=Path(output);dense=[c for c in cases if c['media']['density']=='dense']
    cards=[]
    for case in dense:
        m=case['media']
        for role in ('target','reference'):
            window=m['windows'][role]
            frames=list(range(window['start_frame'],window['end_frame']))
            source_map=case.get('source_map')
            cards.append(dict(case_id=case['case_id'],role=role,split=case['split'],
                frames=frames,images=[_url(m['review_frames'][str(f)]['path']) for f in frames],
                timestamps=[m['frame_timestamps_s'][str(f)] for f in frames],
                source_frame_offset=source_map['source_frame_interval_half_open'][0] if source_map else 0,
                original_source=_url(source_map['source_file']) if source_map else _url(m['raw_video_used_for_review']),
                rep_start_frame=window['rep_start_frame'],rep_end_frame=window['rep_end_frame']))
    payload=dict(cards=cards,annotations=annotations,definitions=EVENT_DEFINITIONS)
    # No model predictions or subtitles/quality labels are embedded by this page.
    text='''<!doctype html><html lang="en"><meta charset="utf-8"><title>Wall Ball event annotation</title><style>'''+STYLE+'''</style>
<h1>Wall Ball event annotation</h1>
<p class="note">This page contains source frames and blank event fields, not model predictions. Mark what is visible; leave unclear or hidden events unresolved. A pause is not automatically poor technique. Yellow depth validity is unrelated to this annotation.</p>
<div class="panel"><label>Reviewer <input id="reviewer" placeholder="Your name / ID"></label><label>Role / relevant experience <input id="qualification" placeholder="e.g. nonexpert event reviewer"></label><br>
<label>Have you already seen model predictions for these cases? <select id="seen"><option value="">Select explicitly</option><option value="no">No</option><option value="yes">Yes</option></select></label>
<button onclick="downloadLabels()">Export annotations JSON</button><small>Saved only through your browser; no server upload or existing-file overwrite.</small></div>
<section><select id="case" onchange="changeCase()"></select><div class="viewer"><div><img id="frame" alt="Source frame"><br><button onclick="step(-1)">Previous frame</button><button onclick="step(1)">Next frame</button><br><input id="slider" type="range" min="0" step="1" oninput="showFrame()"><p id="locator"></p><a id="original">Open original source</a></div>
<div style="flex:1"><label>Event <select id="event" onchange="showEvent()"></select></label><p id="definition"></p><label>Status <select id="status" onchange="setStatus()"><option>unlabeled</option><option>observed</option><option>uncertain</option><option>not_visible</option></select></label><br>
<button onclick="mark(0)">Set interval start here</button><button onclick="mark(1)">Set interval end here</button><p id="interval"></p><p>Intervals use inclusive source-derived frame endpoints. Mark the last frame before / first frame after a transition, or an interval of uncertainty. Bottom may span a held lowest position. Do not force receiving to precede descent.</p>
<label>Notes<br><textarea id="notes" rows="4" style="width:95%" oninput="saveNotes()"></textarea></label><p id="summary"></p></div></div></section>
<p>For a teaching demonstration, distinguish the recorded event from the narrator's technique judgment. Do not treat these annotations as expert action-quality labels. Full shared rep boundaries remain unchanged.</p>
<script>const DATA='''+_json(payload)+''';let active=0;
const el=id=>document.getElementById(id);const ann=()=>DATA.annotations[active];const card=()=>DATA.cards[active];
for(let i=0;i<DATA.cards.length;i++){let c=DATA.cards[i],o=document.createElement('option');o.value=i;o.textContent=c.case_id+' / '+c.role+' / '+c.split;el('case').appendChild(o)}
for(const e of Object.keys(DATA.definitions)){let o=document.createElement('option');o.value=e;o.textContent=e;el('event').appendChild(o)}
function changeCase(){active=Number(el('case').value);el('slider').max=card().frames.length-1;el('slider').value=0;el('notes').value=ann().notes;el('original').href=card().original_source;showFrame();showEvent()}
function showFrame(){let i=Number(el('slider').value),c=card();el('frame').src=c.images[i];el('locator').textContent='Derived frame '+c.frames[i]+' | Original frame '+(c.source_frame_offset+c.frames[i])+' | Derived PTS '+c.timestamps[i].toFixed(3)+' s | Shared rep ['+c.rep_start_frame+', '+c.rep_end_frame+')'}
function step(d){el('slider').value=Math.max(0,Math.min(Number(el('slider').max),Number(el('slider').value)+d));showFrame()}
function showEvent(){let e=el('event').value,r=ann().events[e];el('definition').textContent=DATA.definitions[e];el('status').value=r.status;el('interval').textContent='Interval: '+JSON.stringify(r.frame_interval);el('summary').textContent=Object.entries(ann().events).map(([k,v])=>k+': '+v.status+' '+JSON.stringify(v.frame_interval)).join(' | ')}
function setStatus(){let r=ann().events[el('event').value];r.status=el('status').value;if(r.status!=='observed')r.frame_interval=null;showEvent()}
function mark(end){let r=ann().events[el('event').value];r.status='observed';if(!r.frame_interval)r.frame_interval=[null,null];r.frame_interval[end]=card().frames[Number(el('slider').value)];showEvent()}
function saveNotes(){ann().notes=el('notes').value}
function downloadLabels(){let name=el('reviewer').value.trim(),seen=el('seen').value;if(!name||!seen){alert('Enter a reviewer and explicitly answer whether predictions were seen.');return}for(const a of DATA.annotations){for(const [e,r]of Object.entries(a.events)){if(r.status==='observed'&&(!r.frame_interval||r.frame_interval.some(x=>!Number.isInteger(x))||r.frame_interval[0]>r.frame_interval[1])){alert('Complete the ordered interval for '+a.case_id+' '+a.role+' '+e);return}}a.reviewer=name;a.reviewer_qualification=el('qualification').value.trim();a.predictions_seen=seen==='yes';a.provenance=Object.values(a.events).some(e=>e.status!=='unlabeled')?'human_visual_annotation':'unlabeled'}let blob=new Blob([JSON.stringify(DATA.annotations,null,2)],{type:'application/json'}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='wall_ball_event_annotations.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
changeCase();</script></html>'''
    with (output/'annotate.html').open('x',encoding='utf8') as f:f.write(text)


def write_comparison_page(output,cases,deterministic,results,evaluation):
    output=Path(output);esc=html.escape
    sparse=[c for c in cases if c['media']['density']=='sparse']
    body='''<h1>Wall Ball event evidence comparison</h1><p class="note">These are model-predicted events and review candidates. A passed output check is not accuracy. No expert quality or fatigue score is produced; a visible pause may be deliberate. Deterministic and visual arms refer to the same frozen reps. Both visual samplings use identical expanded source intervals.</p>'''
    body+='<p><a href="../../annotate.html">Open prediction-blind annotation page</a> · <a href="comparison.json">Experiment record</a> · <a href="evaluation.json">Event evaluation status</a></p>'
    if evaluation:
        body+='<section><h2>Independent evaluation</h2>'
        for name,e in evaluation.items():
            body+=f'<p>{esc(name)}: {esc(e["status"])}; {e["n_human_events"]} independently annotated events. Coverage: {esc(str(e["coverage"]))}.</p>'
        body+='</section>'
    for case in sparse:
        cid=case['case_id'];rid=case['plan']['rep_id']
        obs=next(d for d in deterministic if d['case_id']==cid)
        body+=f'<section><h2>{esc(cid)}</h2><p>{esc(case["split"])}. Rep {rid} versus Rep {case["plan"]["reference_rep_id"]}. Reference means a same-recording observation, not ideal form.</p>'
        body+=f'<p><b>Deterministic:</b> {esc(obs["observation"])}</p>'
        body+='<table><tr><th>Method</th><th>Result</th><th>Evidence / limits</th></tr>'
        for method,outcomes in results.items():
            match=next((r for r in outcomes if r.get('case_id')==cid or (method=='v2_sparse' and r.get('rep_id')==rid)),None)
            if not match:continue
            if method=='v2_sparse':
                screen=match.get('screen',{})
                description=screen.get('title',match['status'])
                detail=screen.get('action') or screen.get('next_check') or str(screen.get('errors',match.get('error','')))
                detail+=' Current selector output is provisional, not a reviewed technique label.'
            else:
                summary=match.get('summary',{})
                description=summary.get('status',match['status'])
                detail=' '.join(o['observation'] for o in summary.get('observations',[]))
                detail+=' '+summary.get('reason',str(match.get('checked',{}).get('errors',match.get('error',''))))
            body+=f'<tr><td>{esc(method)}</td><td>{esc(description)}</td><td>{esc(detail)}</td></tr>'
        body+='</table><details><summary>Source-image evidence</summary>'
        for density in ('sparse','dense'):
            m=next(c['media'] for c in cases if c['case_id']==cid and c['media']['density']==density)
            body+=f'<h3>{density} sampling</h3>'
            for role in ('target','reference'):
                body+=f'<p>{role}: {len(m[role+"_frames"])} frames, window [{m["windows"][role]["start_frame"]}, {m["windows"][role]["end_frame"]})</p>'
                for page in m[role+'_pages']:
                    body+=f'<a href="{esc(_url(page["path"]),quote=True)}"><img style="max-width:360px;vertical-align:top;margin:5px" src="{esc(_url(page["path"]),quote=True)}" alt="{role} {density} source frames"></a>'
        body+='</details></section>'
    text='<!doctype html><html lang="en"><meta charset="utf-8"><title>Wall Ball event evidence comparison</title><style>'+STYLE+'</style>'+body+'</html>'
    with (output/'report.html').open('x',encoding='utf8') as f:f.write(text)
