"""Small self-contained HTML report and local media evidence, no hosted UI."""
import html
from pathlib import Path
import numpy as np

from ..pose import file_hash


def escape(value):
    return html.escape(str(value), quote=True)


def sparkline(rows, key, title):
    points = [(r["rep_id"], r[key] if r["timing_eligible"] else None) for r in rows]
    valid = [(x,y) for x,y in points if y is not None]
    if not valid:
        return f"<p>{escape(title)}: no eligible observations.</p>"
    xs, ys = zip(*valid)
    lo, hi = min(ys), max(ys)
    span = hi-lo or max(abs(lo)*.1, .1)
    lo, hi = lo-span*.1, hi+span*.1
    xmin, xmax = min(x for x,_ in points), max(x for x,_ in points)
    def xy(x,y):return 65+650*(x-xmin)/max(1,xmax-xmin), 210-150*(y-lo)/(hi-lo)
    circles = []
    for x,y in valid:
        px,py = xy(x,y)
        circles.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="#11717a"><title>Rep {x}: {y:.4f}</title></circle>')
    return (f'<figure><figcaption>{escape(title)} — points only; gaps are not interpolated</figcaption>'
            '<svg viewBox="0 0 760 250" role="img">'
            '<path d="M60 35 V215 H735" fill="none" stroke="#536376"/>'
            f'<text x="5" y="60">{hi:.3f}</text><text x="5" y="210">{lo:.3f}</text>'
            f'<text x="65" y="240">Rep {xmin}</text><text x="650" y="240">Rep {xmax}</text>'
            + ''.join(circles) + '</svg></figure>')


def signal_panel(curves, rep):
    local=[r for r in curves if r['rep_id']==rep['rep_id']]
    if not local: return ''
    content='<p>Independent vertical scales; peaks locate motion proxies, not release/contact.</p>'
    for name,unit in (('knee','deg/s'),('hip','deg/s'),('wrist','torso lengths/s')):
        vals=[r[f'{name}_velocity'] for r in local if r[f'{name}_velocity'] is not None]
        if not vals:
            content+=f'<p>{name}: insufficient finite derivative support.</p>'
            continue
        lo,hi=min(vals),max(vals)
        span=hi-lo or 1.
        def xy(frame,value):
            return 100+600*(frame-rep['start_frame'])/(rep['end_frame']-rep['start_frame']), 130-90*(value-lo)/span
        paths=[];segment=[]
        for row in local:
            value=row[f'{name}_velocity']
            if value is None:
                if segment:paths.append(segment);segment=[]
            else:
                x,y=xy(row['frame_index'],value);segment.append(f'{x:.2f},{y:.2f}')
        if segment: paths.append(segment)
        svg=f'<svg viewBox="0 0 760 170"><text x="10" y="20">{name} speed ({unit})</text><text x="5" y="50">{hi:.2f}</text><text x="5" y="130">{lo:.2f}</text>'
        svg+=''.join('<polyline points="'+' '.join(p)+'" fill="none" stroke="#11717a" stroke-width="2"/>' for p in paths)
        for label,frame,color in [('bottom',rep['bottom_frame'],'#8b98a5'),('extension proxy',rep['extension_frame'],'#8b98a5'),('speed peak',rep['events'][name]['frame'],'#a44b10')]:
            if frame is not None:
                x,_=xy(frame,lo)
                svg+=f'<path d="M{x:.2f} 30 V135" stroke="{color}" stroke-dasharray="4 4"><title>{label}, frame {frame}</title></path>'
        svg+=f'<text x="100" y="160">{rep["start_s"]:.2f}s</text><text x="640" y="160">{rep["end_s"]:.2f}s</text></svg>'
        content+=svg
    return content


def write_report(path, evidence, feedback, media, curves=()):
    def fmt(v): return "Unavailable" if v is None else f"{v:.3f}"
    rows = []
    for r in evidence["repetitions"]:
        reason = '; '.join(r["blocked_reasons"]) or r["events"]["wrist"]["reason"]
        rows.append('<tr>'+''.join(f'<td>{escape(v)}</td>' for v in (
            r["rep_id"], f'{r["evidence_timestamp_s"]:.2f}', f'{r["duration_s"]:.3f}',
            fmt(r["wrist_minus_knee_peak_s"]), fmt(r["wrist_minus_hip_peak_s"]), reason))+'</tr>')
    text = '''<!doctype html><html lang="en"><meta charset="utf-8"><title>Wall Ball evidence review</title>
<style>body{font:17px/1.55 system-ui,sans-serif;color:#172a3a;background:#f4f6f8;margin:0 auto;padding:36px;max-width:1100px}h1{font-size:32px}section,figure{background:white;border:1px solid #dbe1e8;padding:22px;margin:20px 0;border-radius:12px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;text-align:left;border-bottom:1px solid #ddd}svg{width:100%}video{max-height:450px;max-width:100%}img{max-width:100%}.note{border-left:5px solid #bf8a24;padding:14px;background:#fff5db}code{overflow-wrap:anywhere}a{color:#075d72}</style>
<h1>Wall Ball: Temporal Evidence &amp; Feedback Pilot</h1>
<p class="note">Experimental measurements, not validated AQA scores. No LLM has been executed in this report. Template observations do not establish technique errors, fatigue or full-rep validity.</p>'''
    text += f'<p>Video <code>{escape(evidence["video_id"])}</code> · Frozen run <code>{escape(evidence["run_id"])}</code></p>'
    text += '<section><h2>What is measured</h2><p>Existing rep boundaries and pixel-space signals are read without changing segmentation. A positive lag means wrist-relative-height speed peaks later than knee/hip extension speed. This is not ball release timing or a force measurement.</p><p>Raw visible samples only; no new interpolation. Ambiguous, broad, boundary or missing peaks are withheld. Manual identity exclusions are preserved.</p></section>'
    text += sparkline(evidence["repetitions"],"duration_s","Rep duration (s)")
    text += sparkline(evidence["repetitions"],"wrist_minus_knee_peak_s","Wrist minus knee speed-peak lag (s)")
    text += '<section><h2>First / last three eligible repetitions</h2><p>This is within-video change, not improvement or degradation; no early rep is assumed expert-quality.</p><ul>'
    for key,t in evidence["trends"].items():
        text += f'<li>{escape(key)}: N={t["n"]}; first={fmt(t["first3_median"])}; last={fmt(t["last3_median"])}; difference={fmt(t["last_minus_first"])}.</li>'
    text += '</ul></section><section><h2>Evidence by repetition</h2><table><tr><th>Rep</th><th>Bottom (s)</th><th>Duration (s)</th><th>Wrist−knee (s)</th><th>Wrist−hip (s)</th><th>Reliability / reason</th></tr>'+''.join(rows)+'</table></section>'
    text += '<section><h2>Deterministic template baseline</h2>'+''.join(f'<p>{escape(r["text"])}</p>' for r in feedback)+'</section>'
    for item in media:
        text += f'<section><h2>Rep {item["rep_id"]}: original image evidence</h2><p>Source frames [{item["start_frame"]}, {item["end_frame"]}); sparse images cannot resolve precise event timing. MP4 is silent; download if your browser lacks this codec.</p><a href="{escape(item["clip"])}">Open source clip</a><br><img src="{escape(item["contact_sheet"])}" alt="Timestamped source frames"></section>'
        rep=next(r for r in evidence['repetitions'] if r['rep_id']==item['rep_id'])
        text+='<section><h2>Rep '+str(item['rep_id'])+' signal evidence</h2>'+signal_panel(curves,rep)+'</section>'
    text += '<section><h2>Sources and limits</h2><ul>'+''.join(f'<li><a href="{escape(s["url"])}">{escape(s["title"])}</a>: {escape(s["limit"])}</li>' for s in evidence["sources"])+'</ul><ul>'+''.join(f'<li>{escape(x)}</li>' for x in evidence["limitations"])+'</ul></section>'
    text += '<section><h2>Next evaluation</h2><p>Frozen requests are in requests/. Compare template, video-only and video-plus-evidence feedback with identical selected reps and media. Real model responses and independent reviews are still missing. Review annotations concern factual events; expert coordination labels are not fabricated.</p></section></html>'
    Path(path).write_text(text, encoding="utf8")


def export_media(video, run, evidence, output):
    """First/middle/last eligible reps, selected before looking at LLM responses."""
    import cv2
    video = Path(video)
    meta = run["manifest"]["raw_pose_metadata"]
    if file_hash(video) != meta["source_sha256"]:
        raise ValueError("Source video hash mismatch")
    good = [r for r in evidence["repetitions"] if r["timing_eligible"]]
    if not good: return []
    chosen = [good[i] for i in sorted({0,len(good)//2,len(good)-1})]
    root = Path(output)/"media"
    root.mkdir()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened(): raise ValueError("Cannot decode video")
    writers, thumbs, wanted, index = {}, {}, {}, 0
    items = []
    try:
        if abs(cap.get(cv2.CAP_PROP_FPS)-run["fps"]) > 1e-4:
            raise ValueError("Video FPS does not match exported timebase")
        for r in chosen:
            rid = r["rep_id"]
            clip = root/f'rep_{rid:03d}.mp4'
            writer = cv2.VideoWriter(str(clip),cv2.VideoWriter_fourcc(*"mp4v"),run["fps"],(meta["width"],meta["height"]))
            if not writer.isOpened(): raise ValueError("MP4 writer unavailable")
            writers[rid] = writer
            thumbs[rid] = []
            wanted[rid] = set(np.linspace(r["start_frame"],r["end_frame"]-1,9).astype(int).tolist())
        while True:
            ok, frame = cap.read()
            if not ok: break
            if frame.shape[:2] != (meta["height"],meta["width"]): raise ValueError("Video size mismatch")
            for r in chosen:
                rid = r["rep_id"]
                if r["start_frame"] <= index < r["end_frame"]:
                    writers[rid].write(frame)
                if index in wanted[rid]:
                    w,h = 180,round(meta["height"]*180/meta["width"])
                    thumb = cv2.resize(frame,(w,h))
                    cv2.rectangle(thumb,(0,0),(w,36),(15,20,25),-1)
                    cv2.putText(thumb,f'R{rid} f{index} {index/run["fps"]:.2f}s',(5,23),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1,cv2.LINE_AA)
                    thumbs[rid].append(thumb)
            index += 1
    finally:
        cap.release()
        for writer in writers.values(): writer.release()
    if index != meta["decoded_frames"]: raise ValueError("Video decoded frame count mismatch")
    for r in chosen:
        rid=r["rep_id"]
        if len(thumbs[rid]) != 9: raise ValueError("Incomplete contact sheet")
        sheet=np.concatenate([np.concatenate(thumbs[rid][i:i+3],axis=1) for i in range(0,9,3)],axis=0)
        jpg=root/f'rep_{rid:03d}.jpg'
        ok, encoded = cv2.imencode('.jpg', sheet)
        if not ok: raise ValueError("Image export failed")
        # imwrite fails on some Windows Unicode paths; Python handles the path.
        jpg.write_bytes(encoded.tobytes())
        clip=root/f'rep_{rid:03d}.mp4'
        check=cv2.VideoCapture(str(clip));count=0
        try:
            while check.read()[0]: count+=1
        finally: check.release()
        if count != r["end_frame"]-r["start_frame"]: raise ValueError("Clip export count mismatch")
        items.append(dict(rep_id=rid,start_frame=r["start_frame"],end_frame=r["end_frame"],
                          clip="media/"+clip.name,contact_sheet="media/"+jpg.name,
                          clip_sha256=file_hash(clip),contact_sheet_sha256=file_hash(jpg),
                          original_video_sha256=meta["source_sha256"],fps=run["fps"],
                          sampled_frames=sorted(wanted[rid]),
                          selection="first/middle/last eligible rep; not selected for apparent correctness"))
    return items


def comparison_report(root, outputs):
    """Render actual model responses separately from the frozen evidence report."""
    import csv,json,os
    from datetime import datetime,timezone
    import uuid
    root=Path(root)
    folder=root/'llm_runs'/('comparison-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
    folder.mkdir(parents=True,exist_ok=False)
    text='''<!doctype html><html lang="en"><meta charset="utf-8"><title>Local model feedback comparison</title>
<style>body{font:17px/1.6 system-ui;max-width:1100px;margin:auto;padding:30px;color:#172a3a}section{border:1px solid #ccc;border-radius:12px;padding:20px;margin:20px 0}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:9px;border-bottom:1px solid #ddd}.note{background:#fff4d4;padding:15px}a{color:#075d72}</style>
<h1>Local Qwen feedback comparison</h1><p class="note">Actual local-model responses, not coaching ground truth. Mechanical checks only verify JSON references and supplied numbers. They do not establish whether advice is correct or improves performance. Visual conditions use identical timestamped contact sheets, not the full video.</p>'''
    table=[];reviews=[]
    for output in outputs:
        output=Path(output)
        receipt=json.loads((output/'execution.json').read_text())
        audit_path=next((output/name for name in ('audit_v2_2.json','audit_v0_3.json','audit_v0_2.json','audit.json') if (output/name).exists()))
        audit=json.loads(audit_path.read_text())
        response=json.loads((output/'response.json').read_text())
        condition=receipt['condition']
        request=json.loads((root/'requests'/f'{condition}.json').read_text())
        facts={f['fact_id']:f for f in request.get('measurement_facts',[])}
        table.append([condition,receipt['model_identity']['model'],audit['claims_submitted'],
                      audit['mechanical_checks_passed'],len(audit['missing_rep_ids']),round(receipt['elapsed_s'],1)])
        text+=f'<section><h2>{escape(condition)}</h2><p><a href="{escape(os.path.relpath(output/"response.json",folder).replace(chr(92),"/"))}">Unedited response JSON</a> · <a href="{escape(os.path.relpath(audit_path,folder).replace(chr(92),"/"))}">Mechanical audit</a></p>'
        for i,c in enumerate(response['claims']):
            finding=audit['findings'][i]
            failed=bool(finding['errors'])
            text+=f'<h3>Rep {escape(c.get("rep_id"))} — {escape(c.get("status"))}</h3>'
            if failed:
                text+=f'<p class="note">Withheld: {escape(", ".join(finding["errors"]))}. This raw claim is not a recommendation.</p><details><summary>Unedited rejected model claim</summary>'
            if 'primary_fact_id' in c:
                text+='<p><b>Program-computed facts selected by the model:</b></p><ul>'
                for ref in c.get('evidence_ids',[]):
                    fact=facts.get(ref)
                    if fact:
                        text+=f'<li>{escape(fact["statement"])} <small>{escape(fact["limitation"])}</small></li>'
                text+='</ul>'
            else:
                text+=f'<p><b>Structured model claim:</b> {escape(c.get("metric"))} = {escape(c.get("value"))} {escape(c.get("unit", ""))}</p><p><b>Observation:</b> {escape(c.get("observation"))}</p>'
            text+=f'<p><b>Review cue (not a technique correction):</b> {escape(c.get("suggestion") or "No supported cue.")}</p><p><b>Uncertainty:</b> {escape(c.get("uncertainty"))}</p>'
            if c.get('visual_observation'):
                text+=f'<p><b>Unverified image description:</b> {escape(c["visual_observation"])} (source frames {escape(c.get("visual_frames"))}; requires visual review).</p>'
            if failed:text+='</details>'
            reviews.append(dict(condition=condition,claim_index=i,rep_id=c.get('rep_id'),
                factual_support='',invented_event='',unsupported_causal_claim='',appropriate_abstention='',
                reviewer='',expert_status='',notes=''))
        text+='</section>'
    text+='<h2>Execution summary</h2><table><tr><th>Condition</th><th>Model</th><th>Claims</th><th>Mechanical checks passed</th><th>Missing reps</th><th>Seconds</th></tr>'
    text+=''.join('<tr>'+''.join(f'<td>{escape(v)}</td>' for v in row)+'</tr>' for row in table)+'</table>'
    baseline=json.loads((root/'template_comparison.json').read_text())
    text+='<section><h2>Matched-rep deterministic template baseline</h2>'+''.join(f'<p>{escape(r["text"])}</p>' for r in baseline)+'</section></html>'
    (folder/'comparison.html').write_text(text,encoding='utf8')
    with (folder/'human_review_blank.csv').open('x',newline='',encoding='utf8') as f:
        fields=('condition','claim_index','rep_id','factual_support','invented_event','unsupported_causal_claim','appropriate_abstention','reviewer','expert_status','notes')
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(reviews)
    return folder/'comparison.html'
