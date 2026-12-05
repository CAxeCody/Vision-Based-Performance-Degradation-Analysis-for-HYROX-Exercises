"""One local page connecting source replay, depth validity and grounded AQA."""
import html
from pathlib import Path

from .coach import VERSION
from hyrox.exports import write_table


EVIDENCE_LABELS = {
    'pose_measurements': 'Pose measurements',
    'sparse_selector': 'Sparse image review',
    'saved_dense_frames': 'Saved dense frame review',
    'sparse_and_saved_dense': 'Sparse image review and saved dense frames',
    'none': 'Visual review unavailable',
}
ITEM_LABELS = {
    'measurement': 'Measurement',
    'observation': 'Replay observation',
    'no_clear_difference': 'No clear difference in the sampled images',
    'conditional_correction': 'Conditional practice cue',
    'abstention': 'Evidence inconclusive',
    'detection_error': 'Detection error',
    'unavailable': 'Visual review unavailable',
}


def visual_item(outcome, model_status):
    """Describe the published screen, after all checks have been applied."""
    outcome = outcome or {}
    screen = outcome.get('screen', {})
    if not screen.get('accepted'):
        run_status = 'no_result' if model_status.startswith('completed') else model_status
        return dict(feedback_type='unavailable', evidence_source='none',
                    review_status=outcome.get('status', run_status))

    receiving = outcome.get('receiving_evidence')
    ascent = outcome.get('ascent_evidence') or {}
    source = 'sparse_selector'
    if receiving is not None:
        # An unrelated selector cue can survive alongside an attached receiving note.
        # A suppressed selector pattern in the audit alone is not a displayed cue.
        sparse_contributed = screen['status'] not in ('sampled_receiving_evidence', 'detection_error')
        if screen['status'] == 'sampled_receiving_evidence' and not ascent:
            sparse_contributed = outcome.get('raw_selector_pattern') == 'separate_rise_and_arm_motion'
        source = 'sparse_and_saved_dense' if sparse_contributed else 'saved_dense_frames'

    if screen['status'] == 'detection_error':
        kind = 'detection_error'
    elif screen.get('action'):
        kind = 'conditional_correction'
    elif screen.get('pattern') == 'cannot_tell':
        kind = 'abstention'
    elif screen.get('pattern') == 'no_clear_difference':
        kind = 'no_clear_difference'
    elif (screen['status'] == 'sampled_receiving_evidence' and receiving is not None
          and receiving['state'] == 'unresolved' and not receiving.get('player_intervals_s')
          and not ascent.get('markers')):
        kind = 'abstention'
    else:
        kind = 'observation'
    return dict(feedback_type=kind, evidence_source=source, review_status=screen['status'])


def review_row(assessment, report_id, plan, condition, item, *, observation='', next_check='',
               action='', ascent_observation=''):
    kind = item['feedback_type']
    offered = kind == 'conditional_correction' and bool(action)
    can_review_observation = kind in ('measurement', 'observation', 'no_clear_difference', 'conditional_correction')
    return dict(video_id=assessment['video_id'], run_id=assessment['run_id'], coach_report_id=report_id,
                rep_id=plan['rep_id'], reference_rep_id=plan['reference_rep_id'], **item,
                correction_offered=offered, condition=condition,
                observation=observation, next_check=next_check, action=action if offered else '',
                ascent_observation=ascent_observation, report_link=f'report.html#comparison-{plan["rep_id"]}',
                supported='' if can_review_observation else 'not_applicable',
                specific='' if can_review_observation else 'not_applicable',
                actionable='' if offered else 'not_applicable',
                unnecessary_correction='' if offered else 'not_applicable',
                reviewer='', reviewer_qualification='', notes='')


def hand_review_html(review):
    """Expose the relevant target frame and any change in its reported time bracket."""
    if not review:
        return ''
    parts = []
    conflicts = review['target_ascent_conflicts']
    if conflicts:
        end = (review['original_frames'] or [None])[-1]
        frame = next((f for f in conflicts if f['frame']==end),conflicts[0])
        sides = ' and '.join(side.lower() for side in frame['sides'])
        url = html.escape(Path(frame['image']).resolve().as_uri(),quote=True)
        count = len(conflicts)
        count_label = 'one sample' if count == 1 else f'{count} samples'
        parts.append(f'<p>The pose and image classifier disagree in {count_label} during this ascent. '
                     f'Open <a href="{url}">frame {frame["frame"]} at {frame["time_s"]:.2f} s</a>. '
                     f'The pose places the {html.escape(sides)} wrist and fingertips below eye height. '
                     'The overhead label was withheld for that frame.</p>')
    if review['original_frames'] != review['reviewed_frames']:
        def bracket(times):
            return f'{times[0]:.3f}–{times[1]:.3f} s' if times is not None else 'unresolved'
        parts.append('<p>Hands-overhead transition from the images alone: '
                     +bracket(review['original_time_s'])+'. After checking the pose: '
                     +bracket(review['reviewed_time_s'])+'.</p>')
    return ''.join(parts)


def write_report(output, assessment, validity, plans, media, outcomes, video, annotated=None, depth_cards=(),
                 *, model_status='disabled', export_review=False):
    output=Path(output)
    esc=lambda s:html.escape(str(s),quote=True)
    source=Path(video).resolve().as_uri()
    def replay(rid,start,end):
        return f'<a href="{esc(source)}#t={start:.3f},{end:.3f}" onclick="seek({start:.3f},{end:.3f});return false">Replay Rep {rid}: {start:.2f}–{end:.2f}s</a>'
    text='''<!doctype html><html lang="en"><meta charset="utf-8"><title>Wall Ball coaching review</title>
<style>body{max-width:1180px;margin:auto;padding:28px;font:17px/1.55 system-ui;color:#17283b;background:#f3f6f9}section{background:white;border:1px solid #dae2ea;border-radius:12px;padding:24px;margin:20px 0}video{max-height:600px;max-width:100%}img{max-width:100%}table{border-collapse:collapse;width:100%;font-size:14px}td,th{text-align:left;border-bottom:1px solid #ddd;padding:8px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}.note{background:#fff3d8;padding:15px;border-radius:8px}a{color:#076b79}.cue{border-left:4px solid #117e71;padding-left:16px}code{overflow-wrap:anywhere}</style>
<h1>Wall Ball: evidence and practical feedback</h1>'''
    text+=f'<p>{VERSION} · {esc(assessment["video_id"])} · {len(assessment["records"])} candidate repetitions</p>'
    text+='<p class="note">Depth validity and movement quality are separate. AQA describes changes within this recording; it is not a validated quality or fatigue score. References are earlier observations, not ideal examples.</p>'
    text+=f'<section id="player"><video id="source" src="{esc(source)}" controls preload="metadata"></video><p>Original video; replay links below seek to exact source times.</p>'
    if annotated:text+=f'<p><a href="{esc(Path(annotated).resolve().as_uri())}">Open English scoreboard + skeleton video</a> (depth labels only)</p>'
    text+='</section><section><h2>Every repetition</h2><table><tr><th>Rep / source replay</th><th>Depth</th><th>Full validity</th><th>AQA evidence</th></tr>'
    by_valid={int(r['rep_id']):r for r in validity};by_model={r['rep_id']:r for r in outcomes}
    visual = {p['rep_id']: visual_item(by_model.get(p['rep_id']), model_status) for p in plans}
    review_rows = []
    for r in assessment['records']:
        v=by_valid.get(r['rep_id'],{})
        detection=bool(r['exclusion_reason'])
        model=by_model.get(r['rep_id'])
        if model and model.get('screen',{}).get('status')=='detection_error':detection=True
        label='Detection error' if detection else 'Eligible' if r['eligible'] else 'Insufficient evidence'
        if not detection and r['rep_id'] in visual:
            label += ' · ' + ITEM_LABELS[visual[r['rep_id']]['feedback_type']]
        depth='Not interpreted' if detection else v.get('depth_color','Unverified')
        full='Unverified' if detection else v.get('overall_validity','Unverified')
        text+=f'<tr><td>{replay(r["rep_id"],r["start_frame"]/assessment["fps"],r["end_frame"]/assessment["fps"])}</td><td>{esc(depth)}</td><td>{esc(full)}</td><td>{esc(label)}</td></tr>'
    text+='</table><p>Each selected comparison below identifies its source. Target contact requires separate evidence.</p></section>'
    if depth_cards:
        text+='<section><h2>Depth-related practice priorities</h2>'
        for c in depth_cards:
            text+=f'<div class="cue"><h3>Rep {c["rep_id"]}, bottom {c["timestamp_s"]:.2f}s</h3><p>{esc(c["observation"])}</p><p><b>Try:</b> {esc(c["action"])}</p><p><b>Next check:</b> {esc(c["next_check"])}</p><p>Evidence: {esc(c["source"])} · {esc(c["status"])}</p></div>'
        text+='</section>'
    by_media={m['rep_id']:m for m in media}
    for plan in plans:
        rid=plan['rep_id'];item=by_media.get(rid);result=by_model.get(rid)
        display = visual[rid]
        checked = result.get('screen', {}) if result else {}
        detection = display['feedback_type'] == 'detection_error'
        measured = dict(feedback_type='detection_error' if detection else 'measurement',
                        evidence_source='none' if detection else 'pose_measurements',
                        review_status='excluded' if detection else 'displayed')
        review_rows.append(review_row(assessment, output.name, plan, 'measured_explanation', measured,
                                      observation='' if detection else plan['observation']))
        ascent = result.get('ascent_evidence') if result and not detection else None
        review_rows.append(review_row(assessment, output.name, plan, 'local_visual_suggestion', display,
                                      observation=checked.get('title', '') if checked.get('accepted') else '',
                                      next_check=checked.get('next_check', '') if checked.get('accepted') else '',
                                      action=checked.get('action') or '',
                                      ascent_observation=ascent['observation'] if ascent else ''))
        text+=f'<section id="comparison-{rid}"><h2>Rep {rid} versus Rep {plan["reference_rep_id"]}</h2>'
        if not detection:
            text+=f'<p><b>Measured:</b> {esc(plan["observation"])}</p>'
        for role in ('target','reference'):
            q=rid if role=='target' else plan['reference_rep_id']
            text+=f'<p>{replay(q,plan[role+"_start_frame"]/plan["fps"],plan[role+"_end_frame"]/plan["fps"])}</p>'
        if detection:
            text+=f'<p><b>Detection error.</b> {esc(checked["next_check"])}</p><p>{esc(EVIDENCE_LABELS[display["evidence_source"]])}</p></section>'
            continue
        if checked.get('accepted'):
            text+=f'<div class="cue"><p><b>{esc(EVIDENCE_LABELS[display["evidence_source"]])} · {esc(ITEM_LABELS[display["feedback_type"]])}</b></p><p>{esc(checked["title"])}</p>'
            if checked['action']:text+=f'<p><b>If confirmed on replay, try:</b> {esc(checked["action"])}</p>'
            text+=f'<p><b>Next check:</b> {esc(checked["next_check"])}</p><p>Source frames: target {esc(checked["target_frames"])}, reference {esc(checked["reference_frames"])}. Frame citations are checked mechanically; visual interpretation still needs review.</p></div>'
        else:
            state=display['review_status']
            text+=f'<p>Visual model: {esc(state)}. No model-generated coaching displayed.</p>'
        if ascent:
            text += f'<div class="cue"><h3>Ascent in Rep {rid}</h3><p>{esc(ascent["observation"])}</p>'
            text += hand_review_html(ascent.get('hand_review'))
            for marker in ascent['markers'].values():
                lo, hi = marker['time_s']
                text += f'<p>{esc(marker["label"])} · {lo:.2f}–{hi:.2f} s</p>'
            if ascent['markers']:
                text += f'<p>{replay(rid,*ascent["replay_s"])}</p>'
                text += '<p>Follow the hands relative to the head as the body straightens. These still-frame markers leave the start of arm movement and any pause unverified.</p>'
            text += '</div>'
        if item:
            text+='<div class="pair">'+''.join(f'<div><b>{role.title()}</b><img src="{esc(Path(item[role+"_image"]).relative_to(output).as_posix())}" alt="{role} source frames"></div>' for role in ('target','reference'))+'</div>'
        text+='<details><summary>Exact measurements and definitions</summary><table><tr><th>Metric</th><th>Target</th><th>Reference</th><th>Difference</th><th>Definition</th></tr>'
        for f in plan['facts']:
            text+='<tr>'+''.join(f'<td>{esc(x)}</td>' for x in (f['metric'],f"{f['target']:.3f} {f['unit']}",f"{f['reference']:.3f}",f"{f['difference']:+.3f}",f['definition']))+'</tr>'
        text+='</table></details></section>'
    sources = {v['evidence_source'] for v in visual.values()}
    text += '<section><h2>How to read the evidence</h2><p>Pose measurements compare repetitions within this recording.</p>'
    if sources & {'sparse_selector', 'sparse_and_saved_dense'}:
        text += '<p>The sparse selector used target and reference image sheets. Its cited cells map back to the source frames.</p>'
    if sources & {'saved_dense_frames', 'sparse_and_saved_dense'}:
        text += '<p>Saved dense reviews use earlier classifications of individual video frames. The time ranges show where the sampled visual states changed.</p>'
    if any((r.get('ascent_evidence') or {}).get('hand_review') for r in outcomes
           if r.get('screen', {}).get('status') != 'detection_error'):
        text += '<p>The hands-overhead check also uses observed wrist and fingertip landmarks at the sampled times.</p>'
    if export_review and review_rows:
        text += ('<p>The <a href="coaching_review_blank.csv">feedback review sheet</a> identifies the displayed evidence and any practice cue. '
                 'Reviewers can rate a correction when one was offered.</p>')
    text += '''<p>Camera perspective affects the visible motion. Establishing coaching benefit requires separate evaluation.</p><p><a href="https://www.crossfit.com/essentials/the-wall-ball">CrossFit Wall Ball movement guidance</a></p></section>
<script>
const v=document.getElementById('source');
let end=null, generation=0;
function finish(time){
    if(end===null||v.seeking||time<end-.0005)return false;
    const last=end;end=null;v.pause();v.currentTime=last;return true;
}
function watch(token){
    if(token!==generation||end===null||!v.requestVideoFrameCallback)return;
    v.requestVideoFrameCallback((_,frame)=>{if(token===generation&&!finish(frame.mediaTime))watch(token);});
}
async function seek(a,b){
    const token=++generation;
    end=null;v.pause();
    document.getElementById('player').scrollIntoView({behavior:'smooth'});
    if(v.readyState<1)await new Promise(resolve=>v.addEventListener('loadedmetadata',resolve,{once:true}));
    if(token!==generation)return;
    if(v.seeking||Math.abs(v.currentTime-a)>.0005){
        const ready=new Promise(resolve=>v.addEventListener('seeked',resolve,{once:true}));
        v.currentTime=a;await ready;
    }
    if(token!==generation)return;
    end=b;
    try{await v.play();watch(token);}catch{if(token===generation)end=null;}
}
v.addEventListener('timeupdate',()=>{if(!v.paused)finish(v.currentTime);});
</script></html>'''
    if export_review and review_rows and (output/'coaching_review_blank.csv').exists():
        raise FileExistsError(output/'coaching_review_blank.csv')
    with (output/'report.html').open('x',encoding='utf8') as stream:stream.write(text)
    if export_review and review_rows:
        write_table(output/'coaching_review_blank.csv', review_rows, tuple(review_rows[0]))
