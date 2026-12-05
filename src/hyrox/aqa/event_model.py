"""Independent full-size frame states -> auditable coarse temporal candidates.

Each model call sees ONE frame, without pose metrics or adjacent images. A
hash-bound state bank lets sparse/dense arms reuse identical per-frame predictions
without giving the sparse arm extra temporal context. No generated advice.
"""
import base64
import hashlib
import json
from pathlib import Path
import time

from ..feedback.local_model import LocalOllama
from ..exports import write_json
from ..pose import file_hash
from .event_review import case_fingerprint,screen_events,validate_media,empty_response
from .event_explanation import summarize_postures

SYSTEM='''Inspect ONE original frame of the foreground Wall Ball athlete.
Classify only what this image shows. Ignore other people, captions, clocks and UI.
ball_relation: separated if there is a visible gap from the ball to BOTH hands;
apparent_contact if the ball appears to meet or be supported by a hand; unclear if
the ball/hands are hidden, blurred, truncated or the relationship cannot be seen.
Apparent 2D contact is NOT proof of a secure catch or physical contact.
body_position: upright if knees/hips appear near-straight; bent if there is visible
squatting/knee-hip bending; unclear if the body or relevant joints are not visible.
arm_position: above_head if hands extend above the head; front if hands are held
around the chest/face; low if hands are low; unclear if hidden/ambiguous.
Do not infer earlier/later frames, timing, motion quality, effort or validity.
Return only the requested three categorical fields. Use unclear rather than guess.'''
FIELDS={'ball_relation':['separated','apparent_contact','unclear'],
        'body_position':['upright','bent','unclear'],
        'arm_position':['above_head','front','low','unclear']}
SCHEMA=dict(type='object',properties={k:dict(type='string',enum=v) for k,v in FIELDS.items()},
            required=list(FIELDS),additionalProperties=False)


def _runs(values,wanted):
    out=[];start=None
    for i,v in enumerate([*values,None]):
        if v==wanted and start is None:start=i
        if v!=wanted and start is not None:out.append((start,i));start=None
    return out


def _transition(values,before,after,*,a=0,b=None):
    """Two agreeing samples on each side; uncertain samples widen the bracket."""
    b=len(values) if b is None else b;candidates=[]
    for lo,hi in _runs(values,after):
        if lo<a or lo>=b or hi-lo<2:continue
        j=lo-1
        while j>=a and values[j]=='unclear':j-=1
        if j-1>=a and values[j]==before and values[j-1]==before:candidates.append((j,lo))
    return candidates


def states_to_response(case,states):
    """Coarse event proxies, not resegmentation. Bent posture cannot localize bottom."""
    plan,media=case['plan'],case['media'];response=empty_response(plan['rep_id'])
    for role in ('target','reference'):
        cells=list(media[role+'_cells']);frames=list(media[role+'_cells'].values())
        rows=[states.get(str(f),{k:'unclear' for k in FIELDS}) for f in frames]
        body=[r['body_position'] for r in rows];ball=[r['ball_relation'] for r in rows];arms=[r['arm_position'] for r in rows]
        window=media['windows'][role]
        bends=[(a,b) for a,b in _runs(body,'bent') if b-a>=2 and
            frames[b-1]>=window['rep_start_frame'] and frames[a]<window['rep_end_frame']]
        out=response[role]
        if not bends:continue
        anchor=plan.get(role+'_bottom_frame')
        if anchor is None:
            bend_a,bend_b=max(bends,key=lambda x:x[1]-x[0])
        else:
            # Expanded context may include the preceding squat. Keep the frozen
            # shared bottom as the cycle anchor; do not resegment or pick a
            # longer, unrelated bend from a neighbouring repetition.
            bend_a,bend_b=min(bends,key=lambda x:(max(0,frames[x[0]]-anchor,anchor-frames[x[1]-1]),-(x[1]-x[0])))
        out['view_status']='usable'
        def set_event(name,pair):
            if pair is not None:
                lo,hi=pair
                out['events'][name]=dict(status='observed',before_cell=cells[lo],after_cell=cells[hi])
        down=[p for p in _transition(body,'upright','bent',b=bend_a+1) if p[1]==bend_a]
        up=[p for p in _transition(body,'bent','upright',a=bend_a) if p[0]>=bend_b-1]
        set_event('descent',down[-1] if down else None);set_event('rise_settled',up[0] if up else None)
        receives=_transition(ball,'separated','apparent_contact',b=bend_b)
        set_event('receive',receives[-1] if receives else None)
        arms_up=_transition(arms,'front','above_head',a=bend_a)
        set_event('arm_rise',arms_up[0] if arms_up else None)
        releases=_transition(ball,'apparent_contact','separated',a=bend_a)
        set_event('release',releases[0] if releases else None)
        # Only the approach to this squat is relevant to receiving. A hold
        # after its throw must not be mistaken for a pre-squat pause.
        last_separated=max((i for i in range(bend_a) if ball[i]=='separated'),default=-1)
        last_prior_bend=max((i for i in range(bend_a) if body[i]=='bent'),default=-1)
        held=[i for i in range(max(last_separated,last_prior_bend)+1,bend_a)
              if body[i]=='upright' and ball[i]=='apparent_contact']
        if len(held)>12:held=[held[round(i*(len(held)-1)/11)] for i in range(12)]
        out['upright_ball_held_cells']=[cells[i] for i in held]
    return response


def posture_proxy_details(case,states,checked):
    """Name the actual estimands and retain consecutive sampled-span evidence.

    A state crossing is an imperfect proxy for an event, not an observed onset.
    Two separated held samples cannot prove continuous control between them.
    """
    if not checked.get('accepted'):return checked
    checked['estimator_kind']='single_frame_posture_transitions'
    descriptions={
        'receive':'separated-to-apparent-overlap crossing; not verified secure receipt',
        'descent':'near-upright-to-visibly-bent crossing; later than true onset in general',
        'bottom':'not estimated from categorical posture states',
        'rise_settled':'visibly-bent-to-near-upright crossing; not anatomical full extension',
        'arm_rise':'hands-front-to-above-head crossing; not start of arm movement',
        'release':'apparent-overlap-to-separated crossing in the ascent region; direction not verified',
    }
    checked['event_estimands']=descriptions
    for role in ('target','reference'):
        data=checked['roles'][role]
        for name,e in data['events'].items():
            if e['status']=='observed':
                e['provenance']='coarse_transition_of_predicted_single_frame_states'
                e['estimand']=descriptions[name]
        mapping=case['media'][role+'_cells'];frames=list(mapping.values())
        candidates=set(data['upright_ball_held_frames'])
        if candidates and states:
            lo,hi=min(candidates),max(candidates)
            candidates={f for f in frames if lo<=f<=hi and
                states.get(str(f),{}).get('body_position')=='upright' and
                states.get(str(f),{}).get('ball_relation')=='apparent_contact'}
        values=['held' if f in candidates else 'other' for f in frames]
        runs=[(a,b) for a,b in _runs(values,'held') if b-a>=2]
        spans=[]
        for a,b in runs:
            fs=frames[a:b];ts=case['media']['frame_timestamps_s']
            gaps=[ts[str(y)]-ts[str(x)] for x,y in zip(fs,fs[1:])]
            # This is a sampled observation span. Preserve the largest unseen
            # interval rather than claiming every intervening frame agrees.
            spans.append(dict(frames=fs,sample_span_s=ts[str(fs[-1])]-ts[str(fs[0])],
                max_unsampled_gap_s=max(gaps),continuous_hold_verified=False))
        data['apparent_upright_overlap_run']=max(spans,key=lambda s:s['sample_span_s']) if spans else None
    return checked


def run_event_model(cases,output,*,model='qwen3-vl:4b-instruct',endpoint='http://127.0.0.1:11434',
                    seed=5810,client=None,state_bank=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    client=client or LocalOllama(endpoint);identity=client.identity(model)
    if 'vision' not in identity['capabilities']:raise ValueError('Vision model required')
    write_json(output/'identity.json',identity)
    options=dict(temperature=0,seed=seed,num_ctx=8192,num_predict=160)
    protocol=dict(system=SYSTEM,schema=SCHEMA,model_digest=identity['digest'],options=options)
    protocol_sha=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    bank=Path(state_bank or output/'state_bank')/protocol_sha;bank.mkdir(parents=True,exist_ok=True)
    write_json(output/'protocol.json',dict(protocol,protocol_sha256=protocol_sha,
        visual_task='one full-size original frame per call; no temporal context or pose metrics',
        aggregation='Two consecutive state agreements on both sides; unknown gaps retained as interval uncertainty.'))
    outcomes=[];new_calls=0;reused=0
    for index,case in enumerate(cases,1):
        plan,media=case['plan'],case['media'];validate_media(plan,media)
        record=output/f'{index:03d}';record.mkdir();write_json(record/'case.json',case)
        start=time.monotonic();states={};receipts=[]
        wanted=sorted({f for role in ('target','reference') for f in media[role+'_cells'].values()})
        for f in wanted:
            item=media['review_frames'][str(f)];path=Path(item['path'])
            if file_hash(path)!=item['sha256']:raise ValueError('Frozen source frame changed')
            cached=bank/(item['sha256']+'.json')
            if cached.exists():
                saved=json.loads(cached.read_text(encoding='utf8'))
                if saved.get('protocol_sha256')!=protocol_sha or saved.get('image_sha256')!=item['sha256']:
                    raise ValueError('Frame-state cache identity mismatch')
                reused+=1
            else:
                payload=dict(model=model,stream=False,think=False,format=SCHEMA,
                    messages=[dict(role='system',content=SYSTEM),dict(role='user',content='Classify the foreground athlete in this one image.',
                       images=[base64.b64encode(path.read_bytes()).decode('ascii')])],options=options,keep_alive='10m')
                saved=dict(protocol_sha256=protocol_sha,image_sha256=item['sha256'],image_path=str(path),status='started')
                try:
                    raw=client.call('/api/chat',payload);saved['raw_response']=raw
                    if raw.get('done_reason')=='length':raise ValueError('Truncated frame classification')
                    state=json.loads(raw['message']['content'])
                    if not isinstance(state,dict) or set(state)!=set(FIELDS) or any(state[k] not in v for k,v in FIELDS.items()):
                        raise ValueError('Invalid categorical frame states')
                    saved.update(status='parsed',states=state)
                except (ValueError,KeyError,OSError,RuntimeError) as exc:
                    saved.update(status='failed',error=type(exc).__name__+': '+str(exc))
                write_json(cached,saved);new_calls+=1
                if new_calls%25==0:print(f'Full-frame state extraction: {new_calls} new calls, {reused} reused',flush=True)
            states[str(f)]=saved.get('states',{k:'unclear' for k in FIELDS})
            receipts.append(dict(frame=f,image_sha256=item['sha256'],state_file=str(cached),status=saved['status']))
        response=states_to_response(case,states);write_json(record/'response.json',response)
        write_json(record/'frame_states.json',dict(states=states,receipts=receipts))
        checked=posture_proxy_details(case,states,screen_events(plan,response,media))
        result=dict(case_id=case['case_id'],case_fingerprint=case_fingerprint(case),density=media['density'],
            status='screened' if checked['accepted'] else 'withheld',checked=checked,
            summary=summarize_postures(case,checked),elapsed_s=time.monotonic()-start,
            frame_state_successes=sum(r['status']=='parsed' for r in receipts),frame_state_requests=len(receipts),
            event_scope='Coarse visual-state transitions; bottom is not localized; no expert labels.')
        write_json(record/'outcome.json',result);outcomes.append(result)
        print(f'Event states {case["case_id"]} {media["density"]}: {result["status"]} ({result["elapsed_s"]:.1f}s)',flush=True)
    if client.identity(model)['digest']!=identity['digest']:raise RuntimeError('Model changed during event review')
    write_json(output/'execution.json',dict(protocol='observable_event_intervals_v3_named_proxies',
        protocol_sha256=protocol_sha,model_identity=identity,seed=seed,temperature=0,
        state_bank=str(bank),new_frame_calls=new_calls,reused_frame_predictions=reused,results=outcomes,
        code_sha256={p.name:file_hash(p) for p in Path(__file__).parent.glob('event_*.py')},
        no_training=True,automatic_retries=0,expert_quality_accuracy=None,model_prose_used_as_advice=False))
    return outcomes
