"""Small local vision task: select a supported interpretation, never invent metrics."""
import base64
import json
from pathlib import Path
import time

from ..feedback.local_model import LocalOllama
from ..exports import write_json
from ..pose import file_hash
from .coach import screen

SYSTEM = '''You inspect paired source-image sequences of one Wall Ball athlete.
Image 1 is TARGET; image 2 is REFERENCE. Read each sheet left-to-right, top-to-bottom.
Use the printed cell IDs T01, T02, ... or R01, R02, ... as evidence locators.
These are sparse original frames, NOT continuous video or evenly spaced samples.
Cell numbers are NOT timestamps. You are NOT given measured time or angle values.
Do NOT make numerical claims or say the timing is identical/faster/slower.
Reference means a same-recording observation, NOT ideal or expert technique.
Ignore screen-recording controls, phone clocks, captions and other UI text.
Inspect visible ball/hand/body relationships. For the receiving question:
- Ball still airborne while the athlete is upright, followed by receiving into
  the squat, supports normal_return_wait; this is not a mistake.
- Only use extra_reset_after_catch if a separate hold/reset AFTER a clearly
  visible catch is evident. Standing while the ball is in the air is not a reset.
- A lower wrist alone does not establish a late catch.
If images do not establish the ordering, say cannot_tell.
Ball-target contact, force, injury, spinal
alignment, fatigue and official validity cannot be established here.
Choose only an allowed pattern. Cite at least two target and two reference frames
for a sequence comparison. If you cannot see the claimed difference, choose
no_clear_difference or cannot_tell. detection_error means identity/pose mismatch,
not poor exercise technique. Do not prescribe anything; the application attaches
a reviewed conditional cue only after screening. Rationale should be one short
sentence about visible content. It is retained for audit, not shown as advice.'''


def run_model(plans, media, output, *, model='qwen3-vl:4b-instruct',
              endpoint='http://127.0.0.1:11434', seed=5810, client=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    client=client or LocalOllama(endpoint)
    identity=client.identity(model)
    if 'vision' not in identity['capabilities']:raise ValueError('Local model lacks vision capability')
    write_json(output/'identity.json',identity)
    outcomes=[]
    media_by_rep={m['rep_id']:m for m in media}
    for plan in plans:
        item=media_by_rep[plan['rep_id']]
        record=output/f'R{plan["rep_id"]:03d}';record.mkdir(exist_ok=False)
        props=dict(rep_id=dict(type='integer',const=plan['rep_id']),
                   pattern=dict(type='string',enum=plan['allowed_patterns']),
                   target_frames=dict(type='array',items=dict(type='string',enum=list(item['target_cells']))),
                   reference_frames=dict(type='array',items=dict(type='string',enum=list(item['reference_cells']))),
                   rationale=dict(type='string'))
        schema=dict(type='object',properties=props,required=list(props),additionalProperties=False)
        images=[]
        for role in ('target','reference'):
            path=Path(item[role+'_model_image'])
            if file_hash(path)!=item[role+'_model_sha256']:raise ValueError('Frozen evidence image changed')
            images.append(base64.b64encode(path.read_bytes()).decode('ascii'))
        task=dict(rep_id=plan['rep_id'],question='Compare the visible receiving, rise and arm-motion sequence.',
                  candidate_category=plan['category'],allowed_patterns=plan['allowed_patterns'],
                  evidence_cells={role:list(item[role+'_cells']) for role in ('target','reference')},
                  no_numeric_measurements_provided=True)
        payload=dict(model=model,stream=False,think=False,format=schema,
            messages=[dict(role='system',content=SYSTEM),dict(role='user',content=json.dumps(task),images=images)],
            options=dict(temperature=0,seed=seed,num_ctx=16384,num_predict=900),keep_alive='10m')
        wire=dict(payload,messages=[payload['messages'][0],dict(payload['messages'][1],images=['Image hashes in media.json']*2)])
        write_json(record/'request.json',wire);write_json(record/'media.json',item)
        start=time.monotonic()
        outcome=dict(rep_id=plan['rep_id'],status='started')
        try:
            response=client.call('/api/chat',payload)
            write_json(record/'raw_response.json',response)
            parsed=json.loads(response['message']['content'])
            mapped=dict(parsed)
            for role in ('target','reference'):
                mapped[role+'_frames']=[item[role+'_cells'][c] for c in parsed[role+'_frames']]
            write_json(record/'mapped_response.json',mapped)
            checked=screen(plan,mapped,item)
            outcome.update(status='screened' if checked['accepted'] else 'withheld',screen=checked)
            write_json(record/'parsed_response.json',parsed)
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            outcome.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        outcome['elapsed_s']=time.monotonic()-start
        write_json(record/'outcome.json',outcome);outcomes.append(outcome)
        print(f"Local visual review R{plan['rep_id']}: {outcome['status']} ({outcome['elapsed_s']:.1f}s)",flush=True)
    final=client.identity(model)
    if final['digest']!=identity['digest']:raise RuntimeError('Model weights changed during review')
    write_json(output/'execution.json',dict(model_identity=identity,seed=seed,temperature=0,
        protocol='visual_relations_v2',visual_input='Sparse original frames with cell IDs; timestamps and measurements withheld from model',
        automatic_retries=0,results=outcomes,expert_accuracy=None,
        metric_numbers_generated_by_model=False,raw_prose_used_as_coaching=False))
    return outcomes
