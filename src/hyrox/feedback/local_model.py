"""Ollama loopback-only adapter; explicit execution, no downloads or cloud fallback."""
import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import urllib.request
import urllib.parse
import uuid

from ..exports import write_json
from ..pose import file_hash
from .io import read_json
from .protocol import digest, audit_response


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Local model requests must not redirect")


class LocalOllama:
    def __init__(self, endpoint="http://127.0.0.1:11434", timeout=600):
        url=urllib.parse.urlsplit(endpoint)
        if url.scheme!='http' or url.hostname not in ('127.0.0.1','::1') or url.username or url.password or url.path not in ('','/') or url.query or url.fragment:
            raise ValueError("Use a literal loopback HTTP endpoint without credentials/path")
        self.endpoint=endpoint.rstrip('/')
        self.timeout=timeout
        self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())

    def call(self,route,data=None):
        request=urllib.request.Request(self.endpoint+route,
            data=None if data is None else json.dumps(data,allow_nan=False).encode(),
            headers={'Content-Type':'application/json'},method='GET' if data is None else 'POST')
        with self.opener.open(request,timeout=self.timeout) as response:
            return json.load(response)

    def identity(self,model):
        if not isinstance(model,str) or 'cloud' in model.lower():
            raise ValueError("A locally installed non-cloud model is required")
        candidates=[m for m in self.call('/api/tags')['models'] if m.get('name')==model or m.get('model')==model]
        if len(candidates)!=1 or candidates[0].get('remote_host') or candidates[0].get('remote_model'):
            raise ValueError("Model not installed locally; no automatic pull/cloud fallback")
        detail=self.call('/api/show',dict(model=model))
        if detail.get('remote_host') or detail.get('remote_model'):
            raise ValueError("Cloud model is not permitted")
        return dict(model=model,digest=candidates[0]['digest'],details=candidates[0].get('details',{}),
                    capabilities=detail.get('capabilities',[]),runtime=self.call('/api/version'))


def response_schema(request,model):
    fields=dict(rep_id={'type':'integer'},status={'type':'string','enum':['observation','abstain']},
        evidence_frame={'type':'integer'},metric={'type':['string','null'],'enum':[None,'duration_s','ascent_fraction','wrist_minus_knee_peak_s','wrist_minus_hip_peak_s']},
        value={'type':['number','null']},observation={'type':'string'},suggestion={'type':'string'},
        uncertainty={'type':'string'},source_ids={'type':'array','items':{'type':'string'}})
    from .grounding import PROTOCOLS, schema_fields
    if request.get('protocol') in PROTOCOLS:
        fields = schema_fields(request)
    props=dict(request_sha256={'type':'string','const':request['request_sha256']},
               model={'type':'string','const':model},provider={'type':'string','const':'ollama_local'},
               claims={'type':'array','items':{'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}})
    return dict(type='object',properties=props,required=list(props),additionalProperties=False)


def make_payload(run_dir,request,model,seed=5810):
    root=Path(run_dir).resolve()
    images=[];image_records=[]
    for item in request['media']:
        path=(root/item['contact_sheet']).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('Media path must be an existing file inside the feedback run')
        if file_hash(path)!=item['contact_sheet_sha256']:
            raise ValueError('Frozen image checksum mismatch')
        images.append(base64.b64encode(path.read_bytes()).decode('ascii'))
        image_records.append(dict(rep_id=item['rep_id'],path=item['contact_sheet'],sha256=file_hash(path)))
    schema=response_schema(request,model)
    # The image model sees 3x3 contact sheets, not the native-rate MP4. Record this explicitly.
    transport_note=("Visual input consists of timestamped 3x3 contact sheets, one per listed repetition, "
        "ordered chronologically in reading order. Full MP4 clips are NOT provided to this model. "
        "Sparse images cannot resolve sub-frame or precise millisecond timing. "
        "Do not claim to observe all intermediate frames. "
        "In evidence-only mode there are no images. Return concise English descriptions, "
        "at most 60 words per observation/suggestion/uncertainty field. "
        "Use null metric/value when no reliable quantitative claim is available. "
        "Use provider ollama_local and the exact model and request hash in the schema.")
    from .grounding import PROTOCOLS
    # V2 has a longer dictionary. Do not duplicate its system instructions in the
    # user message; the frozen full request hash still binds those instructions.
    task={k:v for k,v in request.items() if k!='instructions'} if request.get('protocol') in PROTOCOLS else request
    content=json.dumps(dict(task=task,transport_note=transport_note,response_schema=schema),allow_nan=False)
    message=dict(role='user',content=content)
    if images:message['images']=images
    payload=dict(model=model,stream=False,messages=[dict(role='system',content=request['instructions']),message],
                 format=schema,options=dict(temperature=0,seed=seed,num_ctx=16384,num_predict=3000),keep_alive='5m')
    return payload,image_records


def run_local(run_dir,condition,*,model='qwen3-vl:4b-instruct',endpoint='http://127.0.0.1:11434',seed=5810,client=None):
    root=Path(run_dir).resolve()
    if condition not in ('evidence_only','video_only','video_plus_evidence'):
        raise ValueError('Unknown experiment condition')
    request=read_json(root/'requests'/f'{condition}.json')
    if digest({k:v for k,v in request.items() if k!='request_sha256'})!=request['request_sha256']:
        raise ValueError('Frozen request was modified')
    evidence=read_json(root/'evidence.json')
    if digest(evidence)!=request['evidence_sha256']:raise ValueError('Frozen evidence was modified')
    if request['status']=='blocked_missing_video':raise ValueError('Visual inputs are missing')
    client=client or LocalOllama(endpoint)
    identity=client.identity(model)
    if condition!='evidence_only' and 'vision' not in identity['capabilities']:
        raise ValueError('Visual condition requires an installed vision model')
    payload,images=make_payload(root,request,model,seed)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    output=root/'llm_runs'/condition/stamp
    output.mkdir(parents=True,exist_ok=False)
    wire_summary=json.loads(json.dumps(payload))
    for message in wire_summary['messages']:
        if 'images' in message:message['images']=['See frozen image hashes']*len(message['images'])
    write_json(output/'wire_request_without_base64.json',wire_summary)
    receipt=dict(condition=condition,model_identity=identity,request_sha256=request['request_sha256'],
                 wire_request_sha256=digest(payload),images=images,seed=seed,temperature=0,
                 visual_transport='timestamped contact sheets only, not full video',
                 endpoint=endpoint,network_scope='literal loopback; proxies and redirects disabled',
                 template_used_as_model_output=False,automatic_retries=0,status='started')
    write_json(output/'execution_started.json',receipt)
    start=time.monotonic()
    try:
        raw=client.call('/api/chat',payload)
        write_json(output/'raw_response.json',raw)
        response=json.loads(raw['message']['content'])
        if response.get('model')!=model or response.get('provider')!='ollama_local':
            raise ValueError('Returned model/provider metadata mismatch')
        write_json(output/'response.json',response)
        audit=audit_response(response,request,evidence)
        if raw.get('done_reason')=='length':
            raise ValueError('Model reached output limit; do not treat truncated output as complete')
        if client.identity(model)['digest']!=identity['digest']:
            raise ValueError('Installed model digest changed during inference')
        write_json(output/'audit.json',audit)
        from .grounding import PROTOCOLS, screened_feedback
        if request.get('protocol') in PROTOCOLS:
            write_json(output/'screened_feedback.json',screened_feedback(response,audit,request))
        receipt.update(status='completed',elapsed_s=time.monotonic()-start,
                       response_sha256=file_hash(output/'response.json'),
                       prompt_eval_count=raw.get('prompt_eval_count'),eval_count=raw.get('eval_count'),
                       expert_review='pending',mechanical_audit_is_accuracy=False)
    except Exception as exc:
        receipt.update(status='failed',elapsed_s=time.monotonic()-start,error=type(exc).__name__+': '+str(exc))
        write_json(output/'execution.json',receipt)
        raise
    write_json(output/'execution.json',receipt)
    return output
