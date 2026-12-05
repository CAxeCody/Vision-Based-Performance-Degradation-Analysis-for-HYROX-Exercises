"""Local transport/provenance tests with explicit fake responses, not model evaluation."""
import json
import urllib.error
from pathlib import Path
import pytest
from test_feedback import synthetic_run
from run_wall_ball_feedback import run_feedback
from hyrox.feedback.local_model import LocalOllama,NoRedirect,make_payload,run_local


@pytest.mark.parametrize('endpoint',['https://127.0.0.1:11434','http://example.com','http://localhost:11434',
    'http://127.0.0.1.evil.com','http://user@127.0.0.1','http://127.0.0.1/path','http://127.0.0.1/?q=x'])
def test_remote_or_ambiguous_endpoints_rejected(endpoint):
    with pytest.raises(ValueError):LocalOllama(endpoint)


def test_redirect_and_cloud_model_rejected():
    with pytest.raises(ValueError):NoRedirect().redirect_request(None,None,302,'',{},'https://example.com')
    client=LocalOllama()
    with pytest.raises(ValueError):client.identity('cloud-model')
    client.call=lambda route,data=None:{'models':[dict(name='a',digest='d',remote_host='example.com')]}
    with pytest.raises(ValueError):client.identity('a')


class FakeClient:
    """Fixture-only model, never used by the production command."""
    calls=0
    def identity(self,model):return dict(model=model,digest='synthetic',capabilities=['vision'],runtime={'version':'fixture'})
    def call(self,route,payload):
        assert route=='/api/chat'
        self.calls+=1
        task=json.loads(payload['messages'][1]['content'])['task']
        response=dict(request_sha256=task['request_sha256'],model=payload['model'],provider='ollama_local',claims=[
            dict(rep_id=1,status='observation',evidence_frame=30,metric='duration_s',value=3,
                 observation='SYNTHETIC TEST FIXTURE ONLY.',suggestion='',uncertainty='Not an actual model result.',source_ids=['CF_WALL_BALL'])])
        return dict(message={'content':json.dumps(response)},done_reason='stop',prompt_eval_count=1,eval_count=1)


def test_local_execution_records_raw_response_without_retry_or_template_substitution(tmp_path):
    root=run_feedback(synthetic_run(tmp_path/'input',1),tmp_path/'out',view_reviewed=True,protocol='legacy_v1')
    client=FakeClient()
    output=run_local(root,'evidence_only',model='fixture-only',client=client)
    assert client.calls==1
    receipt=json.loads((output/'execution.json').read_text())
    assert receipt['status']=='completed' and receipt['template_used_as_model_output'] is False
    audit=json.loads((output/'audit.json').read_text())
    assert audit['mechanical_checks_passed']==1 and audit['expert_correctness'] is None
    with pytest.raises(ValueError):run_local(root,'video_only',client=client)
    assert client.calls==1


def test_failed_or_invalid_model_output_is_saved_and_not_repaired(tmp_path):
    root=run_feedback(synthetic_run(tmp_path/'input',1),tmp_path/'out',view_reviewed=True)
    client=FakeClient()
    client.call=lambda route,payload:{'message':{'content':'not json'}}
    with pytest.raises(json.JSONDecodeError):run_local(root,'evidence_only',model='fixture-only',client=client)
    records=list((root/'llm_runs').rglob('execution.json'))
    assert len(records)==1
    assert json.loads(records[0].read_text())['status']=='failed'
    assert not list((root/'llm_runs').rglob('response.json'))
    assert list((root/'llm_runs').rglob('raw_response.json'))


def test_external_image_path_and_changed_hash_rejected(tmp_path):
    root=run_feedback(synthetic_run(tmp_path/'input',1),tmp_path/'out',view_reviewed=True)
    req=json.loads((root/'requests/evidence_only.json').read_text())
    req['media']=[dict(rep_id=1,contact_sheet='../secret.jpg',contact_sheet_sha256='bad')]
    with pytest.raises(ValueError):make_payload(root,req,'fixture')
    f=root/'fixture.jpg';f.write_bytes(b'not-a-real-image')
    req['media'][0]['contact_sheet']='fixture.jpg'
    with pytest.raises(ValueError,match='checksum'):make_payload(root,req,'fixture')
