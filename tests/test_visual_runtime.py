from unittest.mock import Mock
import pytest
from visual_runtime import VisualRuntime


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.setenv('VISUAL_SHARED_ENABLED','true')
    monkeypatch.setenv('VISUAL_SHARED_VALIDATED','true')
    monkeypatch.setenv('VISUAL_MODEL_REVISION','pinned-fixture')
    session=Mock();session.post.return_value.json.return_value={
        'choices':[{'finish_reason':'stop','message':{'content':'{"objects":[]}'}}], 'usage':{'completion_tokens':4}}
    return VisualRuntime(session=session)


def test_unload_wake_infer_sleep_order_and_sam_reuses_sleep(runtime):
    events=[]
    runtime.post=Mock(side_effect=lambda path,**kwargs:(events.append(path) or runtime.session.post()))
    result=runtime.analyze(b'image','image/png',dict(model=runtime.model,model_revision=runtime.revision,
        prompt='artifact',schema={'type':'object'}),unload_sam=lambda:events.append('unload-sam'))
    assert events==['unload-sam','/wake_up','/v1/chat/completions','/sleep']
    assert result['raw']=={'objects':[]}
    runtime.sam_turn()
    assert events[-1]=='/sleep' and len(events)==4


def test_unknown_phase_must_confirm_sleep_before_sam(runtime):
    runtime.sam_turn()
    assert runtime.session.post.call_args.args[0].endswith('/sleep')
    assert runtime.phase=='sam'


def test_failed_wake_cannot_admit_sam_without_sleep(runtime):
    runtime.session.post.side_effect=RuntimeError('unavailable')
    with pytest.raises(RuntimeError):runtime.analyze(b'a','image/png',dict(model=runtime.model,model_revision=runtime.revision,
        prompt='artifact',schema={}),unload_sam=lambda:None)
    assert runtime.phase=='unknown'
    with pytest.raises(RuntimeError):runtime.sam_turn()


def test_truncation_is_failure_and_still_sleeps(runtime):
    runtime.session.post.return_value.json.return_value={'choices':[{'finish_reason':'length'}]}
    with pytest.raises(ValueError):runtime.analyze(b'a','image/png',dict(model=runtime.model,model_revision=runtime.revision,
        prompt='artifact',schema={}),unload_sam=lambda:None)
    assert runtime.phase=='sam'


def test_gate_and_local_companion_required(monkeypatch):
    monkeypatch.setenv('VISUAL_SHARED_ENABLED','true')
    with pytest.raises(ValueError):VisualRuntime()
    monkeypatch.setenv('VISUAL_SHARED_VALIDATED','true');monkeypatch.setenv('VISUAL_MODEL_REVISION','pin')
    monkeypatch.setenv('VISUAL_VLLM_URL','https://other-host.example')
    with pytest.raises(ValueError):VisualRuntime()


def test_inference_waits_for_supervised_engine_without_sending_early_control(runtime, monkeypatch, tmp_path):
    marker = tmp_path / 'ready'
    monkeypatch.setenv('VISUAL_ENGINE_READY_FILE', str(marker))
    def startup_tick(_):
        runtime.session.post.assert_not_called()
        marker.touch()
    monkeypatch.setattr('visual_runtime.time.sleep', startup_tick)
    runtime.sam_turn()
    assert runtime.phase == 'sam'
    assert runtime.session.post.call_count == 1


def test_bounded_turn_runs_native_requests_concurrently_and_drains_before_sleep(runtime):
    import threading
    barrier=threading.Barrier(3); events=[]; lock=threading.Lock()
    payload=dict(model=runtime.model,model_revision=runtime.revision,prompt='image',schema={},max_tokens=2048,
                 prompt_version='auto-visual-v3')
    def post(path,**kwargs):
        if path=='/v1/chat/completions':
            assert kwargs['json']['messages'][0]['role']=='system'
            barrier.wait(timeout=3)
            with lock:events.append('inferred')
            return runtime.session.post()
        if path=='/sleep':assert events.count('inferred')==3
        events.append(path);return runtime.session.post()
    runtime.post=post
    out=runtime.analyze_batch([(b'image','image/png',payload)]*3,unload_sam=lambda:events.append('park'))
    assert all(row['ok'] for row in out['results'])
    assert events==['park','/wake_up','inferred','inferred','inferred','/sleep']
    assert runtime.phase=='sam'
    assert set(out['phase_timings'])=={'park_sam_seconds','wake_seconds','sleep_seconds'}


def test_partial_batch_failure_retains_usage_and_successful_siblings(runtime):
    from visual_runtime import VisualOutputError
    calls=[]
    def infer(item):
        calls.append(item[0])
        if item[0]==b'bad':raise VisualOutputError('incomplete_output',usage={'completion_tokens':2048,'private':'hidden'},finish_reason='length')
        return {'raw':{'objects':[]}}
    runtime.infer=infer
    payload=dict(model=runtime.model,model_revision=runtime.revision,prompt='image',schema={})
    result=runtime.analyze_batch([(b'good','image/png',payload),(b'bad','image/png',payload)],unload_sam=lambda:None)
    assert result['results'][0]['ok']
    assert result['results'][1]==dict(ok=False,code='incomplete_output',retryable=False,usage={'completion_tokens':2048},finish_reason='length')
    assert runtime.phase=='sam' and len(calls)==2


def test_invalid_batch_never_wakes_gpu(runtime):
    with pytest.raises(ValueError):runtime.analyze_batch([],unload_sam=lambda:pytest.fail('GPU touched'))
    runtime.session.post.assert_not_called()


def test_primary_item_prompt_preserves_compact_system_message_and_sampling(runtime):
    payload=dict(model=runtime.model, model_revision=runtime.revision, prompt='primary item',
        schema={'type':'object'}, max_tokens=256, prompt_version='auto-visual-v4')
    runtime.infer((b'image','image/png',payload))
    request=runtime.session.post.call_args.kwargs['json']
    assert request['messages'][0] == {'role':'system','content':'primary item'}
    assert request['max_tokens'] == 256
    assert request['chat_template_kwargs'] == {'enable_thinking':False}


def test_carrier_first_candidate_keeps_compact_template_without_changing_limits(runtime):
    payload=dict(model=runtime.model,model_revision=runtime.revision,prompt='carrier first',
        schema={'type':'object'},max_tokens=2048,prompt_version='auto-visual-v5')
    runtime.infer((b'image','image/png',payload))
    request=runtime.session.post.call_args.kwargs['json']
    assert request['messages'][0]=={'role':'system','content':'carrier first'}
    assert request['max_tokens']==2048 and request['presence_penalty']==1.5


@pytest.mark.parametrize('version', ['auto-visual-v6', 'auto-visual-v7'])
def test_simple_crop_keeps_compact_system_template_and_token_limit(runtime, version):
    payload=dict(model=runtime.model,model_revision=runtime.revision,prompt='simple crop',
        schema={'type':'object'},max_tokens=256,prompt_version=version)
    runtime.infer((b'image','image/png',payload))
    request=runtime.session.post.call_args.kwargs['json']
    assert request['messages'][0]=={'role':'system','content':'simple crop'}
    assert request['max_tokens']==256
    assert request['chat_template_kwargs']=={'enable_thinking':False}


def test_crop_user_message_keeps_task_beside_image_and_preserves_inference_profile(runtime):
    payload=dict(model=runtime.model,model_revision=runtime.revision,prompt='identify physical item',
        schema={'type':'object'},max_tokens=256,prompt_version='auto-visual-v8')
    runtime.infer((b'image','image/jpeg',payload))
    request=runtime.session.post.call_args.kwargs['json']
    assert len(request['messages'])==1 and request['messages'][0]['role']=='user'
    content=request['messages'][0]['content']
    assert content[0]=={'type':'text','text':'identify physical item'}
    assert content[1]['type']=='image_url'
    assert request['max_tokens']==256 and request['temperature']==.7
    assert request['presence_penalty']==1.5 and request['chat_template_kwargs']=={'enable_thinking':False}
    assert request['response_format']['json_schema']['schema']==payload['schema']
