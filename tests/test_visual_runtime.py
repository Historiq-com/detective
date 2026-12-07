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
