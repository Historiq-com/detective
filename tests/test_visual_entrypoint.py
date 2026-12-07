"""Version-specific private companion CLI and control endpoint isolation."""
import os
import pytest
import visual_entrypoint


def test_qwen_034_cli_enables_controls_only_on_loopback_child(monkeypatch,tmp_path):
    revision='a'*40
    (tmp_path/'REVISION').write_text(revision)
    for key,value in dict(VISUAL_SHARED_ENABLED='true',VISUAL_SHARED_VALIDATED='true',
        VISUAL_MODEL_REVISION=revision,VISUAL_MODEL_PATH=str(tmp_path)).items():monkeypatch.setenv(key,value)
    monkeypatch.delenv('VLLM_SERVER_DEV_MODE',raising=False)
    observed={}
    class Captured(Exception):pass
    def launch(command,**kwargs):
        observed.update(command=command,**kwargs)
        raise Captured()
    monkeypatch.setattr(visual_entrypoint.subprocess,'Popen',launch)
    with pytest.raises(Captured):visual_entrypoint.main()
    args=observed['command']
    assert args[args.index('--host')+1]=='127.0.0.1'
    assert '--enable-sleep-mode' in args
    assert '--disable-prefix-caching' in args
    assert '--no-enable-prefix-caching' not in args
    assert observed['env']['VLLM_SERVER_DEV_MODE']=='1'
    assert 'VLLM_SERVER_DEV_MODE' not in os.environ


def test_compact_turn_profile_reuses_constrained_whitespace_and_prefix_configuration(monkeypatch,tmp_path):
    revision='b'*40;(tmp_path/'REVISION').write_text(revision)
    for key,value in dict(VISUAL_SHARED_ENABLED='true',VISUAL_SHARED_VALIDATED='true',VISUAL_MODEL_REVISION=revision,
        VISUAL_MODEL_PATH=str(tmp_path),VISUAL_PROFILE='compact-batched-v1',VISUAL_MAX_BATCH_SIZE='8').items():monkeypatch.setenv(key,value)
    observed={}
    class Captured(Exception):pass
    def launch(command,**kwargs):observed['args']=command;raise Captured()
    monkeypatch.setattr(visual_entrypoint.subprocess,'Popen',launch)
    with pytest.raises(Captured):visual_entrypoint.main()
    args=observed['args']
    assert '--enable-prefix-caching' in args
    assert args[args.index('--max-num-seqs')+1]=='8'
    assert args[args.index('--gpu-memory-utilization')+1]=='0.65'
    import json
    assert json.loads(args[args.index('--structured-outputs-config')+1])=={'backend':'xgrammar','disable_any_whitespace':True}


def test_public_liveness_starts_before_engine_readiness_and_marker_follows_sleep(monkeypatch, tmp_path):
    revision = 'c' * 40
    (tmp_path / 'REVISION').write_text(revision)
    marker = tmp_path / 'ready'
    marker.touch()  # A prior process's marker must not admit new requests.
    for key, value in dict(VISUAL_SHARED_ENABLED='true', VISUAL_SHARED_VALIDATED='true',
        VISUAL_MODEL_REVISION=revision, VISUAL_MODEL_PATH=str(tmp_path),
        VISUAL_ENGINE_READY_FILE=str(marker)).items():
        monkeypatch.setenv(key, value)
    events = []
    class Child:
        returncode = 0
        def poll(self): return None
        def terminate(self): events.append('terminate')
        def wait(self, **kwargs): pass
    def launch(command, **kwargs):
        assert not marker.exists()
        events.append('engine' if '--model' in command else 'service')
        if events[-1] == 'service':
            assert kwargs['env']['VISUAL_ENGINE_READY_FILE'] == str(marker)
            assert 'VLLM_SERVER_DEV_MODE' not in kwargs['env']
        return Child()
    class Response:
        def __enter__(self): return self
        def __exit__(self, *_): pass
    def urlopen(request, **kwargs):
        assert events[:2] == ['engine', 'service']
        assert not marker.exists()
        events.append('sleep' if not isinstance(request, str) else 'health')
        return Response()
    class Finished(Exception): pass
    def sleep(_):
        assert marker.exists()
        assert events[:4] == ['engine', 'service', 'health', 'sleep']
        raise Finished()
    monkeypatch.delenv('VLLM_SERVER_DEV_MODE', raising=False)
    monkeypatch.setattr(visual_entrypoint.subprocess, 'Popen', launch)
    monkeypatch.setattr(visual_entrypoint.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(visual_entrypoint.signal, 'signal', lambda *_: None)
    monkeypatch.setattr(visual_entrypoint.time, 'sleep', sleep)
    with pytest.raises(Finished): visual_entrypoint.main()
    assert not marker.exists()
    assert events[-2:] == ['terminate', 'terminate']
