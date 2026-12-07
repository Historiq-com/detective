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
