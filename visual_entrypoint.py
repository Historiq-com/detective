"""Run the isolated vLLM companion and pinned SAM interpreter in one L4 service."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request


def main():
    if os.getenv('VISUAL_SHARED_ENABLED')!='true' or os.getenv('VISUAL_SHARED_VALIDATED')!='true':
        raise SystemExit('Shared visual profile requires explicit release gates')
    revision=os.environ['VISUAL_MODEL_REVISION']
    if len(revision)!=40 or any(c not in '0123456789abcdef' for c in revision):
        raise SystemExit('Pin an immutable visual model revision')
    model_path=Path(os.getenv('VISUAL_MODEL_PATH','/opt/models/qwen'))
    if (model_path/'REVISION').read_text().strip()!=revision:
        raise SystemExit('Baked visual weights do not match requested revision')
    ready_file = Path(os.getenv('VISUAL_ENGINE_READY_FILE', '/tmp/visual-engine-ready'))
    ready_file.unlink(missing_ok=True)
    compact = os.getenv('VISUAL_PROFILE', 'legacy-v1') == 'compact-batched-v1'
    sequence_count = int(os.getenv('VISUAL_MAX_BATCH_SIZE', '8'))
    if not 1 <= sequence_count <= 32: raise ValueError('Invalid visual batch limit')
    engine=subprocess.Popen([sys.executable,'-m','vllm.entrypoints.openai.api_server',
        '--host','127.0.0.1','--port','8000','--model',os.getenv('VISUAL_MODEL_PATH','/opt/models/qwen'),
        '--served-model-name',os.getenv('VISUAL_MODEL_ID','Qwen/Qwen3.5-2B'),
        '--dtype','bfloat16','--max-model-len','8192','--max-num-seqs',str(sequence_count),
        '--max-num-batched-tokens','8192','--gpu-memory-utilization','0.65',
        '--enable-sleep-mode', '--enable-prefix-caching' if compact else '--disable-prefix-caching',
        *(['--structured-outputs-config','{"backend":"xgrammar","disable_any_whitespace":true}'] if compact else []),
        '--mm-processor-cache-gb','0',
        '--limit-mm-per-prompt','{"image":1,"video":0}',
        '--mm-processor-kwargs','{"max_pixels":1048576}',
        '--disable-log-requests'],env={**os.environ,'VLLM_SERVER_DEV_MODE':'1'})
    children=[engine]
    def stop(*_):
        for child in children:
            if child.poll() is None:child.terminate()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        # Bind the public port while the private engine compiles. Cloud Run's
        # startup probe cannot wait for the measured five-minute cold start.
        # Inference waits for the marker below; liveness never wakes a model.
        service=subprocess.Popen(['/opt/sam/bin/python','-m','uvicorn','app:app','--host','0.0.0.0',
                                  '--port',os.getenv('PORT','8080'),'--workers','1'],
            env={**os.environ, 'VISUAL_ENGINE_READY_FILE': str(ready_file)})
        children.append(service)
        deadline=time.monotonic()+600
        while time.monotonic()<deadline:
            if any(child.poll() is not None for child in children):
                raise RuntimeError('Visual child exited during startup')
            try:
                with urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=2):break
            except OSError:time.sleep(.5)
        else:raise RuntimeError('Visual engine startup deadline exceeded')
        request=urllib.request.Request('http://127.0.0.1:8000/sleep?level=1',method='POST')
        with urllib.request.urlopen(request,timeout=180):pass
        ready_file.touch()
        while all(child.poll() is None for child in children):time.sleep(.5)
        return next((child.returncode for child in children if child.returncode),0)
    finally:
        ready_file.unlink(missing_ok=True)
        stop()
        for child in children:
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:child.kill();child.wait()


if __name__=='__main__':sys.exit(main())
