"""Bounded Qwen turns inside the same exclusive physical Qwen/SAM GPU owner."""
from concurrent.futures import ThreadPoolExecutor
import base64
import gc
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit
import requests


class VisualOutputError(ValueError):
    def __init__(self, code, *, usage=None, finish_reason=None):
        super().__init__(code)
        self.code = code
        self.usage = {key: value for key, value in (usage or {}).items()
                      if key in {'prompt_tokens', 'completion_tokens', 'total_tokens'} and type(value) is int}
        self.finish_reason = finish_reason if finish_reason in {'stop', 'length', 'content_filter', 'error'} else None


class VisualRuntime:
    def __init__(self, *, session=None):
        self.session = session or requests.Session()
        self.injected_session = session is not None
        self.enabled = os.getenv('VISUAL_SHARED_ENABLED', 'false').lower() == 'true'
        self.base = os.getenv('VISUAL_VLLM_URL', 'http://127.0.0.1:8000').rstrip('/')
        self.model = os.getenv('VISUAL_MODEL_ID', 'Qwen/Qwen3.5-2B')
        self.revision = os.getenv('VISUAL_MODEL_REVISION', '')
        self.max_batch_size = int(os.getenv('VISUAL_MAX_BATCH_SIZE', '8'))
        if not 1 <= self.max_batch_size <= 32:
            raise ValueError('Invalid visual batch limit')
        self.phase = 'unknown'
        if self.enabled:
            if urlsplit(self.base).hostname not in {'127.0.0.1', 'localhost', '::1'}:
                raise ValueError('Shared visual engine must be local to the SAM instance')
            if not self.revision or os.getenv('VISUAL_SHARED_VALIDATED', 'false').lower() != 'true':
                raise ValueError('Shared visual runtime requires a pinned revision and explicit validation gate')

    def post(self, path, **kwargs):
        marker = os.getenv('VISUAL_ENGINE_READY_FILE')
        if marker:
            deadline = time.monotonic() + 600
            while not Path(marker).is_file():
                if time.monotonic() >= deadline:
                    raise TimeoutError('Visual engine startup deadline exceeded')
                time.sleep(.2)
        # Control requests use the owner's session; each concurrent inference
        # request owns its client so mutable Session state is never shared.
        sender = self.session.post if self.injected_session or path != '/v1/chat/completions' else requests.post
        response = sender(self.base + path, timeout=180, **kwargs)
        response.raise_for_status()
        return response

    def sam_turn(self):
        if self.enabled and self.phase != 'sam':
            self.post('/sleep', params={'level': 1})
            self.phase = 'sam'

    def validate(self, payload):
        if not isinstance(payload, dict):
            raise ValueError('Invalid visual payload')
        if payload.get('model') != self.model or payload.get('model_revision') != self.revision:
            raise ValueError('Pinned visual model mismatch')
        cap = payload.get('max_tokens', 4096)
        if type(cap) is not int or not 1 <= cap <= 4096:
            raise ValueError('Invalid visual output limit')
        if not isinstance(payload.get('prompt'), str) or not 1 <= len(payload['prompt']) <= 12000 or not isinstance(payload.get('schema'), dict):
            raise ValueError('Invalid visual prompt/schema')

    def infer(self, item):
        data, mime, payload = item
        prompt = payload['prompt']
        image = dict(type='image_url', image_url=dict(url='data:' + mime + ';base64,' + base64.b64encode(data).decode()))
        if payload.get('prompt_version') in {'auto-visual-v3', 'auto-visual-v4', 'auto-visual-v5', 'auto-visual-v6', 'auto-visual-v7'}:
            messages = [dict(role='system', content=prompt), dict(role='user', content=[image,
                dict(type='text', text='Analyze visible image evidence only.')])]
        else:
            # Crop-only v8 deliberately uses task text beside the image.
            # Preserve the measured system-message format of historical v3-v7.
            messages = [dict(role='user', content=[dict(type='text', text=prompt), image])]
        began = time.perf_counter()
        response = self.post('/v1/chat/completions', json=dict(model=self.model, messages=messages,
            max_tokens=payload.get('max_tokens', 4096), temperature=.7, top_p=.8, top_k=20,
            presence_penalty=1.5, repetition_penalty=1.0, min_p=0,
            chat_template_kwargs={'enable_thinking': False},
            response_format={'type': 'json_schema', 'json_schema': {'name': 'auto_visual', 'strict': True, 'schema': payload['schema']}})).json()
        choice = response['choices'][0]
        usage = response.get('usage', {})
        if choice.get('finish_reason') != 'stop':
            raise VisualOutputError('incomplete_output', usage=usage, finish_reason=choice.get('finish_reason'))
        if choice['message'].get('reasoning') or choice['message'].get('reasoning_content'):
            raise VisualOutputError('unexpected_reasoning', usage=usage)
        try:
            raw = json.loads(choice['message']['content'])
        except (TypeError, json.JSONDecodeError):
            raise VisualOutputError('invalid_json', usage=usage) from None
        return dict(raw=raw, usage=usage, model=self.model, model_revision=self.revision,
                    timings={'engine_http_seconds': time.perf_counter() - began})

    def analyze_batch(self, items, *, unload_sam):
        if not self.enabled:
            raise ValueError('Shared visual runtime is disabled')
        if not 1 <= len(items) <= self.max_batch_size:
            raise ValueError('Invalid visual batch size')
        for _, _, payload in items:
            self.validate(payload)
        phase = {}; began = time.perf_counter()
        unload_sam(); gc.collect()
        phase['park_sam_seconds'] = time.perf_counter() - began
        self.phase = 'unknown'; began = time.perf_counter()
        self.post('/wake_up')
        phase['wake_seconds'] = time.perf_counter() - began
        self.phase = 'qwen'
        def one(item):
            try:
                return {'ok': True, 'result': self.infer(item)}
            except VisualOutputError as error:
                return dict(ok=False, code=error.code, retryable=False, usage=error.usage, finish_reason=error.finish_reason)
            except Exception:
                return dict(ok=False, code='engine_request_failed', retryable=True)
        try:
            # The caller holds the one shared GPU lock for the entire bounded
            # turn. Drain all native requests before sleeping or admitting SAM.
            with ThreadPoolExecutor(max_workers=len(items)) as pool:
                results = list(pool.map(one, items))
        finally:
            self.phase = 'unknown'; began = time.perf_counter()
            self.post('/sleep', params={'level': 1})
            phase['sleep_seconds'] = time.perf_counter() - began
            self.phase = 'sam'
        return dict(results=results, phase_timings=phase, batch_size=len(items))

    def analyze(self, data, mime, payload, *, unload_sam):
        batch = self.analyze_batch([(data, mime, payload)], unload_sam=unload_sam)
        row = batch['results'][0]
        if not row['ok']:
            if not row['retryable']:
                raise VisualOutputError(row['code'], usage=row.get('usage'), finish_reason=row.get('finish_reason'))
            raise RuntimeError('Visual runtime request failed')
        return {**row['result'], 'phase_timings': batch['phase_timings']}
