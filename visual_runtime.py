"""Opt-in Qwen/SAM phase switching behind the service's single GPU lock.

The local vLLM companion must expose sleep/wake and start asleep. No unvalidated
coexistence: unload SAM before waking Qwen, sleep Qwen before loading SAM. Keep
this disabled until exact-container L4 memory, semantic and throughput gates pass.
"""
import base64
import gc
import json
import os
from urllib.parse import urlsplit
import requests


class VisualRuntime:
    def __init__(self,*,session=None):
        self.session=session or requests.Session()
        self.enabled=os.getenv('VISUAL_SHARED_ENABLED','false').lower()=='true'
        self.base=os.getenv('VISUAL_VLLM_URL','http://127.0.0.1:8000').rstrip('/')
        self.model=os.getenv('VISUAL_MODEL_ID','Qwen/Qwen3.5-2B')
        self.revision=os.getenv('VISUAL_MODEL_REVISION','')
        self.phase='unknown'
        if self.enabled:
            if urlsplit(self.base).hostname not in {'127.0.0.1','localhost','::1'}:
                raise ValueError('Shared visual engine must be local to the SAM instance')
            if not self.revision or os.getenv('VISUAL_SHARED_VALIDATED','false').lower()!='true':
                raise ValueError('Shared visual runtime requires a pinned revision and explicit validation gate')

    def post(self,path,**kwargs):
        response=self.session.post(self.base+path,timeout=180,**kwargs)
        response.raise_for_status()
        return response

    def sam_turn(self):
        if not self.enabled:return
        if self.phase!='sam':
            # Repeat sleep after an ambiguous failure; never assume free memory.
            self.post('/sleep',params={'level':1})
            self.phase='sam'

    def analyze(self,data,mime,payload,*,unload_sam):
        if not self.enabled:raise ValueError('Shared visual runtime is disabled')
        if payload.get('model')!=self.model or payload.get('model_revision')!=self.revision:
            raise ValueError('Pinned visual model mismatch')
        cap=payload.get('max_tokens',4096)
        if type(cap) is not int or not 1<=cap<=4096:raise ValueError('Invalid visual output limit')
        prompt=payload.get('prompt');schema=payload.get('schema')
        if not isinstance(prompt,str) or not 1<=len(prompt)<=12000 or not isinstance(schema,dict):
            raise ValueError('Invalid visual prompt/schema')
        unload_sam()
        gc.collect()
        self.phase='unknown'
        self.post('/wake_up')
        self.phase='qwen'
        try:
            response=self.post('/v1/chat/completions',json=dict(model=self.model,
                messages=[dict(role='user',content=[dict(type='text',text=prompt),
                    dict(type='image_url',image_url=dict(url='data:'+mime+';base64,'+base64.b64encode(data).decode()))])],
                max_tokens=cap,temperature=.7,top_p=.8,top_k=20,presence_penalty=1.5,repetition_penalty=1.0,min_p=0,
                chat_template_kwargs={'enable_thinking':False},
                response_format={'type':'json_schema','json_schema':{'name':'auto_visual','strict':True,'schema':schema}})).json()
            choice=response['choices'][0]
            if choice.get('finish_reason')!='stop':raise ValueError('Visual output was incomplete')
            return dict(raw=json.loads(choice['message']['content']),usage=response.get('usage',{}),
                        model=self.model,model_revision=self.revision)
        finally:
            # Failure to sleep propagates; no SAM call may assume the GPU is free.
            self.phase='unknown'
            self.post('/sleep',params={'level':1})
            self.phase='sam'
