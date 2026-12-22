"""Single-attempt completion binding for the existing B2/review request bodies.

Construction is lazy from approved deployment configuration. No response cache,
format repair, fallback model or automatic SDK retry is used. Soft USD accounting
reuses the maintained SpendingGuard and stops if reported cost is unavailable.
"""
from copy import deepcopy
from hashlib import sha256
import json
import os
from urllib.parse import urlsplit

from module_a import analyzer as a


class CompletionClient:
    def __init__(self, model, api_base_url, api_key_env, soft_budget_usd, max_requests, *, client_factory=None):
        from error_classification.evidence_staged_method.api.spending import SpendingGuard
        url=urlsplit(api_base_url)
        a.require(url.scheme in {'http','https'} and bool(url.hostname) and not url.username and not url.password
                  and not url.query and not url.fragment,'invalid_api_base_url')
        a.require(type(max_requests) is int and max_requests>0,'invalid_request_budget')
        a.require(isinstance(model,str) and model and model!='UNSELECTED','model_not_selected')
        self.guard=SpendingGuard(soft_budget_usd)
        key=os.environ.get(api_key_env)
        a.require(bool(key),'credential_unavailable')
        if client_factory is None:
            from openai import OpenAI
            client_factory=OpenAI
        self.client=client_factory(api_key=key,base_url=api_base_url,max_retries=0,timeout=120)
        self.model,self.max_requests,self.calls=model,max_requests,0
        self.records=[]

    def __call__(self, stage, raw):
        a.require(stage in {'dynamic_question_generation','dynamic_candidate_review','dynamic_observation_review'},'unapproved_completion_stage')
        request=json.loads(raw)
        allowed={'model','temperature','seed','max_output_tokens','messages','response_schema'}
        a.require(set(request)<=allowed and request['model']==self.model,'completion_configuration_mismatch')
        a.require([m['role'] for m in request['messages']]==['system','user'],'invalid_completion_messages')
        a.require(type(request['max_output_tokens']) is int and 0<request['max_output_tokens']<=4000,'invalid_completion_output_limit')
        a.require(len(raw)<=262144 and self.calls<self.max_requests,'completion_request_limit')
        self.guard.before_request()
        arguments=dict(model=self.model,messages=deepcopy(request['messages']),temperature=request['temperature'],
            max_completion_tokens=request['max_output_tokens'],response_format={'type':'json_schema','json_schema':{
                'name':stage,'schema':request['response_schema']}})
        if request.get('seed') is not None: arguments['seed']=request['seed']
        self.calls+=1
        record=dict(stage=stage,request_sha256=sha256(raw).hexdigest(),status='dispatched')
        self.records.append(record)
        try:
            response=self.client.chat.completions.create(**arguments)
            usage=response.usage.model_dump() if hasattr(response.usage,'model_dump') else {}
            self.guard.observe(getattr(response,'id',None),usage)
            record.update(status='returned',usage={k:v for k,v in usage.items() if k in
                {'prompt_tokens','completion_tokens','total_tokens','cost'} and isinstance(v,(int,float))},
                served_model=getattr(response,'model',None))
            choice=response.choices[0]
            a.require(choice.finish_reason=='stop' and isinstance(choice.message.content,str) and
                      bool(choice.message.content.strip()) and not getattr(choice.message,'tool_calls',None) and
                      not getattr(choice.message,'function_call',None),'incomplete_completion')
            return choice.message.content.encode()
        except Exception as error:
            if record['status']=='dispatched':
                self.guard.unknown_cost_responses+=1
            record.update(status='failed',error_type=type(error).__name__)
            raise RuntimeError('Approved dynamic completion failed; no retry or repair dispatched') from None

    def close(self):
        self.client.close()
