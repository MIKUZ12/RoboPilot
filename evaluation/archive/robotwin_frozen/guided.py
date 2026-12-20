"""Synchronous skill handoff for the 10-epoch RoboPilot checkpoint."""
from pathlib import Path
import copy,time,json,os,hashlib
from rt37_jitter_eval import steering as st
from rt37_jitter_eval.planner import Planner,MODEL,obj,enum,schema
from rt37_jitter_eval.common import read,write,sha,W
from review import (canonical,digest,review,read_skill,rule,HOME,official,record)
NOTE="""The static native checker defines full success. Scores are 1 or 0. A previous result is from one finished execution on another scene. Treat the diagnosis and interaction advice as tentative evidence. Always follow THIS task's current instruction, visual evidence and existing EEF, carry, reference and update contracts. Check intended movement against the observed result. Do not repeat a stale path or reuse a previous layout. Never infer contact from jaw closure alone. Update or keep the guidance using the ordinary action fields. In the separate review field state apply, adapt or defer for the previous advice and give a short current cue. If no previous result exists choose initial. These audit fields cannot command the robot."""
def previous_score(card):return card['last']['score'] if card['last'] is not None else None
class Guided(Planner):
    def __init__(self,ctx,card,record_state):
        self.session=record_state
        self.card=card
        self.review=None
        self.prompt_hash=None
        super().__init__(ctx)
    def _developer_instructions(self,task,instruction,workspace,*,task_recipe=''):
        assert task==self.card['task'] and task_recipe==official(task,instruction).strip()
        prompt=super()._developer_instructions(task,instruction,workspace,task_recipe=task_recipe)
        # A free-form checklist can contain the previous scene's assignment. Leave it in the archived card only.
        past={k:v for k,v in self.card.items() if k!='checklist'}
        prompt+='\n\n'+NOTE+'\n'+st.GUIDE+'\nPAST EVIDENCE ONLY '+canonical(past)
        prompt+='\nCURRENT ASSIGNMENT. Use the checker above and the current instruction: '+instruction
        self.prompt_hash=hashlib.sha256(prompt.encode()).hexdigest()
        return prompt
    def query(self,task,instruction,i,rgb,receipt,episode=0,history=None):
        tracker=self.session
        assert (i==0)==(tracker['state']['last'] is None)
        assert (i==0)==(receipt['last_executed'] is None)
        self.active=receipt['active']
        public=dict(receipt,ledger=tracker['state'],attention=st.limits(tracker['state']))
        if tracker['rejected']:public['correct_before_execution']=tracker['rejected'][-1]
        self.feedback=st.feedback(tracker['state'],receipt['last_executed'])
        return super().query(task,instruction,i,rgb,public,episode,history)
    def decide(self,content,output_schema,history=None):
        assert self.prompt_hash and output_schema==schema
        allowed=('apply','adapt','defer') if self.card['last'] is not None else ('initial',)
        note=obj(check=st.form(self.card),use=enum(*allowed),cue=dict(type='string',minLength=1,description='One short visible cue that supports the choice.'))
        form=copy.deepcopy(output_schema)
        form['properties']=dict(review=note,**form['properties'])
        form['required']=['review']+form['required']
        ans=super().decide(content,form,history)
        msg=ans['choices'][0]['message']
        value=json.loads(msg['content'])
        self.review=value.pop('review')
        assert self.review['use'] in allowed and self.review['cue'].strip()
        reason=st.check(self.session['state'],self.review['check'])
        if not reason:reason=st.action_check(self.review['check'],value,self.active)
        if reason:
            self.session['rejected'].append(reason)
            raise ValueError(reason)
        msg['content']=canonical(value)
        return ans

from rt37_jitter_eval.common import ARMS
def validate(g):
    assert isinstance(g['subtask'],str) and len(g['targets'])<=2
    for item in g['targets']:
        x,y,X1,Y1=item['box']
        assert 0<=x<X1<=1 and 0<=y<Y1<=1
    for a in ARMS:
        u=g[a]
        assert u['update'] in ('issue','keep','idle')
        assert type(g[a+'_target'])==int
        for k in ['eef','carry']:
            v=u[k]
            if v is not None:assert 4<=len(v)<=10 and all(0<=x<=1 and 0<=y<=1 for x,y in v)
