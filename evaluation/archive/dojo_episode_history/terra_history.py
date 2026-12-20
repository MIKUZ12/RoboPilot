"""Live Steer-S1 RoboDojo visual planner and execution receipts for RoboPilot V3.7."""
import json,os,copy,cv2
import base64,time,hashlib
import keypose37 as kp
from episode_history import ExecutionHistory
from benchmarks.robodojo.gpt.visual_wam.online import _GIVE_UP_REPROMPT, robodojo_link6_to_eef20d
from memory37 import append_memory,read,write,sha,digest
from rules37 import fields,enum,canonical,sentence,check_form
from pathlib import Path
import numpy as np
import torch
from benchmarks.robodojo.gpt.visual import create_robodojo_visual_controller
from benchmarks.robodojo.gpt.visual.controller import build_robodojo_planner_prompt
from benchmarks.robodojo.gpt.visual.guidance import validate_robodojo_guidance, GuidanceValidationError
from benchmarks.robodojo.gpt.visual_wam.online import RoboDojoGPTVisualWAMPolicy

from entities import Sequence,arms
from tracking import Segmenter
from robopilot.spatial import STATIC

class LivePlans(Sequence):
    def __init__(self):
        self.static,self.schedule,self.labels,self.refs,self.masks={},{},{},{},{}
        self.active={arm:None for arm in arms}
        self.tcp_static={}
        self.fallbacks={}

    def mask(self,ef,t):
        return self.masks[ef]

    def publish(self,g,rgb,idx,sam):
        jobs={}
        self.fallbacks={}
        for arm in arms:
            pts=g['coarse_trajectories'][arm]
            if pts is None or all(pt==pts[0] for pt in pts):
                self.active[arm]=None
                continue
            if g[arm+'_update']=='keep' and self.active[arm]:
                continue
            box_idx=g[arm+'_object']
            box=g['target_bboxes'][box_idx] if box_idx>=0 else None
            if box is not None and box_idx not in jobs:
                h,w=rgb.shape[:2]
                b=np.array(box)*[w,1.5*h,w,1.5*h]
                if min(b[2:]-b[:2])>=2:
                    jobs[box_idx]=dict(l=0,r=0,ok=[True],box=[b])
            path=np.asarray(pts)*[320,384]-.5
            jobs[arm]=(path.tolist(),box_idx)
        cs=[v for k,v in jobs.items() if isinstance(k,int)]
        if cs:sam.run([rgb],cs)
        for arm in arms:
            if arm not in jobs:continue
            path,bi=jobs[arm]
            mask=jobs.get(bi,{}).get('key',{}).get(0)
            ref=None
            if mask is not None and mask[0].any():
                ref=f'{idx}_{bi}'
                self.masks[ref]=mask[0]*255
                self.labels[ref]=2*idx+bi+1
                self.refs[ref]={'reference_frame':idx}
            pid=f'{arm}_{idx}'
            self.tcp_static[pid]=dict(arm=arm,segments=[dict(entity='EEF',path=path,reference=ref)])
            self.static[pid]=self.tcp_static[pid]
            continuation=g.get(arm+'_next_eef')
            if continuation:
                self.static[pid]=dict(arm=arm,segments=[
                    dict(entity='EEF',path=path,reference=ref),
                    dict(entity='EEF',path=(np.asarray(continuation)*[320,384]-.5).tolist(),reference=ref)])
            motion=g.get(arm+'_object_path')
            if motion:
                obj_start=np.array(motion[0])*[rgb.shape[1],rgb.shape[0]*1.5]
                if ref is None:
                    self.fallbacks[arm]='missing_reference'
                elif not np.all((b0:=jobs[bi]['box'][0])[:2]<=obj_start) or not np.all(obj_start<=b0[2:]):
                    self.fallbacks[arm]='start_outside_box'
                else:
                    parts=[]
                    for key,entity in [('approach','EEF'),('object_path','OBJECT'),('withdraw','EEF')]:
                        points=g[arm+'_'+key]
                        if points:
                            parts.append(dict(entity=entity,path=(np.asarray(points)*[320,384]-.5).tolist(),
                                              reference=ref if entity=='OBJECT' else None))
                    self.static[pid]=dict(arm=arm,segments=parts)
            self.schedule[pid]={'issue':idx}
            self.active[arm]=pid
        return self.condition()

    def condition(self):
        return {k:torch.from_numpy(v) for k,v in self.inputs([self.active[a] for a in arms]).items() if k in STATIC}

def build_task_recipe(instructions,task):
    # Only the evaluator's own Detail Description. No Steer-S1 TASK_NOTES or prior experiment cards.
    assert '## Scoring' in instructions and '# Task notes' not in instructions
    return instructions.strip()
PROGRAM="""A handoff is available after WAM has acted. You are also the Cartesian program author.
Choose WAM when steering can plausibly finish or recover. Choose KEYPOSE for an observed persistent missed grasp, repeated misalignment, wrong object, collateral motion or ineffective recovery when changed guidance is exhausted or unsafe. A comparable failed practice attempt can inform this. State the visible evidence and why steering is insufficient in route_reason. You may continue a direct repair and return to WAM as soon as the recovered state supports it. Choose again every 32 ticks. Use no external tools.
For KEYPOSE return mode guide, ordinary standby guidance, and program of 1..4 ordered steps. Each step has ticks and left,right. null holds the preceding pose and jaw. Each participating arm outputs grasp centre xyz, pry_deg and open.
- frame head_z uses [x,y,Z] in normalized head-on-T and absolute height Z in metres. The controller intersects the viewing ray with your estimated height. The table is Z=.765. An error in Z changes inferred depth. Ground from the LIVE image and current fingertips.
- world_m is absolute [X,Y,Z] in metres. +X right, +Y away across the table, +Z up. delta_mm is a relative change [dx,dy,dz] in millimetres from the preceding keypose. The grasp point is the middle of the finger contact faces.
- pry_deg null keeps orientation. Otherwise give absolute [pitch,roll,yaw] in degrees relative to top-down [0,0,0]. open null keeps jaw, 0 closes, 1 opens. Preserve an existing grip if appropriate. Avoid collisions and crossing arms.
- Each step interpolates for at least ticks ticks and respects limits .012m, 5 degrees, .10 opening per tick. Only first 32 ticks run. Shorter programs hold the end. Check observed state before continuing. No hidden contact, collision or grasp oracle. Return to WAM with issue after any direct control.
"""
class Terra(RoboDojoGPTVisualWAMPolicy):
    def __init__(self,task,folder,sam):
        self.past=ExecutionHistory()
        self.folder=Path(folder);self.sam=sam;self.live=LivePlans()
        self.mem=read(self.folder.parent/'read.json')
        self.card,=self.mem['bank']
        assert self.mem['column']=='solo' and self.mem['hybrid']
        assert self.mem['attempt'] in (1,2,3) and self.mem['version']==self.mem['attempt']-1 and self.mem['eligible']
        self.lookup=False
        self.hybrid=self.mem['hybrid']
        self.prev=None;self.issued=0;self.selected=1 if self.lookup else 0;self.sources=None
        self.rejections=0;self.direct=None
        p=create_robodojo_visual_controller(task_name=task,model='gpt-6.1-terra',base_url=None,
            reasoning_effort='medium',codex_bin=os.environ['CODEX_BIN'],gpt_backend='codex',
            live_image_window=16,max_llm_calls=90,log_dir=self.folder,timeout_s=300,
            max_retries=4,retry_delays_s=(10,20,30,60))
        schema=p.guidance_schema
        path_rule=schema['properties']['coarse_trajectories']['properties']['left']
        controls=dict(check=check_form(self.card),route=enum('WAM'),
                      route_reason=sentence(145),program=kp.form(),review_use=enum('use','revise','defer'),
                      review_cue=sentence(110),next_demo=dict(type='integer',minimum=0,maximum=0))
        for arm in arms:
            controls[arm+'_update']=enum('issue','keep')
            controls[arm+'_object']=dict(type='integer',enum=[-1,0,1])
            for suffix in ('approach','object_path','withdraw'):
                controls[arm+'_'+suffix]=copy.deepcopy(path_rule)
        schema['properties']=dict(**controls,**schema['properties'])
        schema['required']=list(schema['properties'])
        p.guidance_validator=self.validate
        p.planner_prompt_builder=self.prompt
        def system(task,instruction,workspace,*,task_recipe=''):
            return (Path(os.environ['ROBODOJO_SKILL_ROOT'])/'SKILL.md').read_text()+'\nLIVE TASK '+task+'\n'+instruction+'\n'+task_recipe
        p.client._developer_instructions=system
        self.decide_base=p.client.decide
        p.client.decide=self.decide
        super().__init__(p,None,default_task=task)
        p.reset();self._ready=True

    def update_obs_batch(self,obs_list):
        super().update_obs_batch(obs_list)
        data=self._batch[self._order[0]]
        self.past.observe(data['state'],data['images'])

    def decide(self,content,output_schema,history=None):
        if self.past.records:
            content=self.past.attach(content,self.planner.decision)
            metadata,_,_=self.past.evidence()
            write(self.folder/f'history_{self.planner.decision:04d}.json',metadata)
        assert self.selected==0 and not self.lookup
        event=dict(decision=self.planner.decision,index=0,uid=None,when=time.time())
        with (self.folder.parent/'access.jsonl').open('a') as f:f.write(canonical(event)+'\n')
        return self.decide_base(content,output_schema,history=history)
    def prompt(self,state,camera_name,chunk_index):
        state=dict(state,execution_mode='router' if self.enabled else 'wam')
        text=canonical(state)+'\nExecute the next physical step. Keep the request_id. LIVE public measured grasp centres and jaw openings '+canonical(kp.describe(self.state))
        text+='\nCurrent WAM plans '+canonical(self.live.active)+'\nLAST movement '+canonical(self.measured)+'\nPrevious turn '+canonical(self.prev)
        text+='\n'+(PROGRAM if self.enabled else 'This block only allows WAM. Set program to [].')
        text+='\n'+('Set next_demo 1..3 to read that training example next decision, or 0 for none. Use only live data for coordinates.' if self.lookup else 'No training demonstration is provided. Use next_demo 0.')
        return append_memory(self.folder,self._task_name,text,self.planner.decision)
    def validate(self,payload,**kw):
        from benchmarks.robodojo.gpt.visual.guidance import _trajectory
        g=validate_robodojo_guidance(payload,**kw)
        for key in ('check','review_use','review_cue','route','route_reason','program','next_demo'):
            g[key]=payload[key]
        for a in arms:
            for field in ('update','object'):
                k=a+'_'+field;g[k]=payload[k]
            if not -1<=g[a+'_object']<g['bbox_count']:
                raise GuidanceValidationError('Use -1 for no object, otherwise an index into target_bboxes')
            for field in ('approach','object_path','withdraw'):
                k=a+'_'+field
                path=_trajectory(payload[k],k)
                if path and any(not(0<=x<=1 and 0<=y<=2/3) for x,y in path):
                    raise GuidanceValidationError('All EEF and object points must lie within the head panel')
                g[k]=path if path and any(pt!=path[0] for pt in path) else None
        if g['route']=='KEYPOSE':
            if not self.enabled or g['mode']!='guide':
                raise GuidanceValidationError('Direct control only in enabled guide mode after trying WAM')
            try:self.compiled=kp.compile_program(self.state,g['program'])
            except (ValueError,ArithmeticError) as e:raise GuidanceValidationError(str(e))
        elif g['program']:
            raise GuidanceValidationError('WAM uses an empty program')
        return g


    def plan(self):
        p=self.planner
        encoded=self._batch[self._order[0]]
        self.state=kp.snapshot(self.rawstate)
        self.direct=None
        self.enabled=bool(self.hybrid and self.issued>0)
        p.guidance_schema['properties']['route']=enum('WAM','KEYPOSE') if self.enabled else enum('WAM')
        p.set_episode_context(task=self._task_name,instruction=encoded['instruction'],task_recipe=build_task_recipe(encoded['detailed_instruction'],self._task_name))
        receipt=self._finish_execution()
        self.past.finish()
        for rep in range(self.max_give_ups):
            self.chunk=self._new_chunk()
            g=p.predict(self._planner_observation(encoded),encoded['instruction'],chunk_index=p.decision,
                frame_index=self.past.tick, camera_name='cam_head',
                auxiliary_camera_names=('cam_left_wrist','cam_right_wrist'),
                previous_execution=receipt, reconsider=_GIVE_UP_REPROMPT if rep else None)
            if g['mode']!='give_up':break
            self.chunk.update(feedback=_GIVE_UP_REPROMPT,give_up_reprompt=True,planner_rejected=True)
            self.episode_summary['give_up_reprompts']=self.episode_summary.get('give_up_reprompts',0)+1
            if rep+1 < self.max_give_ups:
                # Record rejection without advancing the environment.
                p.record_wam_chunk(chunk=self.chunk)
                continue
            # Exactly one native hold from the CURRENT measured pose. No WAM inference.
            d=self.chunk['decision']
            self.chunk['controller']='HOLD'
            self.direct=self._hold_chunk(encoded)
            self.guidance=dict(g,route='HOLD')
            self.live=LivePlans()
            self.applied=dict(route='HOLD',requested_route=g['route'],requested_mode=g['mode'],
                public_feedback=self.measured,observed=kp.describe(self.state),
                previous=(self.prev or {}).get('route'),permission=self.enabled,reason='native_hold_on_repeated_give_up')
            self.prev=dict(route='HOLD',intent='One measured-pose hold after repeated abstention',
                           expect='Reobserve and plan after one tick',protect='No contact outcome inferred')
            write(self.folder/f'input_{d:04d}.json',dict(frame=d,route='HOLD',mode='give_up',
                requested_ticks=1,fallbacks={},object_enabled=False,alternative_tcp=[None,None],
                plans={arm:None for arm in arms},masks=[],segments=[None,None]))
            return None
        d=self.chunk['decision'];self.guidance=g
        self.applied=dict(check=g['check'],public_feedback=self.measured,route=g['route'],reason=g['route_reason'],
            program=g['program'],next_demo=g['next_demo'],demo=self.selected,permission=self.enabled,
            observed=kp.describe(self.state),previous=(self.prev or {}).get('route'))
        self.selected=g['next_demo'] if self.lookup else 0
        if self.lookup and (p.decision%16==0) and not self.selected:self.selected=1
        self.prev=dict(route=g['route'],intent=g['subtask'],expect=g['check']['expect'],protect=g['check']['condition'])
        self.chunk['controller']=g['route']
        if g['route']=='KEYPOSE':
            self.live=LivePlans()
            self.direct,schedule,segments=self.compiled
            self.applied['schedule']=schedule;self.prev['command']=schedule
            log=dict(frame=d,route=g['route'],fallbacks={},object_enabled=False,alternative_tcp=[None,None],
                plans={a:(a+'_'+str(d) if segments[i] else None) for i,a in enumerate(arms)},
                mode='guide',masks=[],segments=segments)
            static=None
        else:
            if g['mode']=='guide':self.issued+=1
            static=self.live.publish(g,encoded['images']['head_camera'],d,self.sam)
            for ref,mask in self.live.masks.items():
                if ref.startswith(f'{d}_'):
                    if not cv2.imwrite(str(self.folder/f'ref_{ref}.png'),mask):raise IOError('mask write')
            log=dict(frame=d,route='WAM',fallbacks=self.live.fallbacks,object_enabled=True,
                alternative_tcp=[self.live.tcp_static.get(pid) for pid in self.live.active.values()],plans=self.live.active,
                mode=g['mode'],masks=static['reference_present'].tolist(),
                segments=[self.live.static.get(pid) for pid in self.live.active.values()])
        write(self.folder/f'input_{d:04d}.json',log)
        print('Terra',d,g['route'],g['mode'],g['subtask'],flush=True)
        return static
    def returned(self,cmd):
        i=self._order[0]
        out=self._return_chunk(i,self._batch[i],self.chunk,self.guidance,cmd)
        route=self.chunk['controller']
        intent=self.prev['intent'] if route=='HOLD' else self.guidance['subtask']
        commands=np.stack([robodojo_link6_to_eef20d(z['left_ee_pose'],z['right_ee_pose'],
            z['left_ee_joint_state'],z['right_ee_joint_state']) for z in out])
        self.past.sent(self.chunk['decision'],route,intent,commands)
        return out
    def close(self):
        try:
            self._finish_execution()
            self.past.finish(terminal=True)
            self.planner.finish_episode(status='client_closed')
        finally:self.planner.client.close()
