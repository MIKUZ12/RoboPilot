"""Live Steer-S1 RoboDojo visual planner and execution receipts for RoboPilot V3.5."""
import json,os,copy,cv2
from pathlib import Path
import numpy as np
import torch
from benchmarks.robodojo.gpt.visual import create_robodojo_visual_controller
from benchmarks.robodojo.gpt.visual.controller import build_robodojo_planner_prompt
from benchmarks.robodojo.gpt.visual.guidance import validate_robodojo_guidance, GuidanceValidationError
from benchmarks.robodojo.gpt.visual_wam.online import RoboDojoGPTVisualWAMPolicy
from benchmarks.robodojo.gpt.task_recipe import build_task_recipe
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
            if mask is not None:
                ref=f'{idx}_{bi}'
                self.masks[ref]=mask[0]*255
                self.labels[ref]=2*idx+bi+1
                self.refs[ref]={'reference_frame':idx}
            pid=f'{arm}_{idx}'
            self.tcp_static[pid]=dict(arm=arm,segments=[dict(entity='EEF',path=path,reference=ref)])
            self.static[pid]=self.tcp_static[pid]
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

    def condition(self,variant='original'):
        source=self
        if variant=='tcp':
            source=copy.copy(self)
            source.static=self.tcp_static
        elif variant in ('minus','plus'):
            source=copy.copy(self)
            source.static=copy.deepcopy(self.static)
            for pid in self.active.values():
                if not pid: continue
                for seg in source.static[pid]['segments']:
                    if seg['entity']!='OBJECT':continue
                    # Diagnostic only. Same origin and references; perturb the horizontal goal.
                    xy=np.array(seg['path'])
                    xy[:,0]=np.clip(xy[:,0]+np.linspace(0,16 if variant=='plus' else -16,len(xy)),0,319)
                    seg['path']=xy.tolist()
        return {k:torch.from_numpy(v) for k,v in source.inputs([self.active[a] for a in arms]).items() if k in STATIC}

class Terra(RoboDojoGPTVisualWAMPolicy):
    def __init__(self,task,folder,sam):
        self.folder=Path(folder)
        self.sam=sam
        self.live=LivePlans()
        p=create_robodojo_visual_controller(task_name=task,model='gpt-6.1-terra',base_url=None,
                reasoning_effort='medium',codex_bin=os.environ['CODEX_BIN'],gpt_backend='codex',
                live_image_window=16,max_llm_calls=80,log_dir=self.folder,timeout_s=300,
                retry_delays_s=(10,30))
        for arm in arms:
            for key,rule in [('update',dict(type='string',enum=['issue','keep'])),
                             ('object',dict(type='integer',enum=[-1,0,1]))]:
                field=arm+'_'+key
                p.guidance_schema['properties'][field]=rule
                p.guidance_schema['required'].append(field)
        self.use_object=os.environ.get('RP_OBJECT')=='1'
        if self.use_object:
            path_rule=p.guidance_schema['properties']['coarse_trajectories']['properties']['left']
            for arm in arms:
                for suffix in ('approach','object_path','withdraw'):
                    field=arm+'_'+suffix
                    p.guidance_schema['properties'][field]=copy.deepcopy(path_rule)
                    p.guidance_schema['required'].append(field)
        p.guidance_validator=self.validate
        p.planner_prompt_builder=self.prompt
        super().__init__(p,None,default_task=task)
        p.reset()
        self._ready=True

    def prompt(self,*args,**kwargs):
        text=build_robodojo_planner_prompt(*args,**kwargs)+"""
RoboPilot uses static full TCP paths with optional object masks, separate from RGB.
For each arm choose update=issue for a new physical interaction or a needed correction after visible failure.
Use update=keep during the same ongoing interaction, including approach, grasp, transport and release.
Still provide the current TCP path for visual review. A keep retains the originally issued path and mask.
A null or stationary path clears that arm's motion condition. Stationary arms still use native policy actions.
Set left_object and right_object to the zero-based index of the manipulated object in target_bboxes, or -1 when absent, waiting or uncertain. Never reference the destination. Shared objects use the same index.
Use issue for arms without a live plan. No file or shell tools are needed. Live plan IDs: """+json.dumps(self.live.active)

        if self.use_object:
            text+="""
For this pilot ALSO propose ordered EEF -> OBJECT -> EEF plans. All coordinates
are normalized over the whole T-shape as above. For a new cup manipulation, box
the MANIPULATED CUP, set the object index, and plan the ENTIRE interaction now.
Keep coarse_trajectories as the full TCP-only alternative, starting at the current
gripper. Supply these separate paths for that arm (4-10 ordered points each):
_approach: TCP to cup grasp (null if already grasped).
_object_path: DESIRED trajectory of the visible center of the cup, from INSIDE its
current box via a lift, horizontal transfer, then lowering to the intended place.
Plan the cup's center above the block at the correct height, not the gripper
and not the block itself. This is a desired motion, not a measured track.
_withdraw: TCP after release to a safe clearance (null if not applicable).
For a waiting arm, keep, or free-space reach set all three extras null. Keep
the published sequence throughout that cup interaction. Issue a new sequence
when changing cups, or to correct an observed failure. If no reliable cup
path is possible, set extras null and use the TCP-only fallback.
"""
        return text

    def validate(self,payload,**kw):
        g=validate_robodojo_guidance(payload,**kw)
        for arm in arms:
            bi=payload[arm+'_object']
            if not -1<=bi<g['bbox_count']:raise GuidanceValidationError('Object index must refer to a current bbox or -1')
            g[arm+'_object']=bi
            g[arm+'_update']=payload[arm+'_update']
            pts=g['coarse_trajectories'][arm]
            if pts and any(not(0<=x<=1 and 0<=y<=2/3) for x,y in pts):
                raise GuidanceValidationError('Every point must be in the head panel')
            if self.use_object:
                from benchmarks.robodojo.gpt.visual.guidance import _trajectory
                for suffix in ('approach','object_path','withdraw'):
                    key=arm+'_'+suffix
                    seq=_trajectory(payload[key],key)
                    if seq and any(not (0<=x<=1 and 0<=y<=2/3) for x,y in seq):
                        raise GuidanceValidationError(key+' must be in the head panel')
                    g[key]=seq if seq and any(x!=seq[0] for x in seq) else None
        return g

    def plan(self):
        encoded=self._batch[self._order[0]]
        p=self.planner
        p.set_episode_context(task=self._task_name,instruction=encoded['instruction'],
                              task_recipe=build_task_recipe(encoded['detailed_instruction'],self._task_name))
        receipt=self._finish_execution()
        for _ in range(self.max_give_ups):
            self.chunk=self._new_chunk()
            g=p.predict(self._planner_observation(encoded),encoded['instruction'],chunk_index=p.decision,
                        camera_name='cam_head',auxiliary_camera_names=('cam_left_wrist','cam_right_wrist'),
                        previous_execution=receipt)
            if g['mode']!='give_up':break
        else: raise RuntimeError('Terra gave up repeatedly')
        self.guidance=g
        idx=self.chunk['decision']
        static=self.live.publish(g,encoded['images']['head_camera'],idx,self.sam)
        for ref,mask in self.live.masks.items():
            if ref.startswith(f'{idx}_'):
                if not cv2.imwrite(str(self.folder/f'ref_{ref}.png'),mask):raise IOError('mask write')
        log=dict(frame=idx,fallbacks=self.live.fallbacks,object_enabled=self.use_object,
                 alternative_tcp=[self.live.tcp_static.get(pid) for pid in self.live.active.values()],plans=self.live.active,mode=g['mode'],masks=static['reference_present'].tolist(),
                 segments=[self.live.static.get(pid) for pid in self.live.active.values()])
        (self.folder/f'input_{idx:04d}.json').write_text(json.dumps(log))
        print('Terra',idx,g['mode'],g['subtask'],self.live.active,flush=True)
        return static

    def returned(self,cmd):
        i=self._order[0]
        return self._return_chunk(i,self._batch[i],self.chunk,self.guidance,cmd)

    def close(self):
        try:
            self._finish_execution()
            self.planner.finish_episode(status='client_closed')
        finally:
            self.planner.client.close()
