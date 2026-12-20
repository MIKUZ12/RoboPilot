"""Terra normalized 2D head-camera curves to V3.7's native ordered EEF and OBJECT inputs."""
from rt37_jitter_eval.common import *
from rt37_jitter_eval.kinematics import project
import numpy as np,cv2,torch
from PIL import Image
from dynamic import vertices
from entities import line
from robopilot.spatial import STATIC
from robopilot_rt37_shared.jaw import matrix,envelope,veto
from robopilot_rt37_shared.visual import strip
from openwam.dataloader.robotwin import (format_prompt_for_inference,assemble_multiview_layout,
     Normalizer,load_mode_stats,YAML_TO_NORM_MODE,parse_unify_spec,map_to_unify,unmap_from_unify)
from benchmarks.utils.action_conversion import robotwin_endpose_to_eef20d,eef20d_to_ee16d

class Native:
    def __init__(self):
        self.norm=Normalizer(mode=YAML_TO_NORM_MODE['min-max'],stats=load_mode_stats(
                   str(DATA/'manifests/robotwin_demo_clean_openwam_legacy_stats.npy'),'eef'))
        self.dst=parse_unify_spec(['0-9','34-43'])
        assert np.array_equal(self.dst,np.r_[0:10,34:44])
    def obs(self,pub,instruction):
        p=pub['state']
        raw=robotwin_endpose_to_eef20d(p[:7],p[8:15],p[7],p[15])
        uni,mask=map_to_unify(self.norm.normalize(raw[None]).astype('f'),self.dst)
        frames={name:Image.fromarray(im).convert('RGB') for name,im in zip(CAMS,pub['images'])}
        canvas=assemble_multiview_layout(frames,list(CAMS),384,320)
        return dict(first_frame_image=[canvas],prompt=format_prompt_for_inference(instruction),
                    proprio=torch.from_numpy(uni),proprio_mask=torch.from_numpy(mask[None]))
    def action(self,action):
        arr=unmap_from_unify(action,self.dst)
        raw=self.norm.unnormalize(arr)
        out=np.stack([eef20d_to_ee16d(q) for q in raw])
        assert out.shape==(len(arr),16) and np.isfinite(out).all()
        return out

def segments(paths):
    k=max(1,*map(len,paths))
    n=max([1]+[len(p['xy']) for parts in paths for p in parts])
    typ=np.zeros((2,k),np.int64)
    labels=np.zeros_like(typ)
    maps=np.zeros((2,k,48,40),'f')
    pts=np.zeros((2,k,n,2),'f')
    ok=np.zeros((2,k,n),bool)
    refs=np.zeros((2,k,256,320),'f')
    for i,arm in enumerate(paths):
        for j,p in enumerate(arm):
            x=np.array(p['xy'])
            typ[i,j]=1 if p['kind']=='EEF' else 2
            pts[i,j,:len(x)]=x
            ok[i,j,:len(x)]=True
            maps[i,j,:32]=line(x)
            if 'mask' in p:
                assert p['kind']=='OBJECT' and p['mask'].any()
                refs[i,j]=cv2.resize(p['mask'].astype('f'),(320,256),interpolation=cv2.INTER_AREA)
                labels[i,j]=p['label']
    fields=dict(entity_plans=maps,entity_paths=pts,point_present=ok,entity_types=typ,entity_present=typ>0,
                reference_entities=refs,reference_present=labels>0,reference_ids=labels)
    assert set(fields)==set(STATIC) and not maps[:,:,32:].any()
    return {k:torch.from_numpy(v) for k,v in fields.items()}

def masks(sam,pub,plan):
    targets=plan['targets']
    items={}
    for arm in ARMS:
        u=plan[arm]
        bi=plan[arm+'_target']
        if u['update']=='issue' and u['carry'] and 0<=bi<len(targets):
            box=np.array(targets[bi]['box'])*[320,240,320,240]
            if (box[2:]-box[:2]).min()>=3:
                items[bi]=dict(l=0,r=0,ok=[True],box=[box])
    if not items:return {},None
    rgb=pub['images'][0]
    sam.run([rgb],list(items.values()))
    jaws={a:(matrix(p[None,:7],pub['E'],pub['K']),p[None,7]) for a,p in zip(ARMS,pub['state'].reshape(2,8))}
    return items,veto(rgb,envelope(jaws,0))

def make_path(xy,kind='EEF',**kw):
    x=np.array(xy,dtype=float)*[320,256]-.5
    x=x[vertices(x)]
    return dict(kind=kind,xy=x.tolist(),**kw)
class Plans:
    def __init__(self):
        self.active={a:[] for a in ARMS}
        self.issued={a:None for a in ARMS}
    def receipt(self):
        return {a:dict(issued=self.issued[a],entities=[dict(kind=p['kind'],points=((np.array(p['xy'])+.5)/[320,256]).round(4).tolist()) for p in parts]) for a,parts in self.active.items()}
    def update(self,g,pub,sam,idx):
        jobs,excluded=masks(sam,pub,g)
        _,tcp=project(pub)
        notes={}
        for i,arm in enumerate(ARMS):
            u=g[arm]
            if u['update']=='keep' and self.active[arm]:continue
            if u['update']=='idle':
                self.active[arm]=[]
                self.issued[arm]=None
                continue
            paths=[]
            bi=g[arm+'_target']
            if u['eef']:
                pts=np.asarray(u['eef'],dtype=float)
                if ((tcp[i]>=-.25)&(tcp[i]<=1.25)).all():pts[0]=tcp[i]
                paths.append(make_path(pts))
            if u['carry']:
                mask=None
                if bi in jobs and 0 in jobs[bi]['key']:
                    raw,score=jobs[bi]['key'][0]
                    pt=np.asarray(u['carry'][0])*[320,240]
                    box=jobs[bi]['box'][0]
                    if (box[:2]<=pt).all() and (pt<=box[2:]).all():
                        mask=strip(raw,excluded,pt)
                if mask is not None:
                    paths.append(make_path(u['carry'],'OBJECT',mask=mask,label=2*idx+bi+1,mask_score=score))
                else:
                    # The training set represents ambiguous transport as TCP motion.
                    notes[arm]='carry_as_eef_no_reliable_mask'
                    pts=[] if not paths else list((np.asarray(paths.pop()['xy'])+.5)/[320,256])
                    paths=[make_path(pts+list(u['carry']))]
            self.active[arm]=paths
            self.issued[arm]=idx if paths else None
            if not paths:notes[arm]='empty_issue_or_keep'
        result=segments([self.active[a] for a in ARMS])
        return result,dict(active=self.receipt(),fallbacks=notes,refs={a:[int(p['mask'].sum()) for p in self.active[a] if 'mask' in p] for a in ARMS})
