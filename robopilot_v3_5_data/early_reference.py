"""Segment only the actual issue frame. Future masks check identity, never produce inputs."""
from entities import *
from tracking import Segmenter
from common import decode
import h5py
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
CACHE=HERE/'state'/'early_jobs.json'

def select():
    if CACHE.exists():return load(CACHE)
    p=pd.read_parquet(INDEX/'plans.parquet')
    s=pd.read_parquet(INDEX/'segments.parquet')
    paths=pd.read_parquet(OLD/'episodes.parquet',columns=['episode_uid','episode_path']).set_index('episode_uid').episode_path
    shared=set(map(tuple,s[(s.entity=='OBJECT')&s.duplicated(['episode_uid','sid'],False)][['episode_uid','sid']].values))
    jobs=[]
    for uid,t in p.groupby('episode_uid'):
        plans=load(OUT/uid/'schedule.json');seq=load(OUT/uid/'conditions.json')
        refs=load(A/uid/'object_references.json')
        tests=[]
        for a in arms:
            prev=None
            for pid,pa in plans.items():
                if pa['arm']!=a:continue
                old=prev;prev=pid
                if old is None or plans[old]['finish']+1!=pa['issue']:continue
                first=seq[old]['segments'];second=seq[pid]['segments']
                if not any(k['entity']=='OBJECT' for k in first):continue
                obj=[k for k in second if k['entity']=='OBJECT']
                if len(obj)!=1:continue
                ef=obj[0]['reference'];rf=refs[ef]['reference_frame'];l=plans[old]['issue']
                if rf<=l or (uid,'obj_'+ef) in shared:continue
                if any(k['reference'] and k['reference']!=ef and refs[k['reference']]['reference_frame']>l for k in second):continue
                tests.append(dict(arm=a,first=old,second=pid,issue=l,ref=ef,original=rf,start_xy=obj[0]['path'][0]))
        if tests:jobs.append([uid,paths.loc[uid],tests])
    save(CACHE,jobs);return jobs

def check(f,z,test,frame,mask,score):
    t0,t1=test['issue'],test['original'];ef=test['ref']
    h,w=mask.shape
    # Stationary, unoccluded instance check, based on the interior pixels at issue.
    if score<.80:return 'low_sam_score'
    x,y=np.rint((np.asarray(test['start_xy'])+.5)*[w/320,h/256]-.5).astype(int)
    if not (0<=x<w and 0<=y<h and mask[y,x]):return 'start_outside'
    ref=readmask(A/test['uid']/'object_masks'/(ef+'.npz'),0)
    if ref is None:return 'reference_missing'
    test['iou']=float(np.count_nonzero((ref>0)&(mask>0))/np.count_nonzero((ref>0)|(mask>0)))
    if test['iou']<.80:return 'identity_or_motion'
    inside=cv2.erode(mask,np.ones((3,3),np.uint8))>0
    if inside.sum()<20:return 'small_interior'
    # Reject near-finger regions and paths likely to have disturbed this instance.
    dist=cv2.distanceTransform(1-mask,cv2.DIST_L2,5)
    for a in arms:
        pts=z[a+'_tcp_2d'][t0:t1+1]
        if not np.isfinite(pts).all():return 'invalid_projection'
        ix,iy=np.clip(np.rint(pts).astype(int),0,[w-1,h-1]).T
        if dist[iy,ix].min()<10:return 'tcp_interference'
    initial=frame[inside].astype('f')
    worst=1.
    for k in sorted(set(range(t0+4,t1,4))|{t1}):
        im=decode(f[k])
        fraction=float((np.abs(im[inside].astype('f')-initial).mean(1)<18).mean())
        worst=min(worst,fraction)
        if worst<.85:return 'appearance_or_occlusion'
    test['min_match']=worst
    return 'accepted'

def worker(arg):
    gpu,jobs=arg;seg=None;rows=[]
    for u,source,items in jobs:
        d=OUT/u;out=d/'early.json'
        if out.exists():rows+=load(out);continue
        if seg is None:seg=Segmenter('cuda:'+str(gpu))
        with h5py.File(source,'r') as f,np.load(A/u/'eef_tracks.npz') as z:
            cam=f['vision/cam_head/colors']
            frames=[decode(cam[k['issue']]) for k in items]
            h,w=frames[0].shape[:2]
            # Fixed 64px square at 640x480 around the spatial plan start. No later box.
            xy=(np.array([k['start_xy'] for k in items])+.5)*[w/320,h/256]-.5
            box=np.clip(np.c_[xy-32,xy+32],0,[w,h,w,h]).round().astype(int)
            prompts=[dict(l=i,r=i,box=box,ok=np.ones(len(items),bool)) for i in range(len(items))]
            seg.run(frames,prompts)
            for i,(test,p) in enumerate(zip(items,prompts)):
                test['uid']=u
                if i not in p['key']:test['reason']='no_mask';continue
                mask,score=p['key'][i];test['score']=score
                test['reason']=check(cam,z,test,frames[i],mask,score)
                if test['reason']=='accepted':
                    file='issue_'+test['first']+'_'+test['ref']+'.png'
                    assert cv2.imwrite(str(d/file),mask*255);test['file']=file
        save(out,items);rows.extend(items)
    return rows
if __name__=='__main__':
    jobs=select();pilot='--pilot' in sys.argv
    if pilot:jobs=jobs[:60]
    print('episodes',len(jobs),'adjacent effects',sum(len(j[2]) for j in jobs),flush=True)
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        outputs=sum(pool.map(worker,[(i,jobs[i::4]) for i in range(4)]),[])
    save(REPORT/('early_pilot.json' if pilot else 'early_results.json'),outputs)
    print(Counter(k['reason'] for k in outputs))
