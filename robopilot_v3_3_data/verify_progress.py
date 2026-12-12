"""Targeted, real-window equivalence and geometric progress probes."""
from gpm import *
from motion import path
from dataset import CollaborativeDataset
import torch
def check():
 # Two true samples at the same future frame with different published plans.
 sc=side('build_tower__episode_0000000');seq=sc.schedule['right']
 x,y=next((x,y) for x,y in zip(seq,seq[1:]) if y['issue']-x['until']<=32)
 t=max(y['issue'],x['post_end']+1)
 old,oldv=sc.gpm([None,x['plan_id']],t);new,newv=sc.gpm([None,y['plan_id']],t)
 assert not old[4:7].any() and oldv[4:7,:32].all()
 assert new[4:7].any() and newv[4:7,:32].all()
 for j in [x,y]:
  assert sc.refs[j['effect_id']]['reference_frame']<=j['issue']
  assert sc.active('right',j['issue'])==sc.active('right',j['start'])
 # Repeated points and a reversal, with explicit order and a hidden observation.
 pts=np.array([[0,8],[10,8],[10,8],[10,8],[0,8]],float)
 poly,pm=path(pts,0,np.array([True,True,True,False,True]))
 toy=dict(plan_id='p',object_path=poly)
 params={'p_object_'+k:v for k,v in pm.items()}
 a,ok,_=suffix(toy,params,'object',1)
 b,ok2,_=suffix(toy,params,'object',2)
 assert ok and ok2 and np.array_equal(a,b),(a,b)
 assert not suffix(toy,params,'object',3)[1]
 assert not len(suffix(toy,params,'object',5)[0])
 assert np.array_equal(line(a),line(b))
 print('pause, foldback, same future frame',t,x['plan_id'],y['plan_id'])
if __name__=='__main__':check()
