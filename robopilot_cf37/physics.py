"""Physical state at RGB t comes from action t-1. The first frame has no measured object pose."""
import json,numpy as np
def observed(f):
 m=json.loads(f.attrs['cf_manifest']);t=m['task'];p=f['counterfactual/physics_after_action'][:]
 if t=='press_by_number':return {}
 if 'goals' in m and m.get('goals') and p.shape[1]==7*(len(m['goals'])+len(m.get('untouched',[]))):
  cols={k:7*i for i,k in enumerate([g[0] for g in m['goals']]+m.get('untouched',[]))}
 elif t=='cover_blocks':cols={'cup'+str(j):15*j+8 for j,c in enumerate(m['colors'])}
 elif t=='fold_clothes':cols={a:i*3 for i,a in enumerate(['left_sleeve','right_sleeve','left_hem','right_hem'])}
 elif t=='store_laptop_and_headphones':cols={'mouse':1}
 elif t=='pour_liquid_into_cup':cols={'bottle':2,'cup':9}
 elif t=='pour_balls_into_vase':cols={'cup':2}
 elif t in ('stack_blocks','stack_bowls','swap_T','insert_tubes'):cols={t+str(i):7*i for i in range(p.shape[1]//7)}
 elif t in ('match_and_pick_from_conveyor','play_tic_tac_toe','swap_blocks'):cols={t+str(i):3*i for i in range(p.shape[1]//3)}
 elif t in ('deposit_coin','fasten_screws','insert_key','hang_mugs','push_T','play_Xylophone','make_toast'):cols={t:0}
 else:raise ValueError((t,p.shape,m.get('goals')))
 return {k:np.vstack([np.full((1,3),np.nan),p[:-1,i:i+3]]) for k,i in cols.items()}
def project(z,p):
 e=z['extrinsic']
 q=(np.swapaxes(e[:,:3,:3],1,2)@(p-e[:,:3,3])[:,:,None])[:,:,0]*[1,-1,-1]
 x=q@z['intrinsic'].T
 return x[:,:2]/x[:,2:]
