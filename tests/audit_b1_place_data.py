"""Count action phases actually seen by the 32-pair model and the expert Train set."""
from pathlib import Path
import sys
import h5py
import numpy as np

from diagnose_b1_place import SOURCE,read
from vta_tracks_data import Tracks
from vta_cf_ablation_data import save


def stats(actions):
    open_state=actions[:,6]<0
    return dict(initial_open=bool(open_state[0]),final_open=bool(open_state[-1]),
        open_commands=int(open_state.sum()),close_commands=int((actions[:,6]>0).sum()),
        close_to_open_count=int((~open_state[:-1]&open_state[1:]).sum()),
        open_to_close_count=int((open_state[:-1]&~open_state[1:]).sum()))


def main(out):
    db=Tracks()
    manifest=read(SOURCE/'manifest.json')
    cf=[]
    for pair in manifest['train']:
        for ep in pair['ids']:
            assert ep in db.splits['train']['samples']
            q,actions,_=db.clip('cf',pair['task'],ep,0,images=False)
            cf.append(dict(task=pair['task'],sample=ep,context=pair['context'],**stats(actions),
                hand_displacement_cm=100*float(np.linalg.norm(q[-1,:3]-q[0,:3])),
                finger_delta_mm=1000*float(abs(np.diff(q[-1,6:])[0])-abs(np.diff(q[0,6:])[0]))))
    experts=[]
    with h5py.File(db.paths[9]) as f:
        for task,ep in db.splits['train']['experts']:
            if task!=9:continue
            g=f[f'data/demo_{ep}'];a=g['actions'][1:]; is_open=a[:,6]<0
            release=np.flatnonzero(~is_open[:-1]&is_open[1:])+1
            z=g['obs']['ee_pos'][:,2]
            experts.append(dict(demo=ep,controls=len(a),release_actions=release.tolist(),
                eef_z_at_release=z[release].tolist(),**stats(a)))
    save(out/'training_tail_audit.json',dict(cf_first_16=cf,expert_book_train=experts,
        note='CF clips used only obs[0:17] and controls [0:16]. Grip command sign transition alone does not imply release of a held object. All expert rows are from the existing Train manifest.'))
    print('CF windows',len(cf),'close-to-open',sum(x['close_to_open_count']>0 for x in cf),
          'expert-book',len(experts),'releasing',sum(len(x['release_actions'])>0 for x in experts),flush=True)
    db.close()

if __name__=='__main__':main(Path(sys.argv[1]))
