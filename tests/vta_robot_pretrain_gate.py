"""Quality and scaling checks for the matched pretrained initialization."""
from pathlib import Path
import sys,json
import numpy as np
from vta_cf_ablation_data import save
from vta_robot_pretrain_ablation import CONTROL

def metric(folder,arm,step,seed=173):
    return json.loads((folder/'single'/arm/f'eval_{step:04d}/seed{seed}/train/ctx3343/metrics.json').read_text())

def quality(folder):
    results=[]
    for step in (0,500):
        x=metric(folder,'B0',step);before=metric(CONTROL,'B0',0)
        with np.load(Path(x['montage']).with_name('videos.npz')) as data:
            z=data['generated']
            for ix,view in enumerate(('external','wrist')):
                a=z[:,1:,:,128*ix:128*(ix+1)].astype(float);gt=data['gt'][:,1:,:,128*ix:128*(ix+1)].astype(float)
                intensity=float(a.std(axis=(2,3,4)).min())
                q=x[view]['quality_gt_mae'];ref=before[view]['quality_gt_mae']
                contrast=float(a.std(axis=(2,3,4)).mean()/max(gt.std(axis=(2,3,4)).mean(),1e-6))
                results.append(dict(step=step,view=view,minimum_frame_std=intensity,contrast_ratio=contrast,
                    gt_pixel_mae=q,downstream_baseline_mae=ref,passed=bool(np.isfinite(a).all() and intensity>8 and .45<contrast<2 and q<max(ref*2,ref+15))))
    save(folder/'visual_quality_gate.json',results)
    return all(r['passed'] for r in results)

def scaling(folder):
    candidates=[]
    for arm in ('B0','B1','B2'):
        for step in (150,250,500):
            main=metric(folder,arm,step)
            if main['response']<.2 or min(main['own_cos'])<=0 or main['direction_cos']<.5:continue
            base=Path(main['montage']).parents[5]
            others=[metric(folder,arm,step,s) for s in (271,409) if (folder/'single'/arm/f'eval_{step:04d}/seed{s}/train/ctx3343/metrics.json').exists()]
            good=lambda r:r['response']>=.2 and min(r['own_cos'])>0 and r['direction_cos']>=.5
            old=metric(CONTROL,arm,step)
            candidates.append(dict(arm=arm,step=step,primary_response=main['response'],old_response=old['response'],
                corroborating_seeds=sum(map(good,others)),needs_seed_check=not others,improves=main['response']>old['response']))
    save(folder/'scaling_gate.json',dict(rule='Primary projected response >=20%, differential cosine >=0.5, both own directions positive, better than matched control and replicated on >=1 additional seed.',candidates=candidates))
    if any(c['needs_seed_check'] and c['improves'] for c in candidates):return 3
    return 0 if any(c['corroborating_seeds'] and c['improves'] for c in candidates) else 2

if __name__=='__main__':
    folder=Path(sys.argv[1]);sys.exit((0 if quality(folder) else 2) if sys.argv[2]=='quality' else scaling(folder))
