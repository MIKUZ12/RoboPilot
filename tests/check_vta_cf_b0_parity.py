"""Cross-load each 150-step checkpoint and compare the two B0 backwards at fixed weights."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from vta_cf_ablation import Experiment
from vta_cf_ablation_data import PREVIOUS,SINGLE,save
import vta_sibling_probe as old

def main(folder):
    dst=folder/'implementation_parity';dst.mkdir()
    e=Experiment(folder,'single','B0');e.out=dst
    clips,samples,w=e.inputs(SINGLE);e.audit(samples)
    historical=json.loads((PREVIOUS/'B/result.json').read_text())
    current=json.loads((folder/'single/B0/eval_0150/seed173/train/ctx3343/metrics.json').read_text())
    rows={}
    for name,path,reference in [('historical',PREVIOUS/'B/adapter150.pt',historical['after']),
                               ('current',folder/'single/B0/checkpoint_0150.pt',current)]:
        ck=torch.load(path,weights_only=True,map_location=e.dev)
        e.mod.load_state_dict(ck['injector']);e.lora.load_state_dict(ck['video_qv'])
        if name=='historical':
            measured=e.evaluate_one(SINGLE,150,173,'train',range(73000,73008))
        else:
            measured=old.generated(e.rt,e.comp,e.mod,'B',clips,samples,dst,'legacy_on_current',3343)
        diffs={k:abs(measured[k]-reference[k]) for k in ('response','direction_cos','between')}
        diffs['own_max']=float(np.abs(np.subtract(measured['own_cos'],reference['own_cos'])).max())
        assert max(diffs.values())<1e-5,diffs
        gs=[]
        for seed in (17022,17151):
            def grads(legacy):
                e.opt.zero_grad(set_to_none=True)
                if legacy:
                    loss=float(np.mean(old.paired_loss(e.rt,e.mod,'B',samples,e.text,seed,True)))
                else:loss=e.objectives(samples,w,seed)[0]['fm']
                return loss,[p.grad.detach().clone().float() for p in e.params]
            fa,ga=grads(True);fb,gb=grads(False);fc,gc=grads(True)
            def comparison(a,b):
                delta=[(p-q) for p,q in zip(a,b)]
                return dict(max_abs=max(float(v.abs().max()) for v in delta),
                    relative_l2=float(torch.stack([v.square().sum() for v in delta]).sum().sqrt()/torch.stack([v.square().sum() for v in a]).sum().sqrt()))
            ab=comparison(ga,gb);ac=comparison(ga,gc)
            assert abs(fa-fb)<1e-6 and ab['relative_l2']<=max(1e-5,2*ac['relative_l2']), (fa,fb,ab,ac)
            gs.append(dict(seed=seed,fm_difference=abs(fa-fb),legacy_vs_current=ab,repeated_legacy=ac))
        rows[name]=dict(inference_difference=diffs,gradients=gs)
    save(dst/'verified.json',rows)

if __name__=='__main__':main(Path(sys.argv[1]))
