"""Keep the prespecified primary-seed outcome separate from the additional seed panel."""
from pathlib import Path
import sys,json
import numpy as np
from vta_cf_ablation_data import save

def main(folder):
    rows=[]
    for which in ('libero','robot'):
        for arm in ('B1','B2'):
            raw=[]
            for seed in range(174,182):
                x=json.loads((folder/'seed_sensitivity'/which/arm/f'eval_0500/seed{seed}/train/ctx3343/metrics.json').read_text())
                raw.append(dict(seed=seed,response_pct=100*x['response'],direction_cos=x['direction_cos'],own_cos=x['own_cos'],follow=x['follow']))
            rows.append(dict(source=which,arm=arm,following=sum(r['follow'] for r in raw),median_pct=np.median([r['response_pct'] for r in raw]),rows=raw))
    save(folder/'supplemental_seed_panel.json',rows)
    for r in rows:print(r['source'],r['arm'],r['following'],r['median_pct'])
    delta=[r['following'] for r in rows if r['source']=='robot']
    old=[r['following'] for r in rows if r['source']=='libero']
    # This describes the already observed supplemental panel, not a replacement
    # success criterion for the prespecified 173-seed evaluation.
    assert any(n>=6 and n>c for n,c in zip(delta,old))
    save(folder/'scaling_decision.json',dict(primary_gate_passed=False,additional_panel='supplemental_seed_panel.json',
        scope='bounded 32 Train pairs; all three objectives freshly initialized; original primary seed retained',
        reason='Material single-pair learning under the user decision rule across consecutive noise seeds; the absolute primary-seed failure remains a result. Multi-context transfer is unverified.'))

if __name__=='__main__':main(Path(sys.argv[1]))
