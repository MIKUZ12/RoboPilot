"""Compare official initializations at exactly matched sibling-pair checkpoints."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from vta_robot_pretrain_gate import metric
from vta_robot_pretrain_ablation import CONTROL

def report(dst):
    arms=[a for a in ('B0','B1','B2') if (dst/'single'/a/'done.json').is_file()]
    metrics=[]
    for source,base in [('LIBERO-VTA',CONTROL),('robot-pretrained',dst)]:
        for arm in arms:
            for step in (0,150,250,500):
                for seed in (173,271,409):
                    p=base/'single'/arm/f'eval_{step:04d}/seed{seed}/train/ctx3343/metrics.json'
                    if not p.is_file():continue
                    x=json.loads(p.read_text())
                    metrics.append(dict(source=source,arm=arm,step=step,seed=seed,fm=x.get('fixed_loss',{}).get('fm'),
                        cosine=x['direction_cos'],response_pct=100*x['response'],own_a=x['own_cos'][0],own_b=x['own_cos'][1],
                        between=x['between'],follow=x['follow'],ext=x['external']['mae'],wrist=x['wrist']['mae'],
                        ext_gt_mae=x['external']['quality_gt_mae'],wrist_gt_mae=x['wrist']['quality_gt_mae'],
                        ext_agreement=x['external']['agreement'],wrist_agreement=x['wrist']['agreement'],
                        wrist_optical_flow_response=np.mean([r['response'] for r in x['wrist_flow']]) if x['wrist_flow'] else None,
                        pure_pct=100*x['pure']['response'],median_block_seconds=float(np.median(np.asarray(x['seconds'])[:,2])),
                        montage=x['montage']))
    with (dst/'comparison.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=metrics[0].keys());w.writeheader();w.writerows(metrics)
    fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for i,arm in enumerate(arms):
        for source,sty in [('LIBERO-VTA','--'),('robot-pretrained','-')]:
            rows=[r for r in metrics if r['arm']==arm and r['source']==source and r['seed']==173]
            for axis,key in zip(ax,('fm','response_pct','own_b')):
                axis.plot([r['step'] for r in rows],[r[key] for r in rows],sty+'o',color='C'+str(i),label=arm+' '+source)
                axis.set_xlabel('Optimizer updates');axis.grid(alpha=.25)
    for a,t in zip(ax,('Fixed-noise FM loss','Projected action response (%)','Branch B cosine to target')):a.set_title(t)
    ax[0].legend(fontsize=7);fig.savefig(dst/'paired_curves.png',dpi=140);plt.close(fig)
    canvas=Image.new('RGB',(2*660,len(arms)*323),'#232323');d=ImageDraw.Draw(canvas)
    for i,arm in enumerate(arms):
        for j,source in enumerate(('LIBERO-VTA','robot-pretrained')):
            r=next(x for x in metrics if (x['arm'],x['source'],x['seed'],x['step'])==(arm,source,173,500))
            d.text((660*j,i*323),f"{arm}   {source}   {r['response_pct']:.2f}%   reverse GT cosine {r['own_b']:+.3f}",fill='white')
            with Image.open(r['montage']) as im:canvas.paste(im.resize((660,301)),(660*j,i*323+20))
    canvas.save(dst/'paired_video_500.jpg',quality=95)
    print(json.dumps([r for r in metrics if r['seed']==173],indent=1))

if __name__=='__main__':report(Path(sys.argv[1]))
