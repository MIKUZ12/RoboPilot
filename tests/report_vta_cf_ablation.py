"""Aggregate matched seeds and contexts without changing an evaluation decision."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw

def read(p):return json.loads(p.read_text())

def csv_save(p,rows):
    if not rows:return
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def render(root):
    rows=[];updates=[];closed=[];resources=[]; summaries=[]
    for phase in ('single','multi'):
        for arm in ('B0','B1','B2'):
            base=root/phase/arm
            merged={}
            for path in sorted(base.glob('updates_from*.jsonl')):
                for line in path.read_text().splitlines():
                    r=json.loads(line);merged[r['step']]=r
            limit=500 if phase=='single' else 2000
            assert sorted(merged)==list(range(1,limit+1))
            for r in merged.values():
                pairs=r['pairs'];g=r['parameter_gradient_components']
                updates.append(dict(phase=phase,arm=arm,step=r['step'],
                    **{k:np.mean([p[k] for p in pairs]) for k in ('fm','cf','motion_cf','weighted_cf','cf_pair_flow_gradient_norm')},
                    high_sigma_pairs=sum(p['sigma']>=.7 for p in pairs),encoder_grad=r['grad_encoder'],lora_grad=r['grad_lora'],
                    encoder_cf_grad=None if g is None else g['cf'][0],lora_cf_grad=None if g is None else g['cf'][1],
                    encoder_fm_grad=None if g is None else g['fm'][0],lora_fm_grad=None if g is None else g['fm'][1],
                    seconds=r['seconds'],peak_gib=r['peak_gib']))
            resources.append(dict(phase=phase,arm=arm,updates=len(merged),pairs=1 if phase=='single' else 32,batch=2 if phase=='single' else 8,
                train_minutes=sum(r['seconds'] for r in merged.values())/60,
                peak_train_gib=max(r['peak_gib'] for r in merged.values()),full_run_last_session_seconds=read(base/'done.json')['last_run_seconds']))
            for p in sorted(base.glob('eval_*/seed*/*/ctx*/metrics.json')):
                x=read(p);l=x.get('fixed_loss',{});v=x['pure'];w=x['wrist_flow']
                rows.append(dict(phase=phase,arm=arm,step=x['step'],seed=x['seed'],split=p.parents[1].name,task=x['task'],context=x['context'],
                    id_a=x['ids'][0],id_b=x['ids'][1],fm=l.get('fm'),cf=l.get('cf'),motion_cf=l.get('motion_cf'),weighted_cf=l.get('weighted_cf'),
                    ext=x['external']['mae'],wrist=x['wrist']['mae'],ext_agree=x['external']['agreement'],wrist_agree=x['wrist']['agreement'],
                    ext_gt_mae=x['external']['quality_gt_mae'],wrist_gt_mae=x['wrist']['quality_gt_mae'],
                    wrist_flow_response=np.mean([a['response'] for a in w]) if w else None,
                    delta_cos=x['direction_cos'],response=100*x['response'],follow=int(x['follow']),between=x['between'],
                    gt_between=x['gt_between'],own_a=x['own_cos'][0],own_b=x['own_cos'][1],pure_norm=v['flow_diff'],
                    pure_cos=v['cos'],pure_response=100*v['response'],token_a=v['token_norm'][0],token_b=v['token_norm'][1],
                    token_delta=v['token_delta'],vta_s=np.median(np.asarray(x['seconds'])[:,0]),
                    a_s=np.median(np.asarray(x['seconds'])[:,1]),block_s=np.median(np.asarray(x['seconds'])[:,2]),montage=x['montage']))
            if phase=='multi':
                closed.extend(dict(arm=arm,**x) for x in read(base/'closed/metrics.json'))
    groups=sorted({(r['phase'],r['arm'],r['step'],r['seed'],r['split']) for r in rows})
    for phase,arm,step,seed,split in groups:
        rs=[r for r in rows if (r['phase'],r['arm'],r['step'],r['seed'],r['split'])==(phase,arm,step,seed,split)]
        entry=dict(phase=phase,arm=arm,step=step,seed=seed,split=split,pairs=len(rs),following=sum(r['follow'] for r in rs))
        for k in ('response','delta_cos','between','own_a','own_b','fm','cf','motion_cf','weighted_cf','ext','wrist','ext_agree','wrist_agree','ext_gt_mae','wrist_gt_mae',
            'pure_norm','pure_cos','pure_response','token_a','token_b','token_delta','block_s','vta_s','a_s','wrist_flow_response'):
            vs=[r[k] for r in rs if r[k] is not None]
            entry[k+'_mean']=float(np.mean(vs)) if vs else None;entry[k+'_median']=float(np.median(vs)) if vs else None
        summaries.append(entry)
    # Summarize within-context treatment differences at seed 173. Resample contexts, not frames or seeds.
    contrasts=[]
    for phase,step,split in [('multi',2000,'train'),('multi',2000,'val')]:
        for left,right in [('B1','B0'),('B2','B1')]:
            def subset(arm):return {r['context']:r for r in rows if (r['phase'],r['step'],r['split'],r['seed'],r['arm'])==(phase,step,split,173,arm)}
            a,b=subset(left),subset(right);assert a.keys()==b.keys()
            d=np.array([a[i]['response']-b[i]['response'] for i in a]);g=np.random.default_rng(731)
            lo,hi=np.percentile(d[g.integers(len(d),size=(10000,len(d)))].mean(1),[2.5,97.5])
            contrasts.append(dict(phase=phase,split=split,comparison=f'{left} minus {right}',number=len(d),mean_pp=float(d.mean()),median_pp=float(np.median(d)),higher=int((d>0).sum()),lo_pp=lo,hi_pp=hi))
    for name,series in [('per_pair',rows),('curve_summary',summaries),('updates',updates),('closed',closed),('resources',resources),('paired_differences',contrasts)]:
        csv_save(root/f'{name}.csv',series)
    for phase in ('single','multi'):
        fig,axs=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
        for arm,color in zip(('B0','B1','B2'),('tab:blue','tab:orange','tab:green')):
            us=[u for u in updates if u['phase']==phase and u['arm']==arm]
            for ax,k in zip(axs[0],('fm','cf','weighted_cf')):
                width=25 if phase=='single' else 100
                ax.plot([u['step'] for u in us][width-1:],np.convolve([u[k] for u in us],np.ones(width)/width,'valid'),color=color,label=arm)
                ax.set_title(k+f' ({width}-update mean)')
            for sp,style in [('train','-'),('val','--')]:
                rs=sorted([r for r in summaries if r['phase']==phase and r['arm']==arm and r['seed']==173 and r['split']==sp and (phase=='single' or r['pairs']>1)],key=lambda r:r['step'])
                for ax,k in zip(axs[1],('response_mean','own_b_mean','pure_response_mean')):
                    if rs:ax.plot([r['step'] for r in rs],[r[k] for r in rs],style,marker='o',color=color,label=f'{arm} {sp}')
                    ax.set_title(k.replace('_',' '))
        for ax in axs.flat:ax.grid(alpha=.25);ax.set_xlabel('Optimizer updates');ax.legend(fontsize=7)
        fig.savefig(root/f'{phase}_curves.png',dpi=150);plt.close(fig)
    panels=[('single','train',500,[3343]),('multi','val',2000,[p['context'] for p in read(root/'manifest.json')['val']])]
    for phase,sp,step,contexts in panels:
        canvas=Image.new('RGB',(3*512,len(contexts)*(240+18)),'#222222');d=ImageDraw.Draw(canvas)
        for i,ctx in enumerate(contexts):
            for j,arm in enumerate(('B0','B1','B2')):
                r=next(r for r in rows if (r['phase'],r['arm'],r['step'],r['seed'],r['split'],r['context'])==(phase,arm,step,173,sp,ctx))
                with Image.open(r['montage']) as image:canvas.paste(image.resize((512,240)),(j*512,i*258+18))
                d.text((j*512,i*258),f"{arm} / context {ctx} / response {r['response']:.1f}%",fill='white')
        canvas.save(root/f'{phase}_{sp}_comparison.jpg',quality=94)
    print(json.dumps(dict(resources=resources,closed=closed,paired_contrasts=contrasts),indent=2))

if __name__=='__main__':render(Path(sys.argv[1]))
