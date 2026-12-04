"""Tabulate the locked validation panel and plot training and intervention curves."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(p):return json.loads(p.read_text())


def main():
    out=Path(__file__).resolve().parents[2]/'experiments/vta-eef-trajectory'
    panel=read(out/'panel.json');stages=[s for s in (1,2) if (out/f'stage{s}/decision.json').exists()]
    assert stages
    fig,axes=plt.subplots(len(stages),3,figsize=(12,3.3*len(stages)),squeeze=False,layout='constrained')
    report=[];table=[]
    for s in stages:
        root=out/f'stage{s}';decision=read(root/'decision.json')
        logs=[json.loads(line) for line in (root/'train.jsonl').read_text().splitlines()]
        assert [r['step'] for r in logs]==list(range(1,len(logs)+1))
        batch=[case for r in logs for case in r['samples']]
        counts={key:sum(c[0]==key for c in batch) for key in ('expert','cf')}
        n_drop=sum(c[-1] for c in batch)
        probes=sorted((read(p) for p in root.glob('val_*/metrics.json')),key=lambda r:(r['step'],r['scale']))
        rows=[]
        for r in probes:
            by=r['rows']
            median=lambda values:float(np.median(values))
            rows.append(dict(step=r['step'],scale=r['scale'],following=r['following'],external_pass=r['external'],wrist_pass=r['wrist'],
                    delta_action_cos=r['median_delta_cos'],displacement_ratio=r['median_ratio'],
                    own_cos=median([x for b in by for x in b['own_cos']]),pred_pair_cos=median([b['pred_pair_cos'] for b in by]),
                    ext_mae=median([b['external']['mae'] for b in by]),wrist_mae=median([b['wrist']['mae'] for b in by]),
                    ext_gt_projection=median([b['external']['agreement'] for b in by]),
                    wrist_gt_projection=median([b['wrist']['agreement'] for b in by]),
                    pixel_eef_cos=median([v for b in by for v in b['external'].get('tracked_cos',[])]) if any('tracked_cos' in b['external'] for b in by) else None,
                    eef_valid=sum('tracked_cos' in b['external'] for b in by),seconds=r['times']))
        loss=[r['loss'] for r in logs];smooth=np.convolve(loss,np.ones(25)/25,mode='valid')
        a,b,c=axes[s-1];a.plot(range(25,len(loss)+1),smooth);a.set(xlabel='Update',ylabel='Video flow loss (25-update mean)',title=f'Stage {s}')
        single=[r for r in rows if r['scale']==1]
        b.plot([r['step'] for r in single],[r['following'] for r in single],marker='o');b.set(xlabel='Update',ylabel='Following pairs',ylim=(-.2,len(panel['pairs'])+.2))
        for key,label in [('ext_mae','External EEF region'),('wrist_mae','Wrist')]:
            c.plot([r['step'] for r in single],[r[key] for r in single],marker='o',label=label)
        c.set(xlabel='Update',ylabel='Branch difference (MAE, 0–255)');c.legend()
        wins=[float(np.mean(loss[i:i+100])) for i in range(0,len(loss),100)]
        report.append(dict(stage=s,steps=len(logs),source=counts,drop=n_drop,samples=len(batch),seconds=logs[-1]['seconds'],
                           peak_GiB=max(r['peak_GiB'] for r in logs),loss_by_100=wins,first25=np.mean(loss[:25]),last25=np.mean(loss[-25:]),
                           validation=rows,decision=decision))
        for x in rows:
            table.append(f"| {s} | {x['step']} | {x['scale']:g} | {x['following']}/{len(panel['pairs'])} | {x['delta_action_cos']:.3f} | {x['displacement_ratio']:.3f} | {x['ext_mae']:.2f} | {x['wrist_mae']:.2f} | {x['wrist_gt_projection']:.3f} | {x['seconds'][0]:.2f} |")
    fig.savefig(out/'curves.png',dpi=160);plt.close(fig)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (out/'panel_results.md').write_text("# 固定 Val 分叉面板\n\n| 阶段 | 步 | 轨迹 CFG | 跟随对 | 分叉方向余弦 | 位移响应比 | 外图 ROI 差 | 腕图差 | 腕图真值投影比 | 视频秒/块 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"+"\n".join(table)+'\n')
    print(json.dumps([{k:v for k,v in r.items() if k!='validation'} for r in report],indent=2))


if __name__=='__main__':main()
