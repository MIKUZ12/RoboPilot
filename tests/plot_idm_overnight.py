"""Export every held-out checkpoint readout and the training curves for the morning report."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def export(base, runs):
    fig,axs=plt.subplots(len(runs),4,figsize=(15,3.3*len(runs)),squeeze=False,layout="constrained")
    records=[]
    for axes,run in zip(axs,runs,strict=True):
        h=json.loads((run/"history.json").read_text())
        assert h["status"]=="complete"
        updates=h["updates"]
        vals=h["validation"]
        best=h["best_step"]
        number=run.name.replace("ft_","").upper()
        steps=np.array([v["step"] for v in vals])
        block=25
        for values,label,color in (([r["flow_loss"] for r in updates],"7-axis mean","#194aa5"),
                                   ([r["flow_axis"][-1] for r in updates],"gripper component","#a7490b")):
            axes[0].plot(np.arange(block,len(values)+1),np.convolve(values,np.ones(block)/block,"valid"),
                         label=label,color=color,lw=1.2)
        axes[0].set_ylabel(f"{number}   flow loss")
        axes[0].set_title("Train, 25-update moving mean")
        axes[0].legend(fontsize=8)
        axes[1].plot(steps,[v["groups"]["all"]["mae"][2] for v in vals],"o-",ms=3,color="#194aa5")
        axes[1].set_title("Val Z action MAE (40 windows)")
        for key,label,color in (("pure_open_false_close_rate","open targets (160 steps)","#267761"),
                                ("pure_closed_false_open_rate","closed targets (128 steps)","#96542a")):
            axes[2].plot(steps,[v[key] for v in vals],"o-",ms=3,label=label,color=color)
        axes[2].set_title("Val wrong gripper sign")
        axes[2].set_ylim(-.04,1.06)
        axes[2].legend(fontsize=8)
        for key,label,color in (("open","all open (10)","#267761"),("closed","all closed (8)","#96542a"),
                                ("designated_closing","crossing (20)","#6555b8")):
            axes[3].plot(steps,[v["groups"][key]["gripper"] for v in vals],"o-",ms=3,label=label,color=color)
        axes[3].set_title("Val gripper MAE (windows)")
        axes[3].legend(fontsize=8)
        for ax in axes:
            ax.axvline(best,color="#49505b",linestyle=":",lw=1.3)
            ax.set_xlabel("Optimizer update")
            ax.grid(axis="y",alpha=.22)
        for i,v in enumerate(vals):
            g=v["groups"];step=v["step"]
            span=updates[vals[i-1]["step"]:step] if i else []
            records.append(dict(run=number,step=step,selected=step==best,eligible=v["eligible"],score=v["score"],
                                z_mae=g["all"]["mae"][2],open_false_close_steps=g["open"]["false_close_steps"],
                                total_open_steps=g["open"]["open_steps"],open_false_close_rate=v["pure_open_false_close_rate"],
                                closed_false_open_rate=v["pure_closed_false_open_rate"],open_mae=g["open"]["gripper"],
                                closed_mae=g["closed"]["gripper"],crossing_mae=g["designated_closing"]["gripper"],
                                mean_train_flow_since_prior_val=float(np.mean([r["flow_loss"] for r in span])) if span else None))
    fig.savefig(base/"overnight_validation.png",dpi=170)
    plt.close(fig)
    with (base/"overnight_validation.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("runs",nargs="+",type=Path)
    args=p.parse_args()
    export(args.base,args.runs)
