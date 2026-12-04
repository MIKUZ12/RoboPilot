"""Read official release metadata and exercise the shared Wan/T5 frontend on Train RGB."""
from dataclasses import replace
import json
import tarfile
from xml.etree import ElementTree

import h5py
import numpy as np
import requests
import torch
from open_wam.configs.loader import load_experiment_config
from open_wam.data.raw_video import build_canonical_video_preprocessor
from open_wam.models.visual_tower.reference_assets import LingbotReferenceAssets

from idm_book_data import Demo, ROOT, VIEWS


OUT = ROOT/"experiments/openwam-vta-inventory"
HF = "https://huggingface.co"
ORG = "OpenWAM-Stanford"


def fetch(path):
    r = requests.get(HF+path, timeout=12)
    r.raise_for_status()
    return r


def inventory():
    ds=ROOT/"dataset"
    cf=ds/"LIBERO-CF64k"
    train=json.loads((ROOT/"experiments/idm-asymmetric-r1/split.json").read_text())["splits"]["train"]
    selected=set(train["samples"])
    samples=[r for r in map(json.loads,(cf/"samples.jsonl").open()) if r["sample_id"] in selected]
    context_ids={r["context_id"] for r in samples}
    contexts=[r for r in map(json.loads,(cf/"contexts.jsonl").open()) if r["context_id"] in context_ids]
    assert len(samples)==len(selected) and len(contexts)==len(context_ids)
    assert all(r["parent_id"] in train["parents"] for r in contexts)
    for shard in {r["shard"] for r in samples+contexts}:
        with tarfile.open(cf/shard,"r:") as tar:
            assert all(tar.getmember(r["path"]).size==r["bytes"] for r in samples+contexts if r["shard"]==shard)
    cams={}
    tasks=json.loads((cf/"dataset.json").read_text())["tasks"]
    for t,task in enumerate(tasks):
        file,=(ds/"libero_10").glob("*_"+task["prompt"].replace(" ","_")+"_demo.hdf5")
        episodes=[e for tid,e in train["experts"] if tid==t]
        with h5py.File(file) as store:
            for ep in episodes:
                g=store[f"data/demo_{ep}"]
                assert (g["states"].shape[0],3)==g["obs/ee_pos"].shape
                xml=ElementTree.fromstring(g.attrs["model_file"])
                cam=xml.find("./worldbody/camera[@name='agentview']")
                key=(cam.get("pos"),cam.get("quat"),cam.get("fovy","default"))
                cams.setdefault(key,set()).add(t)
    return dict(train_experts=len(train["experts"]),train_cf=len(samples),contexts=len(contexts),
                sample_shards=len({r["shard"] for r in samples}),context_shards=len({r["shard"] for r in contexts}),
                camera_sets=[dict(position=p,quat=q,fovy=f,tasks=sorted(v)) for (p,q,f),v in cams.items()])


@torch.inference_mode()
def frontend(cfg):
    assets=LingbotReferenceAssets.maybe_load(replace(cfg.backbone,
        pretrained_model_name_or_path=str(ROOT/"ckpt/lingbot-va-base"),
        load_wan_vae_frontend=True,load_text_conditioning=True))
    dev=torch.device("cuda:0")
    kw=dict(device=dev,dtype=torch.bfloat16)
    bare=assets.encode_text(None,**kw)
    blank=assets.encode_text(("",),**kw)
    negative=assets.encode_blank_text(batch_size=1,**kw)
    real=assets.encode_text(("pick up the book and place it in the back compartment of the caddy",),**kw)
    assert bare is None and torch.equal(blank, negative)
    demo=Demo(10)
    views={n:torch.from_numpy(np.ascontiguousarray(demo.images[k][:17,::-1]))
           for n,k in zip(cfg.data.camera_names,VIEWS,strict=True)}
    packed=build_canonical_video_preprocessor(cfg.data)(views)
    rgb=packed.video.to(dev)
    front=assets.encode_video(rgb,placements=packed.placements,reset_cache=True)
    initial=assets.encode_video(rgb[:,:,:1],placements=packed.placements,reset_cache=True)
    assert front.shape==(1,48,5,8,16) and initial.shape==(1,48,1,8,16)
    return dict(canonical_rgb=list(rgb.shape),joint_encode=list(front.shape),single_frame=list(initial.shape),
                source="recorded Train task 9 demo 10, observations 0..16",
                text_none=bare,blank_shape=list(blank.shape),prompt_shape=list(real.shape),
                blank_negative_equal=torch.equal(blank,negative),blank_prompt_max_abs=float((blank.float()-real.float()).abs().max()))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    vta="OpenWAM-VTA-LIBERO10"
    base=f"/{ORG}/{vta}/resolve/main/"
    path=OUT/"official_vta_config.yaml"
    path.write_text(fetch(base+"resolved_config.yaml").text)
    repos=[x["id"] for x in fetch(f"/api/models?author={ORG}&limit=100").json()]
    releases={}
    for name in (vta,"OpenWAM-Pretraining"):
        releases[name]={x["path"]:x["size"] for x in fetch(f"/api/models/{ORG}/{name}/tree/main").json()}
    refs=fetch(f"/api/models/{ORG}/{vta}/refs").json()
    payload=dict(repos=repos,files=releases,vta_refs=refs,vta_metadata=fetch(base+"release_metadata.json").json(),
                 train=inventory())
    local=ROOT/"ckpt/OpenWAM-IDM-Mixed-CF64k/model_state.pt"
    p=torch.load(local,mmap=True,map_location="meta",weights_only=True)
    weights=p["model_state_dict"] if "model_state_dict" in p else p
    payload["local_weights"]=dict(bytes=local.stat().st_size,tensors=len(weights),
        examples={k:list(v.shape) for k,v in weights.items()
                  if k.endswith(("patch_embedding_mlp.weight","action_expert.action_proj_in.weight","proj_out.weight"))} )
    out=OUT/"inventory.json"
    out.write_text(json.dumps(payload,indent=2)+"\n")
    cfg=load_experiment_config(path)
    payload["frontend"]=frontend(cfg)
    out.write_text(json.dumps(payload,indent=2)+"\n")
    print(payload["train"],payload["frontend"])


if __name__=="__main__":
    main()
