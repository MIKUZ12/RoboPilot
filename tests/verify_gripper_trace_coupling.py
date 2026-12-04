"""Audit same-input cross-checkpoint differences at the first joint attention block."""
from pathlib import Path
import json
import numpy as np
import torch
from eval_asymmetric_idm import TrainedBookPolicy,ROOT,VIEWS
from trace_gripper_signals import array,metrics

def measure(policy,z,state):
    block=policy.model.pipeline.policy_variant.packed_block_stack.packed_blocks[0]
    tensors={}
    def hook(module,args,kw,result):
        if tensors:return
        v,a=kw["token_cache"]
        ids=v.computed_indices
        per=v.token_count//10
        selected=((ids<5*per)&(ids>=per)&(ids%8<4))
        video_mask=kw["video_attention_mask"][0,0].index_select(0,ids[selected])
        avail=video_mask[:,len(ids):].sum(dim=1)
        tensors.update(video_query_input=array(args[0][0,ids[selected]]),action_input=array(args[1][0,a.computed_indices]),
                       video_key=array(v._key),video_value=array(v._value),action_key=array(a._key),action_value=array(a._value),
                       video_output=array(result[0][0,ids[selected]]))
        tensors["num_action_keys_per_video_query"]=array(avail)
        tensors["visible_video_indices"]=array(ids[selected])
    handle=block.register_forward_hook(hook,with_kwargs=True)
    try:
        policy.infer(z,state,"B2-FT",0)
    finally:handle.remove()
    return tensors

def main():
    base=ROOT/"experiments/idm-asymmetric-r1"
    model=TrainedBookPolicy(base/"ft_v2/action_expert_step_1100.pt")
    with np.load(base/"ft_v2/test/probe-gripper/probe_0.npz") as n:
        state=n["state"]
        current={VIEWS[0]:n["current_external"],VIEWS[1]:n["current_wrist"]}
        z=model.encode(current,{VIEWS[0]:n["future_expert"],VIEWS[1]:np.repeat(current[VIEWS[1]][None],16,axis=0)})
    first=measure(model,z,state)
    assert model.model.load_expert(base/"ft_v3/action_expert_step_0450.pt")==450
    model.model.pipeline.eval().requires_grad_(False)
    second=measure(model,z,state)
    d={k:metrics(first[k],second[k]) for k in first}
    d["action_keys_per_query"]=np.unique(first["num_action_keys_per_video_query"]).tolist()
    d["num_video_queries"]=len(first["num_action_keys_per_video_query"])
    (base/"zero_diagnosis/trace/coupling_check.json").write_text(json.dumps(d,indent=1))
    print(d)

if __name__=="__main__":
    torch.set_num_threads(4)
    main()
