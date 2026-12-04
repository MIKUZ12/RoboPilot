"""Compare the new runtime metadata route with the instrumented R1 B2 on Val."""

import json
from types import SimpleNamespace

import numpy as np
import torch

from idm_book_data import Demo, VIEWS, first_close, write_json
from idm_book_policy import FrozenIDM
from smoke_asymmetric_idm import AsymmetricIDM, OUT


def main():
    torch.set_num_threads(4)
    val=json.loads((OUT/"split.json").read_text())["splits"]["val"]["experts"]
    assert [9,14] in val and [9,18] in val
    a,b=Demo(14),Demo(18)
    j=first_close(a.actions)-8
    current=a.current(j)
    future=a.future_views(j)
    donor={**future,VIEWS[1]:b.future_views(first_close(b.actions)-8)[VIEWS[1]]}
    old=FrozenIDM()
    # Feed the exact same runtime and weights through both public inference routes.
    shared=SimpleNamespace(runtime=old.rt,pipeline=old.rt.pipeline,plan=old.plan)
    original,replaced=old.encode(current,future),old.encode(current,donor)
    legacy=old.infer(original,a.proprio[j],"B2")
    new=AsymmetricIDM.infer(shared,original,a.proprio[j])
    swapped=AsymmetricIDM.infer(shared,replaced,a.proprio[j])
    unmasked=old.infer(original,a.proprio[j],"A")
    control=old.infer(replaced,a.proprio[j],"A")
    report=dict(val_demos=[14,18],legacy_vs_current_max=float(abs(legacy-new).max()),
                masked_wrist_swap_max=float(abs(new-swapped).max()),unmasked_wrist_swap_max=float(abs(unmasked-control).max()))
    report["pass"]=bool(report["legacy_vs_current_max"]<1e-6 and
                        report["masked_wrist_swap_max"]<1e-6 and report["unmasked_wrist_swap_max"]>1e-6)
    write_json("infer_parity.json",report,OUT)
    print(report,flush=True)
    assert report["pass"]


if __name__=="__main__":
    main()
