"""Compare released CF views at the boundary with native LIBERO camera rows."""

from contextlib import ExitStack
import json
import tarfile

import numpy as np
from libero.libero.envs import OffScreenRenderEnv

from idm_book_sim import ASSETS
from trace_cf_parents import DATA, OUT


def main():
    splits = json.loads((OUT/"split.json").read_text())["splits"]
    ids = set(splits["train"]["samples"])
    tasks = json.loads((DATA/"dataset.json").read_text())["tasks"]
    ctx = list(map(json.loads,(DATA/"contexts.jsonl").read_text().splitlines()))
    samples = list(map(json.loads,(DATA/"samples.jsonl").read_text().splitlines()))
    results = []
    for task in (0,4,9):
        r = next(r for r in samples if r["sample_id"] in ids and r["task_id"]==task)
        c = ctx[r["context_id"]]
        with ExitStack() as stack:
            def read(row):
                archive=stack.enter_context(tarfile.open(DATA/row["shard"],"r:"))
                return stack.enter_context(np.load(archive.extractfile(row["path"]),allow_pickle=False))
            raw, boundary=read(r),read(c)
            path,=(ASSETS/"bddl_files/libero_10").glob("*_"+tasks[task]["prompt"].replace(" ","_")+".bddl")
            env=OffScreenRenderEnv(bddl_file_name=str(path),camera_heights=128,camera_widths=128,
                                   control_freq=20,ignore_done=True)
            try:
                env.reset()
                obs=env.set_init_state(boundary["simulator_state"])
                for key,cam in (("agentview_rgb","agentview_image"),("eye_in_hand_rgb","robot0_eye_in_hand_image")):
                    target=raw["observation.images."+key][0].astype(float)
                    rendered=obs[cam].astype(float)
                    maes={k:float(np.abs(target-im).mean()) for k,im in
                          (("native",rendered),("vertical",rendered[::-1]),("both",rendered[::-1,::-1]),("horizontal",rendered[:,::-1]))}
                    results.append(dict(task=task,sample=r["sample_id"],camera=key,pixel_mae=maes))
            finally:
                env.close()
    (OUT/"cf_camera_rows.json").write_text(json.dumps(results,indent=2)+"\n")
    print([(r["task"],r["camera"],min(r["pixel_mae"],key=r["pixel_mae"].get)) for r in results])


if __name__ == "__main__":
    main()
