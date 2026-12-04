"""Check gate edges and diagnostic-only fallback on the actual v2 held-out reference."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"code/OpenWAM/scripts"))
from finetune_asymmetric_libero_idm_v2 import action_record,validation_entry,final_checkpoint
from libero_opening_validation import assess_opening_panel

base=ROOT/"experiments/idm-asymmetric-r1"
read=lambda p: json.loads(p.read_text())
spec=read(base/"ft_v4/validation_protocol.json")
groups=read(base/"ft_v2/val_1100.json")["groups"]
book_rows=read(base/"zero_diagnosis/panel/results.json")["rows"]
extra=[]
for s in spec["extra"]:
    # Use actual v2 predictions for book windows and always-open synthetic controls
    # for the remaining task starts to isolate the book criterion.
    truth=pred=None
    if s["task"]==9:
        row=next(r for r in book_rows if r["model"]=="v2" and r["episode"]==s["episode"] and r["kind"]==s["cohort"])
        truth,pred=row["truth"],row["prediction"]
    else:
        truth=pred=[-1.]*16
    t=np.zeros((16,7),dtype=np.float32);p=t.copy()
    t[:,6],p[:,6]=truth,pred
    extra.append(action_record(s,p,t))
z=read(base/"ft60/history.json")["validation"][0]["z"]
entry=validation_entry(50,groups,z)
assess_opening_panel(entry,extra,spec["limits"])
assert not entry["eligible"] and entry["opening"]["contact_offsets"]==[3,2,0]
assert entry["selection_guards"]["contact_onsets"] and not entry["selection_guards"]["book_start"]
h=dict(validation=[entry]);final_checkpoint(h,False)
assert h["best_step"]==50 and h["selection_status"].startswith("diagnostic_only")
for row in extra:
    if row["cohort"]=="val_far":
        row.update(first_pred_close=False,false_close_steps=0)
improved=assess_opening_panel(validation_entry(100,groups,z),extra,spec["limits"])
assert improved["eligible"]
h["validation"].append(improved);final_checkpoint(h,False)
assert h["best_step"]==100 and h["selection_status"].startswith("passed")
extra[1]["pred_onset"]=None
missing=assess_opening_panel(validation_entry(150,groups,z),extra,spec["limits"])
assert not missing["eligible"]
print("Passed real-reference timing and independent gate/fallback checks")
