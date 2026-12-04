"""Frozen A with recorded future RGB, using the existing paired Val protocol."""
import json
import sys
from idm_book_data import Demo, ROOT

OUT=ROOT/"experiments/openwam-vta-val"
VAL=(14,22,43)


def check_val(ep):
    split=json.loads((ROOT/"experiments/idm-asymmetric-r1/split.json").read_text())["splits"]["val"]
    assert ep in VAL and [9,ep] in split["experts"]


if __name__=="__main__":
    from idm_book_policy import FrozenIDM
    from idm_book_contact_replay import replay
    from run_idm_book import rollout

    episodes=[int(x) for x in sys.argv[1:]] or list(VAL)
    for ep in episodes:
        check_val(ep)
    policy=FrozenIDM()
    directory=OUT/"gt_A"
    directory.mkdir(exist_ok=True,parents=True)
    for ep in episodes:
        demo=Demo(ep)
        if not (directory/f"sim_{ep}_A.json").exists():
            rollout(policy,demo,"A",1,directory=directory)
        if not (directory/f"contact_{ep}_A.json").exists():
            replay(demo,"A",directory)
