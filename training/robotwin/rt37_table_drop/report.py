"""Check the fixed held-out training-seed matrix and print conditional counts."""

import csv
from itertools import product
from pathlib import Path

from .protocol import TASKS, DEPTHS, EXPERTS, HOLD


def counts():
    with Path(__file__).with_name("cases.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    expected = set(product(TASKS, range(5, 50), DEPTHS, EXPERTS))
    seeds = {}
    controls = {}
    totals = {k: [0, 0, 0, 0, 0] for k in product(TASKS, DEPTHS, EXPERTS)}
    for r in rows:
        t, i, d, v = r["task"], int(r["episode"]), int(r["drop_mm"]), r["expert"]
        expected.remove((t, i, d, v))
        assert seeds.setdefault((t, i), r["seed"]) == r["seed"]
        group = totals[t, d, v]
        group[0] += 1
        assert r["joint_pass"] in ("0", "1") and r["joint_reason"]
        assert (r["joint_reason"] == "pass") == bool(int(r["joint_pass"]))
        if r["joint_pass"] == "0":
            assert all(
                not r[k]
                for k in r
                if k.startswith(("clean_", "limited_", "proposed_", "hold_"))
            )
            continue
        group[1] += 1
        for j, key in enumerate(("clean", "limited", "proposed"), 2):
            a, b, reason = (r[key + "_" + k] for k in ("native", "pass", "reason"))
            assert a in ("0", "1") and b in ("0", "1") and reason
            assert (reason == "pass") == bool(int(b)) and int(b) <= int(a)
            ident = (t, i, 0 if key == "clean" else d, v if key == "proposed" else key)
            assert controls.setdefault(ident, (a, b, reason)) == (a, b, reason)
            group[j] += int(b)
        touch = int(r["hold_finger_steps"])
        assert 0 <= touch <= HOLD and (not touch or r["proposed_pass"] == "0")
    assert not expected and len(controls) == 250
    assert all(len({seeds[t, i] for i in range(5, 50)}) == 45 for t in TASKS)
    return totals


def report():
    print(
        "task  mm  expert  joint/assigned  clean/joint  clipped/joint  proposed/joint"
    )
    for key, (n, passed, *rest) in counts().items():
        print(
            *key, f"{passed}/{n}", *(f"{x}/{passed}" if passed else "-" for x in rest)
        )
