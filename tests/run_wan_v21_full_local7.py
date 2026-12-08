"""Train V2.1 on seven local GPUs with a uniform per-rank batch of 18."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time

import run_wan_v21_full as trainer
from v21_final_sample import Schedule


def local_settings(formal):
    if any(formal[k] != v for k, v in {
        "variant": "v21", "world_size": 8, "per_rank_microbatch": 16,
        "global_batch": 128, "accumulation": 1,
    }.items()):
        raise ValueError("expected the sealed 8 × 16 V2.1 configuration")
    quotas = {name: values.copy() for name, values in formal["quota"].items()}
    for name in ("source", "scheduled_intent", "model_intent", "length"):
        quotas[name][0] -= 2
    return dict(formal, world_size=7, per_rank_microbatch=18, global_batch=126,
                quota=quotas, batch_plan="sealed v2.1 plan minus two 16-step Expert PATH rows")


def repartition(rows, cfg, step):
    candidates = [i for i, row in enumerate(rows)
                  if (row["source"], row["route"], row["length"]) == ("expert", "PATH", 16)]
    dropped = set(random.Random(cfg["seed"] + step).sample(candidates, 2))
    selected = [row for i, row in enumerate(rows) if i not in dropped]
    batch = cfg["per_rank_microbatch"]
    if len(selected) != cfg["global_batch"] or len(selected) != cfg["world_size"] * batch:
        raise ValueError("unexpected local batch size")
    return [dict(row, rank=i // batch) for i, row in enumerate(selected)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("formal_config", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--permit", type=Path, help="if given, wait for this file before update four")
    p.add_argument("--resume", type=Path)
    p.add_argument("--plan-only", type=int, metavar="BATCHES")
    args = p.parse_args()
    formal = json.loads(args.formal_config.read_text())
    index = trainer.verify_index(formal)
    cfg = local_settings(formal)
    sealed_plan = trainer.plan

    def plan(_, schedule, step):
        if args.permit and step == 3:
            deadline = time.monotonic() + 1200
            while not args.permit.exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Local continuation was not released: {args.permit}")
                time.sleep(1)
        return repartition(sealed_plan(formal, schedule, step), cfg, step)

    if args.plan_only is not None:
        if args.permit is not None:
            p.error("--plan-only and --permit are mutually exclusive")
        schedule = Schedule(index)
        for step in range(args.plan_only):
            rows = plan(cfg, schedule, step)
            assert Counter(r["rank"] for r in rows) == dict.fromkeys(range(7), 18)
            for key, values, labels in (
                ("source", cfg["quota"]["source"], ("expert", "cf", "reverse")),
                ("route", cfg["quota"]["model_intent"], ("PATH", "SUBTASK")),
                ("length", cfg["quota"]["length"], (16, 12, 8, 4)),
            ):
                assert Counter(r[key] for r in rows) == dict(zip(labels, values, strict=True))
        print(json.dumps(dict(updates_planned=args.plan_only, quota=cfg["quota"],
                              global_batch=126, per_rank_microbatch=18, world_size=7), indent=2))
    else:
        if args.output is None:
            p.error("--output is required for training")
        trainer.plan = plan
        trainer.run(cfg, index, args.output, cfg["updates"], False, args.resume, 3)


if __name__ == "__main__":
    main()
