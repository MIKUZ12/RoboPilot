"""Train-only V2.1 startup check on free local H20 ranks of the formal batch."""
import argparse
import json
import os
from pathlib import Path

import run_wan_v21_full as trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--updates", type=int, default=3)
    args = parser.parse_args()
    formal = json.loads(args.config.read_text())
    world = int(os.environ["WORLD_SIZE"])
    if not 2 <= world <= formal["world_size"] or not 1 <= args.updates < min(formal["checkpoint_steps"]):
        raise ValueError("use at least two ranks and a startup-only update budget")
    local = dict(formal, world_size=world,
                 global_batch=world*formal["per_rank_microbatch"]*formal["accumulation"])
    index = trainer.verify_index(formal)
    formal_plan = trainer.plan

    def local_plan(_cfg, schedule, step):
        return [row for row in formal_plan(formal, schedule, step) if row["rank"] < world]

    trainer.plan = local_plan
    trainer.run(local, index, args.output, args.updates, False, None, args.updates)


if __name__ == "__main__":
    main()
