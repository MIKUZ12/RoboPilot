"""Aggregate paired episodes, with one vote per demonstration."""

import csv
import json
from statistics import mean

import numpy as np

from idm_book_data import OUT, write_json


def read(name):
    return json.loads((OUT / name).read_text())


def plot_physics():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"expert": "#555555", "A": "#226943", "B1": "#c25620", "B2": "#3665a4"}
    fig, axes = plt.subplots(2, 4, sharey="row", figsize=(12.5, 5.1), constrained_layout=True)
    for demo in range(4):
        axes[0, demo].set_title(f"Demo {demo}")
        for arm, color in colors.items():
            trace = read(f"sim_{demo}_{arm}.json")["physical_trace"]
            time = (np.arange(len(trace)) + 1) / 20
            for row, field, scale in ((0, "width_m", 1000), (1, "lift_m", 100)):
                ax = axes[row, demo]
                ax.plot(time, [r[field] * scale for r in trace], label=arm, color=color,
                        ls="--" if arm == "expert" else "-", lw=1.25, alpha=.88)
                ax.grid(axis="y", alpha=.2)
        axes[1, demo].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Finger separation (mm)")
    axes[1, 0].set_ylabel("Book height change (cm)")
    axes[0, 0].legend(fontsize=8, ncol=2, loc="lower left")
    fig.savefig(OUT / "book_trajectories.png", dpi=165)
    plt.close(fig)


def run():
    rows = []
    for demo in range(4):
        offline = read(f"offline_{demo}.json")
        initial = None
        for arm in ("expert", "A", "B1", "B2"):
            sim = read(f"sim_{demo}_{arm}.json")
            state = np.array(sim["initial_state"])
            if initial is None:
                initial = state
            else:
                np.testing.assert_array_equal(state, initial)
            summary = sim["summary"]
            native = read(f"contact_{demo}_{arm}.json")
            rows.append(dict(demo=demo, arm=arm, **offline.get(arm, {}), steps=sim["steps"],
                             observed_close=summary["first_physical_close"], first_bilateral=native["first_bilateral"],
                             collision=native["collision"], collision_ticks=native["collision_ticks"],
                             peak_obstacle_n=native["peak_obstacle_n"], peak_pair=native["peak_pair"],
                             lifted=summary["lifted"], grasped=native["grasped"],
                             max_lift_m=summary["max_lift_m"], task_success=summary["task_success"]))
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / "paired.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    aggregate = {}
    for arm in ("expert", "A", "B1", "B2"):
        rs = [r for r in rows if r["arm"] == arm]
        result = dict(n=len(rs), observed_close=[r["observed_close"] for r in rs],
                      first_bilateral=[r["first_bilateral"] for r in rs],
                      lifted=sum(r["lifted"] for r in rs), grasped=sum(r["grasped"] for r in rs),
                      success=sum(r["task_success"] for r in rs), collisions=sum(r["collision"] for r in rs),
                      max_obstacle_n=max(r["peak_obstacle_n"] for r in rs))
        if arm != "expert":
            err = [r["close_error"] for r in rs if r["close_error"] is not None]
            result.update(direction=mean(r["approach_cosine"] for r in rs),
                          z_mae=mean(r["approach_z_mae"] for r in rs),
                          close_signed=mean(err) if err else None, close_abs=mean(map(abs, err)) if err else None,
                          close_events=len(err), close_errors=[r["close_error"] for r in rs])
        aggregate[arm] = result
    write_json("summary.json", aggregate)
    plot_physics()
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    run()
