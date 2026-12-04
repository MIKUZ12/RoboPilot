# Wan-RoboMaster

Wan-RoboMaster uses arm and object masks and a timed 2D trajectory to condition a robot-video-pretrained Wan model. A separate frozen OpenWAM inverse dynamics model decodes the predicted external and wrist video latents into actions for LIBERO.

## Experiment entry points

| Component | Source |
| --- | --- |
| Canonical CF replay and synchronized geometry | [Fork reconstruction](tests/build_wan_robomaster_canonical.py), [geometry and masks](tests/wan_robomaster_geometry.py), [expert preparation](tests/prepare_wan_robomaster_expert.py) |
| Window sampling and motion injection | [V0 dataset](tests/wan_robomaster_v0_data.py), [15-layer spatial injector](tests/wan_robomaster_spatial.py) |
| V0 training | [FM trainer](tests/train_wan_robomaster_v0_fm.py), [launch script](tests/run_wan_robomaster_v0_fm.sh) |
| V0.5 post-training | [Trainer](tests/train_wan_robomaster_v05.py), [launch script](tests/run_wan_robomaster_v05.sh) |
| Locked Val and fixed-time evaluation | [Benchmark construction](tests/lock_wan_robomaster_v0_val.py), [rollout and metrics](tests/eval_wan_robomaster_v0_closed.py), [V0.5 evaluation](tests/eval_wan_robomaster_v05.py) |
| Oracle scheduling and 16-step execution | [Scheduler and physical evidence](tests/v05_oracle_trajectory_scheduler.py), [evaluation](tests/eval_v05_oracle_scheduler.py) |
| 8-step execution and paired reporting | [Partial-commit check](tests/diagnose_v05_rh8.py), [rollout](tests/rollout_v05_rh8.py), [parallel runner](tests/run_v05_rh8_parallel.sh), [paired metrics](tests/report_v05_rh8.py) |
| Earlier experiments | [Asymmetric IDM audit](tests/audit_asymmetric_idm_v1.py), [trajectory-token experiments](tests/train_vta_tracks.py), [B1 curriculum](tests/b1_stage2.py) |
| Storage operations | [Watchdog](watchdog/README.md) |

The existing entry points stay together under `tests/`. The experiment scripts import siblings there and the sealed Val evaluator verifies specific source files by path and content. Several scripts reference original on-cluster paths, environment settings and experiment manifests.

## Workspace and upstream code

The original layout places this repository at `<project>/code`, with `envs/openwam-libero`, `dataset`, `ckpt` and `experiments` alongside it. [run_vta_tracks.sh](tests/run_vta_tracks.sh) invokes the project environment and supplies the OpenWAM and LIBERO import paths. Archived checkpoints, recorded conditions, and runtime manifests are external experiment artifacts.

The [upstream lock](upstream/revisions.lock) lists each checkout as directory, full commit ID and repository URL. Wan-RoboMaster uses OpenWAM and LIBERO. The other entries record the baselines and reference implementations in this workspace. For a fresh checkout, restore each dependency at its listed revision before applying its [local patch](upstream/patches). For example, run the following from the root of a **fresh** code checkout to restore OpenWAM and LIBERO:

```bash
set -e
while read -r name rev url; do
  case "$name" in OpenWAM|LIBERO) ;; *) continue ;; esac
  git clone --no-checkout "$url" "$name"
  git -C "$name" checkout --detach "$rev"
  patch_file="$PWD/upstream/patches/$name.patch"
  if test -f "$patch_file"; then
    git -C "$name" apply --check "$patch_file"
    git -C "$name" apply "$patch_file"
  fi
done < upstream/revisions.lock
```

OpenWAM Team, Stanford Vision and Learning Lab (SVL), Stanford University. OpenWAM, version 0.2.0, 2026. [Upstream](https://github.com/OpenWAM/OpenWAM) · [OpenWAM attribution](upstream/notices/OpenWAM/NOTICE) · [PrismWAM license](upstream/notices/PrismWAM/LICENSE).
