"""Run upstream RoboMaster once and retain its unannotated RGB frames and timings."""
import json
import os
from pathlib import Path
import runpy
import sys
import time

started = time.monotonic()
import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "code/RoboMaster"
OUT = ROOT / "experiments/idm-asymmetric-r1/val_geometry_generation/robomaster"
INPUT = OUT / "input"
sys.path.insert(0, str(REPO))
os.chdir(REPO)
import utils
from robomaster.pipeline.pipeline_cogvideox_inpaint import CogVideoX_Fun_Pipeline_Inpaint


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    INPUT.mkdir(exist_ok=True)
    torch.manual_seed(173)
    torch.cuda.manual_seed_all(173)
    torch.cuda.reset_peak_memory_stats()
    stats = dict(seed=173, device=torch.cuda.get_device_name(0), torch=torch.__version__,
                 steps=50, frames=37, guidance=6, scheduler="DDIM_Origin",
                 source="RoboMaster/inference_inthewild.py", native_fps=12)
    native_call = CogVideoX_Fun_Pipeline_Inpaint.__call__
    native_save = utils.save_images2video
    native_list = os.listdir

    def wait_input(dirname):
        if str(dirname) == str(INPUT):
            required = ["demo14" + s for s in (".png", ".txt", "_obj.npy", "_robot.npy", "_obj_mask.npy", "_transit.npy", "_seed.txt")]
            since = time.monotonic()
            while not all((INPUT / name).is_file() for name in required):
                if time.monotonic() - since > 600:
                    raise TimeoutError("Missing Val demo14 input conditions")
                time.sleep(.25)
            stats["waiting_for_inputs_s"] = time.monotonic() - since
            return ["demo14.png"]
        return native_list(dirname)

    def timed_call(self, *args, **kwargs):
        torch.cuda.synchronize()
        begin = time.monotonic()
        stats["load_and_condition_s"] = begin - started
        print("NATIVE_PIPELINE_BEGIN", stats, flush=True)
        sample = native_call(self, *args, **kwargs)
        torch.cuda.synchronize()
        stats["pipeline_s"] = time.monotonic() - begin
        return sample

    def save_rgb(frames, video_name, fps):
        if str(video_name).endswith("_track"):
            return
        assert frames.dtype == np.uint8 and frames.shape[0] == 37 and frames.shape[-1] == 3
        np.save(OUT / "clean_rgb.npy", frames, allow_pickle=False)
        native_save(frames, str(OUT / "clean"), fps)
        chosen = (0, 6, 12, 18, 24, 30, 36)
        sheet = Image.new("RGB", (4 * 320, 2 * 264), "white")
        draw = ImageDraw.Draw(sheet)
        for i, frame in enumerate(chosen):
            x, y = (i % 4) * 320, (i // 4) * 264
            pic = Image.fromarray(frames[frame])
            pic.thumbnail((320, 240))
            sheet.paste(pic, (x, y))
            draw.text((x + 5, y + 243), f"Frame {frame}", fill="black")
        sheet.save(OUT / "keyframes.png")
        stats["rgb_shape"] = list(frames.shape)

    os.listdir = wait_input
    utils.save_images2video = save_rgb
    CogVideoX_Fun_Pipeline_Inpaint.__call__ = timed_call
    sys.argv = [str(REPO/"inference_inthewild.py"), "--input_path", str(INPUT),
                "--output_path", str(OUT), "--model_path", str(ROOT/"ckpt/ckpts/CogVideoX-Fun-V1.5-5b-InP"),
                "--transformer_path", str(ROOT/"ckpt/ckpts/RoboMaster")]
    runpy.run_path(sys.argv[0], run_name="__main__")
    torch.cuda.synchronize()
    stats.update(total_s=time.monotonic()-started, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                 peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    (OUT/"generation.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("GENERATION_DONE", stats, flush=True)


if __name__ == "__main__":
    main()
