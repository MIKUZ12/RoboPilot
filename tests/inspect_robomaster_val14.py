"""Create a numbered contact sheet and measure early appearance around the book."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


BASE = Path(__file__).resolve().parents[2] / "experiments/idm-asymmetric-r1/val_geometry_generation/robomaster"


def main():
    frames = np.load(BASE / "clean_rgb.npy", allow_pickle=False)
    assert frames.shape == (37, 480, 640, 3)
    sheet = Image.new("RGB", (7*192, 6*160), "white")
    draw = ImageDraw.Draw(sheet)
    for t, rgb in enumerate(frames):
        x, y = (t % 7) * 192, (t // 7) * 160
        sheet.paste(Image.fromarray(rgb).resize((192, 144)), (x, y))
        draw.text((x + 3, y + 145), str(t), fill="black")
    sheet.save(BASE / "all_frames.jpg", quality=93)
    selected = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17)
    details = Image.new("RGB", (4*210, 4*209), "white")
    drawer = ImageDraw.Draw(details)
    for i, t in enumerate(selected):
        x, y = (i % 4)*210, (i // 4)*209
        patch = Image.fromarray(frames[t, 60:380, 280:550])
        patch.thumbnail((210, 187))
        details.paste(patch, (x,y))
        drawer.text((x, y+190), str(t), fill="black")
    details.save(BASE/"landmarks.jpg", quality=95)
    reference = np.asarray(Image.open(BASE / "input/demo14.png").convert("RGB"))
    book = np.load(BASE / "input/demo14_obj_mask.npy").astype(bool)
    y, x = np.where(book)
    gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    threshold = int(np.percentile(gray[book], 90))
    table_patch = np.zeros_like(book)
    table_patch[320:355, 505:548] = True
    baseline = float(np.abs(frames[0].astype("float32")-reference).mean())
    rows = []
    initial_arm_luma = frames[0, :215, 230:490].mean(-1)
    for t, rgb in enumerate(frames):
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        arm_luma = rgb[:215, 230:490].mean(-1)
        rows.append(dict(frame=t, initial_mask_dark_fraction=float((g[book] <= threshold).mean()),
                         new_dark_pixels_in_upper_robot_roi=int(((arm_luma < 45) & (initial_arm_luma > 70)).sum()),
                         table_control_dark_fraction=float((g[table_patch]<=threshold).mean())))
    out = dict(shape=list(frames.shape), original_book_bbox_xyxy=[int(x.min()), int(y.min()), int(x.max()), int(y.max())],
               dark_threshold_u8=threshold, initial_rgb_to_generated_frame0_mae=baseline,
               definition="Appearance persistence within the fixed initial book mask; dark pixels can also be gripper or shadows.",
               rows=rows)
    (BASE/"appearance_measurements.json").write_text(json.dumps(out,indent=2)+"\n")
    landmarks = dict(
        visual_observations="Human inspection of full sequence and magnified book region, single RGB sample.",
        appearance="White Panda remains visible above the caddy while a separate dark mechanism with a different outline and cable enters from above. No model identity established.",
        approach_visible_frame=3, apparent_first_tip_book_overlap_frames=[7,8],
        visible_book_upward_motion_frames=[15,16],
        physical_contact_verified=False, physical_2cm_height_verified=False,
        persistence="Book remains at original location before approach and apparent contact; it later becomes a blurred narrow stripe among the fingers. A dark rectangle with a red edge appears in the caddy around frame 29.",
        expert_obs=dict(approach_1cm=13, first_pad_contact=64, first_lift_2cm=74),
        heuristic_mapping=dict(gen_frames=[3,8,16],expert_obs=[13,64,74],
                               controls_per_frame=1735/329,
                               per_event_ratio=[13/3,64/8,74/16],
                               method="Origin-constrained least squares on three visible events; approach/collision/lift in RGB are proxies for the expert's physical thresholds."))
    (BASE/"visual_landmarks.json").write_text(json.dumps(landmarks,indent=2)+"\n")


if __name__ == "__main__":
    main()
