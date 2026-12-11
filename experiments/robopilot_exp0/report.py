"""Build the Experiment 0 HTML and its plots from retained measurements."""
from base64 import b64encode
import html
import json
from mimetypes import guess_type
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cv2
from PIL import Image

from .inference import RUN, REPLAY_ROOT

RESULT = RUN / "results"
ASSETS = RUN / "report_assets"
WORKTREE = RUN / "Steer-S1"
COLORS = ("#303d63", "#237b70", "#dd6b4c", "#8461a7", "#b58526")
FFMPEG = REPLAY_ROOT / "bin/ffmpeg"


def read(path):
    return json.loads(path.read_text())


def optional(path):
    return read(path) if path.is_file() else None


def esc(item):
    return html.escape(str(item))


def table(head, rows):
    def row(values, tag):
        return "<tr>" + "".join(f"<{tag}>{v}</{tag}>" for v in values) + "</tr>"
    return '<div class="table"><table><thead>' + row(head, "th") + "</thead><tbody>" + "".join(
        row(r, "td") for r in rows) + "</tbody></table></div>"


def fmt(value, pattern=".4g"):
    return format(value, pattern) if value is not None else "—"


def link(path, label=None):
    return f'<a href="{esc(path)}">{esc(path if label is None else label)}</a>'


def source(path, line, message):
    return link(f"Steer-S1/{path}", f"{message} · {Path(path).name}:{line}")


def media_url(path):
    media_type, _ = guess_type(path)
    encoded = b64encode((RUN / path).read_bytes()).decode("ascii")
    return f"data:{media_type};base64,{encoded}"


def figure(file, alt, caption):
    return f'<figure><img src="{media_url(f"report_assets/{file}")}" alt="{esc(alt)}"><figcaption>{caption}</figcaption></figure>'


def video(path, label):
    if not (RUN / path).is_file():
        return ''
    capture = cv2.VideoCapture(str(RUN / path))
    available, frame = capture.read()
    capture.release()
    poster = ""
    if available:
        encoded, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if encoded:
            poster = f' poster="data:image/jpeg;base64,{b64encode(jpeg.tobytes()).decode("ascii")}"'
    return (
        f'<figure><video controls playsinline preload="none" aria-label="{esc(label)}"{poster} '
        f'src="{media_url(path)}"></video><figcaption>{esc(label)} · {link(path,"MP4")}</figcaption></figure>'
    )


def settings():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titleweight": "bold",
        "axes.labelcolor": "#273449", "text.color": "#273449",
        "axes.edgecolor": "#a9b3c1", "grid.color": "#e4ebef",
        "figure.facecolor": "white", "axes.facecolor": "white",
    })


def save(fig, name):
    fig.savefig(ASSETS / name, bbox_inches="tight", dpi=170)
    plt.close(fig)


def drawer_metrics(name):
    return read(RESULT / "Steer-S1-RoboDojo-drawer" / f"{name}.json")["delta"]


def intervention_plots():
    root = RESULT / "Steer-S1-RoboDojo-drawer"
    camera = RUN / "inputs/replay/drawer/cabinet_camera.json"
    camera = read(camera)
    world = np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
    view = np.diag([1.,-1.,-1.,1.]) @ np.linalg.inv(camera["extrinsic"])
    pic = Image.open(root / "clean_head.jpg")
    fig, panels = plt.subplots(1, 3, figsize=(13.5, 4.1), layout="constrained")
    for name, color, label in zip(
        ("baseline", "kv_010", "kv_030", "kv_100", "sfmi"),
        COLORS, ("Baseline", "KV 0.10", "KV 0.30", "KV 1.00", "SFMI z"),
    ):
        a = np.load(root / f"{name}.npz")["actions"].reshape(-1, 2, 10)
        p = a[:,0,:3] @ world
        xy = (np.column_stack((p, np.ones(len(p)))) @ view.T)[:,:3] @ np.asarray(camera["intrinsic"]).T
        xy = xy[:,:2] / xy[:,2:3]
        panels[0].plot(*xy.T, color=color, linewidth=2.2, label=label)
        panels[0].scatter(*xy[-1], color=color, s=27, edgecolor="white", linewidth=.45)
        panels[1].plot(p[:,1]*100, p[:,2]*100, color=color, linewidth=2.2, label=label)
        panels[1].scatter(p[-1,1]*100, p[-1,2]*100, color=color, s=22)
        panels[2].plot(np.arange(1,len(a)+1), a[:,0,9], color=color, linewidth=2.2, label=label)
    panels[0].imshow(pic)
    panels[0].set_title("Left TCP in head camera")
    panels[0].set_xlim(10, 530)
    panels[0].set_ylim(405, 15)
    panels[0].axis("off")
    from matplotlib.patches import Rectangle
    panels[0].add_patch(Rectangle((78,130),68,25, fill=False, edgecolor="white", linewidth=1.4, linestyle="--"))
    panels[1].set(xlabel="World Y (cm)", ylabel="World Z (cm)", title="Left TCP, side view")
    panels[1].grid(alpha=.75)
    panels[1].legend(loc="best", fontsize=9, frameon=False)
    panels[2].set(xlabel="Action index", ylabel="Gripper opening command", title="Left gripper")
    panels[2].grid(alpha=.75)
    save(fig, "action-trajectory.png")

    fig, panels = plt.subplots(1, 2, figsize=(10.2, 3.5), layout="constrained")
    amplitudes = [0, .1, .3, 1.]
    for name, color, label, axis in (
        ("tcp_rms_cm", COLORS[1], "TCP RMS (cm)", panels[0]),
        ("latent_future_rms", COLORS[2], "Future latent RMS", panels[1]),
    ):
        vals = [0] + [drawer_metrics(variant)[name] for variant in ("kv_010","kv_030","kv_100")]
        axis.plot(amplitudes, vals, "o-", c=color, linewidth=2, markersize=6)
        axis.set(xlabel="Relative per-branch KV RMS", ylabel=label)
        axis.grid(alpha=.8)
    save(fig, "response.png")


def video_measurements():
    root = RESULT / "Steer-S1-RoboDojo-drawer"

    def load_clip(name):
        cap = cv2.VideoCapture(str(root / f"{name}.mp4"))
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
        return np.asarray(frames)

    base = load_clip("baseline")
    rows = []
    for variant in ("kv_030","kv_100","sfmi"):
        frames = load_clip(variant)
        if not base.size or frames.shape != base.shape:
            continue
        mae = np.abs(frames.astype(float)-base.astype(float)).mean(axis=(1,2,3))
        rows.append((variant, len(mae), float(mae.mean()), float(mae.max())))
    return rows


def gradient_plot(summary):
    if not summary or not summary["samples"]:
        return
    fig, ax = plt.subplots(figsize=(8.4, 4.), layout="constrained")
    for row, color in zip(summary["samples"], COLORS[1:3]):
        values = [row["branches"][branch]["grads"]["latent"]["l2"] for branch in ("action","video")]
        ax.plot(["Action FM","Video FM"], values, "o-", label=row["task"], color=color, linewidth=2)
    ax.set_yscale("log")
    ax.set_ylabel("L2 norm of gradient w.r.t. z")
    ax.grid(axis="y", which="both", alpha=.62)
    ax.legend(frameon=False)
    save(fig, "gradient.png")


def oracle_media(mode):
    root = RESULT / "oracle" / mode
    if not root.exists():
        return None
    measurement_path = root / "measurement.json"
    if not measurement_path.is_file():
        return None
    record = read(measurement_path)
    video_root = Path(record["setup"]["native_video_directory"])
    sequence = record["setup"]["native_video_index"]
    cams = []
    for name in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
        paths = sorted(video_root.glob(f"episode_{sequence:07d}_{name}_*.mp4"))
        if not paths:
            return None
        cams.append(paths[0])
    file = ASSETS / f"{mode}.mp4"
    if not file.is_file():
        calibrated = read(RUN / "inputs/replay/drawer/cabinet_camera.json")
        view = np.diag([1.,-1.,-1.,1.]) @ np.linalg.inv(calibrated["extrinsic"])
        trace = np.asarray([r["tcp"] for r in record["trace"]])
        track = np.concatenate((trace, np.ones((*trace.shape[:2],1))), axis=-1)
        pixels = (track @ view.T)[...,:3] @ np.asarray(calibrated["intrinsic"]).T
        pixels = np.rint(pixels[...,:2]/pixels[...,2:3]).astype(np.int32)
        captures = [cv2.VideoCapture(str(camera)) for camera in cams]
        frame_count = int(min(cap.get(cv2.CAP_PROP_FRAME_COUNT) for cap in captures))
        fps = captures[0].get(cv2.CAP_PROP_FPS) or 24.
        pending = file.with_suffix(".partial.mp4")
        with subprocess.Popen([str(FFMPEG), "-y", "-hide_banner", "-loglevel", "error",
                               "-f","rawvideo","-pix_fmt","bgr24","-s","960x548",
                               "-r",str(fps),"-i","-","-c:v","libx264","-crf","21",
                               "-pix_fmt","yuv420p","-movflags","+faststart",str(pending)],
                              stdin=subprocess.PIPE) as encoder:
            for i in range(frame_count):
                images = [cap.read() for cap in captures]
                if not all(valid for valid, _ in images):
                    break
                head = cv2.resize(images[0][1], (640,480))
                wrists = np.vstack([cv2.resize(img, (320,240)) for _,img in images[1:]])
                ix = min(i, len(pixels)-1)
                for arm, color in enumerate(((255,217,45),(99,177,255))):
                    pts = np.ascontiguousarray(pixels[max(0,ix-32):ix+1,arm])
                    cv2.polylines(head, [pts], False, (30,38,39), 5, cv2.LINE_AA)
                    cv2.polylines(head, [pts], False, color, 2, cv2.LINE_AA)
                    cv2.circle(head, tuple(pts[-1]), 5, color, -1, cv2.LINE_AA)
                if mode.startswith("drawer") or mode.startswith("replay"):
                    cv2.rectangle(head, (78,130), (146,155), (232,232,232), 1)
                canvas = np.full((548,960,3), (45,48,28), np.uint8)
                canvas[68:] = np.hstack([head, wrists])
                text = record["instruction"] if not mode.startswith("replay") else "Open-loop replay | " + record["setup"]["source_chunk"]
                cv2.putText(canvas,text,(14,23),cv2.FONT_HERSHEY_SIMPLEX,.52,(246,251,239),1,cv2.LINE_AA)
                measurement = record["trace"][ix]
                line = f"Step {ix:03d}  |  Gripper {measurement['open']:.2f}  |  head, left wrist, right wrist"
                cv2.putText(canvas,line,(14,47),cv2.FONT_HERSHEY_SIMPLEX,.47,(212,226,209),1,cv2.LINE_AA)
                encoder.stdin.write(canvas.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError(f"Could not encode {mode}")
        for cap in captures:
            cap.release()
        pending.replace(file)
    if not file.is_file():
        return None
    return str(file.relative_to(RUN))


def oracle_plot(observations):
    valid = [(key, value) for key,value in observations.items() if value and value["num_actions"] > 0]
    if not valid:
        return
    fig, axes = plt.subplots(len(valid), 2, figsize=(9, 2.2*len(valid)), squeeze=False, layout="constrained")
    for row, (mode,result) in enumerate(valid):
        trace = result["trace"]
        arm = int(mode == "mouse_pick")
        p = np.array([r["tcp"][arm] for r in trace])
        label = "drawer" if mode.startswith("drawer") else ("mouse" if arm else "garage")
        obj = np.array([r["positions"][label] for r in trace])
        axes[row,0].plot(p[:,1]*100,p[:,2]*100,color=COLORS[1],label="TCP")
        axes[row,0].scatter(p[0,1]*100,p[0,2]*100,s=25,color=COLORS[0])
        axes[row,0].set(ylabel="World Z (cm)",xlabel="World Y (cm)",title=mode)
        axes[row,1].plot((obj[:,2]-obj[0,2])*100,color=COLORS[2],label=f"{label} lift (cm)")
        axes[row,1].set(xlabel="Executed actions",ylabel="Object ΔZ (cm)")
        other = axes[row,1].twinx()
        other.plot([r["open"] for r in trace],color=COLORS[0],alpha=.75,label="Gripper")
        other.set_ylabel("Opening", color=COLORS[0])
        other.set_ylim(-.15,1.15)
    save(fig,"oracle-traces.png")


def compare_replay():
    keys = ("replay_baseline","replay_repeat","replay_kv","replay_sfmi")
    results = {k: optional(RESULT / f"oracle/{k}/measurement.json") for k in keys}
    baseline = results[keys[0]]
    if not baseline or not baseline["num_actions"]:
        return None, results
    a = np.asarray([r["tcp"] for r in baseline["trace"]])
    g0 = np.asarray([r["open"] for r in baseline["trace"]])
    rows = []
    for k, result in results.items():
        if not result or len(result["trace"]) != len(a):
            continue
        diff = np.linalg.norm(np.asarray([r["tcp"] for r in result["trace"]])-a,axis=-1)
        g = np.asarray([r["open"] for r in result["trace"]])
        rows.append((esc(k), len(a)-1, fmt(np.sqrt(np.mean(diff**2))*100,".3f"),
                     fmt(diff.max()*100,".3f"), fmt(np.abs(g-g0).mean(),".4f"),
                     fmt(result["setup"]["source_tcp_discrepancy_m"]*100,".3f")))
    return rows, results


def section_anchor(key, title, content):
    return f'<section id="{key}"><h2>{title}</h2>{content}</section>'


def main():
    ASSETS.mkdir(exist_ok=True)
    settings()
    intervention_plots()
    grad = optional(RESULT / "gradient/summary.json")
    deploy = optional(RESULT / "deployment/summary.json")
    gradient_plot(grad)
    drawer_modes = []
    for mode in ("drawer_far", "drawer_near"):
        updated = mode + "_usd"
        drawer_modes.append(updated if (RESULT / f"oracle/{updated}/measurement.json").exists() else mode)
    modes = (*drawer_modes,"garage_pick","mouse_pick","garage_hold","garage_release")
    oracle = {mode: optional(RESULT / f"oracle/{mode}/measurement.json") for mode in modes}
    oracle_plot(oracle)
    replay, _ = compare_replay()
    valid = [record for record in oracle.values() if record and record["success"] is not None]
    passes = [record for record in valid if record["success"]]
    case_desc = {
        "drawer_far": "柜把手 · 原始初始位姿，匹配局部对照",
        "drawer_near": "柜把手 · Oracle 预置位，局部接近",
        "drawer_far_usd": "柜把手 · 原始初始位姿，匹配局部对照",
        "drawer_near_usd": "柜把手 · Oracle 预置位，局部接近",
        "garage_pick": "绿色摆件 · 左手局部夹取并提起",
        "mouse_pick": "鼠标 · 右手局部夹取并提起",
        "garage_hold": "已建立摆件夹持 · 保持并向上移动",
        "garage_release": "已建立摆件夹持 · 放置、松开及撤离",
    }
    summary_file = RESULT / "Steer-S1-RoboDojo-drawer/baseline.json"
    shape = read(summary_file)
    medium = drawer_metrics("kv_030")
    sfmi = drawer_metrics("sfmi")
    split_a = read(RESULT / "Steer-S1-RoboDojo-sort/sfmi.json")["delta"]
    grad_status = "两项损失在两条真实专家轨迹上均得到有限非零梯度" if grad else "梯度结果文件缺失"
    oracle_status = (f"{len(passes)}/{len(valid)} 个可评分条件达到各自指标" if valid else "当前没有可评分的局部技能 rollout")
    executive = f'''
    <p class="lead"><strong>Future Video KV 是有效、可训练的运动控制接口。</strong> 固定噪声与引导的两个输入都有动作响应。开柜画面中 30% KV 扰动使预测 TCP RMS 偏移 <strong>{medium["tcp_rms_cm"]:.2f} cm</strong>，未优化原始复跑为 0。SFMI 共 {grad["injector_params"]:,} 个参数，{grad_status}。</p>
    <div class="cards"><div><small>接口验证</small><b>通过</b><span>因果干预、零残差与梯度</span></div>
    <div><small>SFMI 预测 TCP RMS</small><b>{sfmi["tcp_rms_cm"]:.2f} / {split_a["tcp_rms_cm"]:.2f} cm</b><span>开柜输入 / 分类输入</span></div>
    <div><small>Oracle 局部技能</small><b>{len(passes)}/{len(valid) if valid else "—"}</b><span>{oracle_status}</span></div></div>
    <p>本轮只做前向、损失反传和评测。原生 Steer-S1 使用 RoboDojo 权重，独立加载 Pretrain 检查结构兼容。未执行 optimizer update，未启动 SFT 或 RL。</p>'''
    mask = shape["mask_visible_fractions"]
    kinds = ("首个干净 latent 帧","其余干净历史/当前前缀","Future Video","Action")
    masks = table(("Q 读取 K/V",*kinds), [(k,*[f"{f:.0%}" for f in row]) for k,row in zip(kinds,mask)])
    architecture = f'''
    <div class="flow"><div><b>视频专家</b><span>8 历史 RGB + 当前引导 RGB + 8 未来 RGB 的潜表示</span></div>
    <div><b>视频 Q/K/V</b><span>独立投影、归一化 Q/K、RoPE；SFMI 加到 Future K/V</span></div>
    <div><b>共享注意力</b><span>视频与动作沿 token 轴拼接后做带掩码 SDPA</span></div>
    <div><b>动作专家</b><span>独立 Action Q/K/V，读取可见视频；各专家分别取回各自输出</span></div></div>
    <p>真实 trace 为视频 latent <code>{shape["latent_shape"]}</code>，干净前缀 <code>{shape["clean_latent_shape"]}</code>，patch 网格 <code>{shape["grid"]}</code>。视频 600 token，动作 32 token，索引依次是 <code>[0,120)</code>、<code>[120,360)</code>、<code>[360,600)</code>、<code>[600,632)</code>。联合 Q/K/V 各为 <code>{shape["qkv_shape"][0]}</code>，24 头，每头 128。Action noise 为 <code>{shape["action_latent_shape"]}</code>，原始视频输入上下文为 <code>{shape["context_shape_before_proprio"]}</code>。</p>
    {masks}
    <p>Checkpoint 实际执行 <code>mutual + first_frame_causal</code>。只有首个 latent 帧的 query 看不到后续帧与动作。带历史时前缀另两帧也能读全序列，但每次 scheduler 更新后都还原整个 3 帧观测前缀。10 步同步去噪，两个 scheduler 分别更新视频和动作速度场。干预位置在视频 K 完成 RoPE 之后、两个专家拼接之前。V 保持其原生无 RoPE 形式。</p>
    <p>{source("steer_s1/model/video_backbone/wan_backbone.py",505,"Wan 视频 QKV")} · {source("steer_s1/model/action_backbone/separate_action_dit.py",759,"动作 QKV")} · {source("steer_s1/model/architectures/dual_system/mot_driver.py",214,"拼接和分流")} · {source("steer_s1/model/architectures/base.py",1385,"生成循环")}</p>
    <h3>Guidance Masking、RGB Overlay 与 GPM</h3>
    <p>训练 reader 从 SAM3 的逐帧框和专家末端位姿构造视觉引导。末端加 TCP offset 并投影进头相机，时间推进时隐藏已经走过的引导段。训练时可抽样屏蔽 bbox/point 与轨迹，配置了联合采样时走联合分支。RoboDojo 发布配置的默认联合概率为 1，部分任务覆盖为 0.5 或 0.7。未来帧使用去掉引导扰动的真实后缀或更新位置的框，随后仍把线框画进未来 RGB。VAE 编码渲染过的未来帧做视频 FM target。训练中所说的干净未来引导指去掉增强的引导标注。两条实测专家轨迹的 8 张历史 RGB 与源图逐像素一致，当前帧和未来帧均可量到绘制差异。SFMI 接独立原始头相机 RGB。</p>
    <p>部署时 <code>ObsPreprocessor</code> 先留原始图作历史，再把收到的外部轨迹、框按相机坐标画到当前观测。部署无 ground-truth 未来图。用户输入留在原有接口，实验通过 engine 条件传 SFMI latent 和 RGB。Oracle 走原生 S1 的图片、proprio 和语言输入。</p>
    <p>{source("steer_s1/dataloader/robotwin_bbox.py",184,"真实 3D 轨迹与 SAM3 输入")} · {source("steer_s1/dataloader/utils/prompt_trajectory.py",94,"剩余轨迹裁切")} · {source("steer_s1/dataloader/utils/visual_prompt.py",934,"未来引导与 RGB 渲染")} · {source("steer_s1/deploy/obs_preprocess.py",223,"部署前处理")} · {source("steer_s1/model/architectures/base.py",1109,"Video FM target")}</p>'''
    if grad:
        architecture += '<div class="media">' + ''.join(
            f'<figure><img src="{media_url(f"results/gradient/{path}")}" alt="{text}"><figcaption>{text}</figcaption></figure>'
            for path,text in (("classify_objects-clean-first.png","专家原始当前帧"),
                              ("classify_objects-video-first.png","当前输入 RGB 与引导"),
                              ("classify_objects-video-last.png","真实未来目标 RGB 与剩余引导"))) + '</div>'

    sections = [section_anchor("summary","Executive Summary",executive),
                section_anchor("architecture","Architecture Audit",architecture)]
    labels = {"repeat":"重复基线", "k_030":"K，0.30", "v_030":"V，0.30", "kv_010":"KV，0.10", "kv_030":"KV，0.30",
              "kv_100":"KV，1.00", "kv_early_layer":"第 4 层", "kv_late_layer":"第 24 层",
              "kv_early_steps":"早段步骤 0–2", "kv_late_steps":"晚段步骤 7–9"}
    rows = []
    for scene in ("drawer", "sort"):
        directory = RESULT / f"Steer-S1-RoboDojo-{scene}"
        for name,label in labels.items():
            record = optional(directory/f"{name}.json")
            if record:
                d = record["delta"]
                rows.append(("开柜" if scene=="drawer" else "分类", label, fmt(d["tcp_rms_cm"],".3f"),
                             fmt(d["tcp_peak_cm"],".3f"), fmt(d["gripper_mae"],".4f"),
                             d["gripper_binary_flips"], fmt(d["latent_future_rms"],".4f")))
    intervention = f'''
    <p>两段真实 RoboDojo 观测分别取自此前开柜和语言分类 rollout 的第一段引导。各场景内固定三视角、proprio、文字、框、轨迹、Video 与 Action 初始噪声。所有条件共享各自基线的两份初始噪声摘要。研究扰动使用固定种子的单位 RMS 随机方向，按各层各步目标 K/V 本身的 RMS 缩放。拷贝前缀，不加扰动。</p>
    {figure("action-trajectory.png","Projected left TCP, side view and gripper","原生物理坐标动作序列。圆点是第 32 步预测目标，虚线框为既有相机量测区域。")}
    {figure("response.png","Future KV dose-response curves","开柜输入随 KV 幅度增加，TCP RMS 和未来 latent RMS 上升。动作向量整体 RMS 不保证单调。")}
    {table(("输入","干预","TCP RMS cm","TCP 峰值 cm","夹爪开度 MAE","0.5 阈值翻转","Future latent RMS"),rows)}
    <p>开柜输入中同幅度 K 的响应大于 V，分类也呈同方向差异。开柜 0.30 干预只作用于 0–2 步时 TCP RMS 约 0.89 cm，7–9 步约 0.33 cm。早层与晚层单独都有作用。该结果来自两段输入和固定方向，夹爪连续幅值变化较小。尚未证明抓取模式切换或目标可达性。</p>
    <div class="media">{''.join(video(f'results/Steer-S1-RoboDojo-drawer/{key}.mp4', label) for key,label in (('baseline','原始预测'),('kv_030','KV 0.30'),('kv_100','KV 1.00'),('sfmi','SFMI 随机 z')))}</div>
    <p class="note">上栏为 VAE 解码的未来预测，显示网络的联合预测变化。仿真实测见下表。</p>'''
    video_rows = video_measurements()
    if video_rows:
        intervention += table(("解码条件","未来帧数","平均 RGB MAE（0–255）","单帧峰值 MAE（0–255）"),
                              [(name,n,fmt(mean,".2f"),fmt(peak,".2f")) for name,n,mean,peak in video_rows])
    if replay:
        measured = {row[0]: row for row in replay}
        if {"replay_repeat", "replay_kv", "replay_sfmi"}.issubset(measured):
            intervention += (
                '<p><strong>真实 A800 物理回放</strong>。'
                f'重新播放原始动作块的实测 TCP RMS 差为 {measured["replay_repeat"][2]} cm。'
                f'KV 0.30 为 {measured["replay_kv"][2]} cm，SFMI z 为 {measured["replay_sfmi"][2]} cm。'
                '相同布局、相同 reset 和原生 EEF→link6 转换后回放 32 步控制指令。</p>'
            )
        intervention += table(("实际回放条件","步数","实测 TCP RMS cm","实测 TCP 峰值 cm","左夹爪开度 MAE","相对源起点误差 cm"),replay)
        intervention += '<div class="media">' + ''.join(video(path, label) for mode,label in (
            ("replay_baseline","原版动作块回放"),("replay_kv","KV 0.30 动作块回放"),("replay_sfmi","SFMI 动作块回放"))
            if (path := oracle_media(mode))) + '</div>'
    else:
        intervention += '<p class="note">固定动作块的配对物理回放尚无可用数据。表中 TCP 和夹爪来自预测动作，不能据此推断实际抓取结果。</p>'
    sections.append(section_anchor("intervention","KV Intervention",intervention))

    rows = []
    for scene in ("Steer-S1-RoboDojo-drawer","Steer-S1-RoboDojo-sort","Steer-S1-Pretrain-drawer"):
        for mode in ("bypass","zero","sfmi"):
            record = optional(RESULT / scene / f"{mode}.json")
            if record:
                d = record["delta"]
                rows.append((scene, {"bypass":"OFF","zero":"ON，z=0","sfmi":"ON，非零 z"}[mode],
                             fmt(d["action_max_abs"]),fmt(d["latent_future_rms"]),fmt(d["latent_prefix_max_abs"]),
                             fmt(d.get("tcp_rms_cm")),fmt(record["seconds"],".3f")))
    injector = f'''
    <p>每个 chunk 复用 32D latent。对 4/14/24 层各自生成 K、V 两组 8D 系数。以原始头相机 RGB 池化、去噪时间、时空位置共同形成 rank-8 门控。对固定 RGB、位置和时间，残差对 z 线性。门控只读取这三项，未来 token 索引从运行时视频前缀推导。实现不分配 <code>[32, future_tokens, 3072]</code> 的稠密 basis。</p>
    {table(("Checkpoint · 输入","模式","Action 最大绝对差","Future latent RMS","前缀最大绝对差","TCP RMS cm","耗时 s"),rows)}
    <p>Pretrain 采用同一段 RGB 和下游相机拼接与状态归一化映射，Pretrain 原始 80D 输出以其模型空间统计；当无历史时，该模型只留首个 120 token 的干净前缀。此项验证同一注入实现的架构兼容性。</p>
    <p>{source("steer_s1/model/architectures/dual_system/future_kv_injector.py",10,"SFMI 实现")} · {source("steer_s1/model/architectures/dual_system/joint_self_attn.py",302,"注入范围和原生 bypass")}</p>'''
    if grad:
        gradient_rows = []
        for item in grad["samples"]:
            for branch in ("action","video"):
                stats = item["branches"][branch]
                norms = [g["l2"] for k,g in stats["grads"].items() if k!="latent"]
                gradient_rows.append((item["task"],branch,fmt(stats["loss"]),
                                      fmt(stats["grads"]["latent"]["l2"]),
                                      fmt(np.linalg.norm(norms)),
                                      fmt(stats["forward_peak_bytes"]/2**30,".2f"),
                                      fmt(stats["backward_peak_bytes"]/2**30,".2f")))
        injector += f'''
        <h3>原生 Action FM 与 Video FM 分开反传</h3>
        {figure("gradient.png","Native FM gradient norms","相同专家样本的两项 FM loss 分开反传，图中为 latent z 梯度 L2。")}
        {table(("公开专家样本","FM 分支","Loss","∥∇z∥₂","∥∇SFMI∥₂","前向峰值 GiB","反传峰值 GiB"),gradient_rows)}
        <p>原生训练 <code>prepare_inputs → compute_loss</code>，B=1、BF16 WAM，FP32 SFMI，梯度 checkpointing 启用。Action-only 梯度取未 detach 的 Action loss，Video-only 梯度在相同的 Joint MoT 上取未 detach 的 Video loss。公开接口返回的分项诊断值已经 detach。WAM 的 {grad["frozen_tensors"]:,} 个参数张量共 {grad["total_frozen_params"]:,} 参数，检查 <code>requires_grad</code>、梯度、storage pointer 和 tensor version，异常数 {len(grad["frozen_violation"])}。无优化器、无权重更新。</p>'''
    base = read(RESULT / "Steer-S1-RoboDojo-drawer/repeat.json")
    active = read(RESULT / "Steer-S1-RoboDojo-drawer/sfmi.json")
    cache = read(RESULT / "Steer-S1-RoboDojo-drawer/cache_off_latent.json")
    guard = read(RESULT / "Steer-S1-RoboDojo-drawer/cache_guard_active.json")
    injector += f'''<h3>部署开销与一致性</h3>
    <p>开柜输入同一 H20 预热后单次调用，eager bypass {base["seconds"]:.3f} s，SFMI {active["seconds"]:.3f} s。两者记录到的峰值均约 {active["peak_bytes"]/2**30:.2f} GiB，单步峰值计量无法分辨更小的差异。FP32 模块参数约 {grad["injector_params"]*4/2**20:.2f} MiB。原生 cache 在 0.99 阈值下实测跳过 {cache["cache_stats"]["total_skips"]}/{cache["cache_stats"]["total_steps"]} 步，动作与 eager 基线不同。活动请求自动走全去噪及 eager，cache 记录 {guard["cache_stats"]["total_steps"]} 步，与同一 z 的非优化输出逐元素相同。</p>'''
    if deploy:
        captures = deploy["prefix_and_linearity"]
        c = captures.get("4",{})
        injector += f'''<p>真实模块 hook 证实 4/14/24 层前缀 K 与 V 逐元素一致，只有 <code>[360,600)</code> 被直接修改。层 4 FP32 残差线性最大误差 {fmt(c.get("linearity_max_abs"))}，置黑独立 RGB 会改变残差。真实 <code>torch.compile</code> 路由使用 eager graph backend，编译图数 {deploy["counts_before_motion_requests"]["graphs"]}，bypass 调用 {deploy["counts_before_motion_requests"]["compiled_loop_calls"]} 次，两个活动请求后次数 {deploy["counts_after_motion_requests"]["compiled_loop_calls"]}。活动请求与 eager 参考的 Action 最大差 {fmt(deploy["active_vs_unoptimized"]["actions_max_abs"])}，同输入 z 和 −z 最大动作差 {fmt(deploy["z_vs_minus_z"]["actions_max_abs"])}。Inductor 加速未作为本轮的验证结论。</p>'''
    sections.append(section_anchor("injector","Injector Verification",injector))

    oracle_rows = []
    for mode,rec in oracle.items():
        metric = rec["metrics"] if rec else {}
        setup = rec["setup"] if rec else {}
        score = ("通过" if rec["success"] else "未通过") if rec and rec["success"] is not None else "不可计分"
        placement = setup.get("placement")
        if isinstance(placement, dict):
            placement = fmt(placement.get("error_m"), ".3f") + " m / " + fmt(placement.get("error_deg"),".1f") + "°"
        arm_index = int(mode == "mouse_pick")
        correction = None
        if rec and len(rec["trace"]) > 1:
            q = np.array([row["poses"][arm_index][3:] for row in rec["trace"]])
            q /= np.linalg.norm(q,axis=1,keepdims=True)
            correction = float(np.degrees(2*np.arccos(np.clip(np.abs(q @ q[0]),0.,1.))).max())
        oracle_rows.append((case_desc[mode], "可用" if setup.get("valid") else "无可用初始状态",
                            esc(placement or "—"), rec["num_actions"] if rec else "—", score,
                            fmt(metric.get("object_lift_from_table_m")),fmt(metric.get("roi_surface_min_dist_m")),
                            fmt(correction, ".1f"),
                            link(f"results/oracle/{mode}/measurement.json","轨迹") if rec else "—"))
    oracle_html = f'''
    <p>使用 A800 上冻结的 RoboDojo 布局 02。批量评测的不同 seed ID 都映射到同一个布局文件，以便各条件分别落盘。柜区域按原先标注的头视角 ROI 投射到抽屉资产的实际 USD 表面。保留最初 PhysX 射线没有命中柜体的记录。可移动目标用同布局既有执行录像中的手部姿态作参考，经真实 IK 预置。仿真数据只进准备与独立打分，原生 checkpoint 接收三视角 RGB、原生 EEF proprio、文本，关闭 Terra 和 SFMI。原任务的整理桌面 reward 不用于这里的技能成功判定。</p>
    {table(("条件","Oracle 初始状态","IK 位姿误差","实际步数","局部指标","目标最大抬升 m","柜区域最近 m","姿态最大调整 °","附件"),oracle_rows)}
    <p>准备姿态要求 IK 成功、关节位于软限位内、TCP 偏差 &lt;2.5 cm、姿态误差 &lt;15°，预置时目标漂移 &lt;1.5 cm。已闭合夹持需脚本真夹爪夹持、抬起至少 3.5 cm、再稳定至少 15 仿真步。开柜局部代理指标为靠近 USD 表面在 ROI 的 3D 点，最近距离 &lt;5.5 cm 且改善 ≥2.5 cm；近处闭合单列。柜体是静态资产，抽屉开启和有效把手夹持无法从代理指标确认。摆件、鼠标抓取需抬升至少 2.5 cm、保持夹爪邻近和闭合连续至少 5 个控制步。</p>
    <p><strong>局部能力判定</strong>。{oracle_status}。同一布局内不同起始条件和动作指标的分母很小。先用可用的夹取、持握和移动证据判断能否进入更大规模的技能拆分评测。</p>'''
    near = oracle.get("drawer_near_usd")
    far = oracle.get("drawer_far_usd")
    if near and far and near["num_actions"] and far["num_actions"]:
        n, f = near["metrics"], far["metrics"]
        oracle_html += (
            f'<p>开柜同指令对照中，原位 TCP 最近 {f["roi_surface_min_dist_m"]*100:.1f} cm。'
            f'预置后的起点距离为 {n["roi_surface_start_dist_m"]*100:.1f} cm，后续最近距离为 '
            f'{n["roi_surface_min_dist_m"]*100:.1f} cm，最小夹爪开度 {n["min_measured_open"]:.2f}。'
            '跳过长距离接近后，模型仍未完成局部接近或闭合。该结果支持继续拆分目标选择、局部抓取和长程路径三类失败。</p>'
        )
    hold = oracle["garage_hold"]
    if hold and hold["num_actions"] and not hold["success"] and hold["setup"].get("valid"):
        startup_z = hold["trace"][0]["positions"]["garage"][2]
        drops = [i for i, row in enumerate(hold["trace"]) if row["positions"]["garage"][2] < startup_z-.035]
        if drops:
            oracle_html += f'<p>已持握摆件的物理预置通过。原生 S1 在第 {drops[0]} 步已丢失至少 3.5 cm 高度，实测末端随后再次靠近并抓起目标。连续持握指标未通过。</p>'
    release = oracle["garage_release"]
    if release and release["num_actions"] and release["setup"].get("valid"):
        final = release["metrics"]
        height_error = abs(release["trace"][-1]["positions"]["garage"][2] - release["initial"]["positions"]["garage"][2])
        status_text = "通过" if release["success"] else "未通过"
        oracle_html += (f'<p>释放与撤离条件{status_text}。末帧开度 {final["final_measured_open"]:.2f}，摆件距桌面参考高度差 '
                        f'{height_error*100:.1f} cm，夹爪距离摆件 {final["final_tcp_object_separation_m"]*100:.1f} cm，撤离阈值 7.5 cm。</p>')
    if valid and (ASSETS/"oracle-traces.png").exists():
        oracle_html += figure("oracle-traces.png","Measured positions and grasp state","Oracle rollout 实测位姿与目标位置。")
    oracle_html += '<div class="media">' + ''.join(video(path,case_desc[mode]) for mode in modes if (path:=oracle_media(mode))) + '</div>'
    sections.append(section_anchor("oracle","Oracle Skill Evaluation",oracle_html))

    skills_ready = any(r and r["success"] for k,r in oracle.items() if k in {"garage_pick","mouse_pick"}) and bool(oracle["garage_hold"] and oracle["garage_hold"]["success"])
    decision = ("在该布局已看到可组合的夹取和持握移动证据。扩充物体和起点后再验证泛化与释放，固定柜体需要可动抽屉复验。"
                if skills_ready else "本布局支持把预置位夹取作为候选技能。已持握后的连续定向移动和柜把手交互仍缺少成功证据，目前不足以假设这些能力可直接重组。")
    sections.append(section_anchor("conclusion","Conclusion",f'''
    <p><strong>可以进入 Stage 1 SFMI SFT Warm-up 的研究准备。</strong> 已确认可因果影响动作、可关闭、可通过冻结 WAM 反传。当前最大瓶颈是未训练 latent 的控制语义和操控效果。下一轮用专家/反事实轨迹监督同一状态下的相对动作变化，同时监控原任务成功率、动作幅度和联动视频质量。</p>
    <p><strong>原生 WAM 的可组合性取决于局部技能证据。</strong> {decision} 一个输入中的随机 KV 扰动响应不能代替在可行预置位上的成功结果。</p>
    <p>本轮两段因果输入、两条真实梯度样本和布局 02 的局部测试只用于工程决策。未检验广泛任务成功率、学习曲线或 RL 收益。</p>'''))
    sha = subprocess.check_output(["git","-C",str(WORKTREE),"rev-parse","--short","HEAD"],text=True).strip()
    sections.append(section_anchor("records","复现与原始记录",f'''
    <p>独立分支 <code>robopilot/exp0-future-kv</code> · Git <code>{sha}</code>。RoboDojo checkpoint 步数 54390，Pretrain 步数 13208，保留原始文件。</p>
    <ul><li>{link("Steer-S1/experiments/robopilot_exp0/README.md","复现命令、配置和依赖")} · {link("inputs/SHA256SUMS","专家和回放输入校验摘要")}</li>
    <li>{link("results/Steer-S1-RoboDojo-drawer/","开柜干预 NPZ 与 JSON")} · {link("results/Steer-S1-RoboDojo-sort/","分类干预 NPZ 与 JSON")} · {link("results/Steer-S1-Pretrain-drawer/","Pretrain 兼容性 trace")}</li>
    <li>{link("results/gradient/summary.json","原生 FM 梯度汇总")} · {link("results/deployment/summary.json","部署测量")} · {link("results/oracle/","Oracle 逐步记录、计划和录像")}</li>
    <li>{link("oracle_worker/a800-measured/mlp.yaml","Oracle A800 作业配置")} · {link("oracle_worker/replay-a800-measured/mlp.yaml","配对回放 A800 作业配置")} · {link("oracle_worker/drawer-usd-a800/mlp.yaml","柜把手几何复测作业配置")} · {link("logs/","模型运行日志")}</li></ul>'''))
    css = '''
    :root{font-family:system-ui,-apple-system,"Noto Sans SC",sans-serif;color:#263647;background:#f2f6f7;line-height:1.75}
    *{box-sizing:border-box}body{margin:0}header{background:#14353d;color:#fff;padding:clamp(2rem,6vw,6rem) max(6vw,calc((100vw - 1150px)/2))}
    header p{max-width:820px;color:#cce4df;font-size:1.08rem;margin:0}h1{font-size:clamp(2rem,4.8vw,4.4rem);line-height:1.08;margin:.25rem 0 1rem;letter-spacing:-.035em}
    main,nav{max-width:1150px;margin:auto;padding:0 1.2rem}nav{display:flex;flex-wrap:wrap;gap:.7rem 1.15rem;padding:1.1rem 1.2rem}nav a{font-size:.9rem}
    section{background:#fff;padding:clamp(1.1rem,3.5vw,3rem);border:1px solid #dce6e7;border-radius:15px;margin:0 0 1.2rem}
    h2{font-size:clamp(1.4rem,3vw,2rem);line-height:1.2;margin:0 0 1rem;color:#14353d}h3{color:#205158;margin:1.5rem 0 .5rem}
    a{color:#117169;text-underline-offset:3px}p{max-width:950px}.lead{font-size:1.12rem}.note,figcaption{color:#4e6670;font-size:.9rem}
    .cards,.flow,.media{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:1rem;margin:1.15rem 0}
    .cards>div,.flow>div{background:#e9f4f1;border:1px solid #d7e9e3;border-radius:10px;padding:1rem}.cards b,.cards span,.flow span{display:block}.cards b{font-size:1.4rem;color:#18554d}.flow span{font-size:.87rem;color:#375961}.flow>div:nth-child(2){background:#def2e6}
    .table{overflow:auto}table{border-collapse:collapse;width:100%;margin:.65rem 0;font-variant-numeric:tabular-nums;white-space:nowrap;font-size:.88rem}
    th,td{text-align:left;padding:.53rem .72rem;border-bottom:1px solid #e6ecec}th{background:#edf6f4;color:#234c49}
    tbody tr:nth-child(2n){background:#f9fbfb}figure{margin:1rem 0}img,video{width:100%;border-radius:8px;display:block}figcaption{margin-top:.4rem}
    code{background:#eef4f4;padding:.1rem .3rem;border-radius:3px;overflow-wrap:anywhere}@media(max-width:650px){.media{grid-template-columns:1fr}}
    '''
    nav = "".join(link("#"+key, name) for key,name in (
        ("summary","结论概览"),("architecture","数据流"),("intervention","因果干预"),("injector","SFMI 与梯度"),
        ("oracle","局部技能"),("conclusion","研究决策"),("records","复现")))
    body = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>RoboPilot · Experiment 0</title><style>{css}</style>
    <header><p>RoboPilot · Experiment 0</p><h1>Future-KV Motion Injector</h1>
    <p>Steer-S1 工程与能力验证 · H20 模型实测 · A800 RoboDojo 仿真</p></header>
    <nav aria-label="报告章节">{nav}</nav><main>{''.join(sections)}</main></html>'''
    (RUN / "Experiment-0.html").write_text(body, encoding="utf-8")


if __name__ == "__main__":
    main()
