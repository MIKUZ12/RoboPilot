"""Publish a reproducible preflight report from files on disk, independent of formal model scores."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np


def report(out):
    out=out.resolve()
    def read(name):return json.loads((out/name).read_text())
    def link(name):return f'[{name}]({out/name})'
    steps=read('candidate_config.json')['steps']
    fk=read('fk_audit.json');op=read('operation_stats.json');coverage=read('train_coverage.json')
    g=read('gradient_matrix.json');v=read('video_contract.json');layers=read('action_activation.json')
    pairs=read('Val-v2-spatial.json')['pairs'];bank=read('augmentation_bank_summary.json')
    smoke=[json.loads(l) for p in sorted(out.glob('smoke_2_grad_r*.jsonl')) for l in p.read_text().splitlines()]
    distances=', '.join(format(p['untimed_hausdorff_px'],'.2f') for p in pairs if p['kind']=='path')
    data=['# Wan-RoboMaster V2 工程报告','',
        f'本报告记录正式训练前的实测数据。双卡三个更新使用一次性工程权重，其曝光不计入 {steps:,} 步预算。','',
        '## 权重、计算图与动作参数口径','',
        f'视频来源为 OpenWAM-Pretraining。已映射 831 个视频键；新视频 Adapter 共 {v["video_trainable"]:,} 参数。动作侧 30 层均从预训练视频层插值，动作专用输入输出、本体与时间映射使用原生新建模块。构造时仅使用 Mixed 的结构配置。 {link("video_source_mapping.json")} {link("action_mapping.json")}',
        '',f'现有动作容器的历史计数为 2,670,967,822。本轮实际出现在动作预测前向中的参数为 {g["action_param_count"]:,}，其中 30 个动作 Transformer block 为 2,518,425,600。相差的 107,882,503 个参数来自备用动作输入输出、动作 timestep/text 投影及 register 分支。采用实际前向全训需要明确记录这个口径。 {link("gradient_matrix.json")}',
        '',f'单位正态探针穿过 30 层后，各层 hidden 标准差范围 {min(r["std"] for r in layers):.3f}–{max(r["std"] for r in layers):.3f}，最后一层 {layers[-1]["std"]:.3f}。单线性层插值的输出方差未必与原层完全一致，映射表保留每层 FP32 缩放值和标准差。 {link("action_activation.json")}',
        '','## Train 数据与意图','',f'沿用 Train 白名单哈希 `{fk["index_sha256"]}`。由当前手部姿态、左右指关节和固定机器人几何求指垫位置，先求三维中点再投影。CF {fk["cf"]["frames"]:,} 帧最大偏差 {fk["cf"]["worst"]["max_px"]:.6f} px；专家 {fk["expert"]["frames"]:,} 个合格帧最大偏差 {fk["expert"]["worst"]["max_px"]:.6f} px。此误差针对中点，原 canonical 文件没有两根手指各自的二维真值。 {link("fk_audit.json")}',
        '','| 来源及操作 | 段数 | 合法窗口 | 含真实命令切换 | 允许的收尾窗口 |','|---|---:|---:|---:|---:|']
    for key,row in op['counts'].items():
        data.append(f"| {key} | {row['operations']} | {row['windows']} | {row.get('switch',0)} | {row.get('finishing',0)} |")
    data.extend(['',f'采样池来自 {coverage["represented_episodes"]["cf"]:,}/3,399 条 CF 和 {coverage["represented_episodes"]["expert"]}/442 条专家示范。表中窗口属于可识别操作且满足原注册起点、屏内路径及 16 步边界。真实发生的闭后重开可以作为恢复动作，不能据此统计恢复成功。两来源在 CLOSE、远近对位与切换上的曝光候选分别记录。严格同 fork 的合格起始对为 {coverage["strict_pairs"]} 对，共 {coverage["strict_distinct_forks"]} 个 fork。 {link("train_coverage.json")} {link("operation_stats.json")}',
        '',f'每个操作实例共享固定草图。根据实际重采样后的像素位移、转折、端点、非目标物体 Mask 和新交叉筛选候选变形。该筛选约束二维投影，不能证明任意二维曲线对应的三维机器人运动无碰撞。最终按通过筛选的候选池抽样，目标配比 50%/30%/20%；三组实际候选最小/中位/最大偏移分别为 {np.round(bank["actual_pixel_ranges"],3).tolist()} px。 {link("augmentation_bank_summary.json")} {link("train_multichunk_sketches.jpg")}',
        '','## 空间条件、加权损失与 K/V','',
        '每块固定观察、全局弧长路径和目标意图。32 个路径 token 与一个带独立类型的当前指垫几何 token 供未来外图 query 读取，query 加入 view/t/y/x 位置嵌入。15 个偶数层执行零投影残差。当前目标 Mask 作用于未来外图，终点二值 GRIP 作用于未来腕图，本体作用于未来双视角。',
        '',f'当前帧及视角支持、跨样本隔离、零长度路径和手算加权 reducer 已实测。两种确定性反传方式的视频梯度最大差 {g["video_grad_max_abs"]}，动作梯度最大差 {g["action_grad_max_abs"]}，两侧交叉梯度均为零。首次非确定性检查的 BF16 局部差值保留在原日志，复核使用确定性 Math SDPA。 {link("component_contracts.json")} {link("gradient_matrix.json")}',
        '',f'训练前缀及完整推理在第三次 forward 的逐层 K/V 最大差 {max(v["kv_max_abs"])}。20 次前向共覆盖 20 个区间。冻结底座的单例对照中，两种调度都有后程腕图几何失真。这项检查可排除明显的积分失效，无法证明操作级画质等价。 {link("video_contract.json")} {link("train_schedule_comparison.jpg")}',
        '','## 分布式工程实测','',
        f'两张 H20 使用独立 Video DDP 与 Action FSDP SHARD_GRAD_OP，每卡 batch 8、累积 1，各连续完成三步。包含 AdamW 状态的最大分配量为 {max(x["peak_gib"] for x in smoke):.2f} GiB/卡，后两步耗时 {min(x["seconds"] for x in smoke if x["step"]>1):.2f}–{max(x["seconds"] for x in smoke if x["step"]>1):.2f} 秒。不能用这一数字推算八卡训练总耗时。 {link("smoke_2_grad_r0.jsonl")} {link("smoke_2_grad_r1.jsonl")}',
        '','## Val 条件与独立可行性核查','',
        f'保留 12 对、24 路原锁定初态和原生成功判据。原几何有 {len(read("val_out_of_image.json"))} 个操作段越出画面。Task 4 的两路修改在保持顺序下通过物理回放。Task 7 直接压缩到边缘的 8 路均未完成；保留杯心搬运目标、调整腕部绕杯旋转后，8 路均通过物理可行性回放。部分轨迹因此与 V1 的精确指垫位置不同。经独立封存的 6 对绕行草图无时间匹配下的 Hausdorff 距离为 {distances} px。物理可行性控制器仅用于准备封存条件。 {link("val_out_of_image.json")} {link("Val-v2-spatial.json")} {link("visible_pivot.log")}',
        '',f'44 窗局部集维持既有注册身份和有效性，含 12 接近、12 抓取、10 搬运与 10 释放。首版 Tier 1 候选生成器包含一个与历史局部诊断排除锚点重合的候选（Task 4/demo 10/t=214）。该进程在封存前终止，未产出训练或验收数据。首版未逐候选记录访问，不能还原该起点是否已执行。修订版显式排除与两个历史不合格锚点相交的窗口，记录候选访问。两者均属于 Val。 {link("local44.json")} {link("tier1_candidate_access.jsonl")}',
        '',f'环境未发现 SAM2、Cutie 或 Segment Anything 模块。当前闭环实现对应 Perception-Oracle Mask；长程评测的切换方式为 Diagnostic Oracle-switch。当前没有可以报告的 Tier 2b 无特权结果。 {link("candidate_config.json")}',
        '','## 结果边界','',
        f'正式权重与训练曝光以训练输出为准。当前未获得 V2-{steps} 模型。自主推进、自主闭爪、视频可执行性提升、State/Geometry 的行为贡献、草图鲁棒性与 steering、部分去噪 KV 的精细执行能力、插值动作专家的有效性、跨块停滞、无特权成功率和首要性能瓶颈均待正式评测。V2 是组合改动，单靠与 V1 横比无法隔离加权 FM 或 KV 时刻的独立贡献。'])
    if (out/'expected_sampler_counts.json').exists():
        planned=read('expected_sampler_counts.json'); levels=Counter()
        for key,num in planned['counter'].items():levels[key.split('/')[-1]]+=num
        data.extend(['',f'{steps:,} 步预生成采样计划含 {planned["shared_exposures"]:,} 个共享窗口槽，精确、轻度和中度分别为 {levels["0"]:,}、{levels["1"]:,}、{levels["2"]:,}。这只是计划曝光。 {link("expected_sampler_counts.json")}'])
    if (out/'fk_named_fingers.json').exists():
        fingers=read('fk_named_fingers.json')
        data.extend(['',f'在 3 个 Train 任务的 6 条轨迹上另行用实际命名的左右指垫逐一验证，共 {sum(len(r["frames"]) for r in fingers)} 个状态，最大单指误差 {max(max(r["max_left_right_px"]) for r in fingers):.5f} px。 {link("fk_named_fingers.json")}'])
    if (out/'tier1.json').exists():
        counts=Counter(r['kind'] for r in read('tier1.json')['operations'])
        data.extend(['',f'Tier 1 实际封存操作数 {dict(counts)}。 {link("tier1.json")}'])
    (out/'engineering_report.md').write_text('\n'.join(data)+'\n')
if __name__=='__main__':report(Path(sys.argv[1]))
