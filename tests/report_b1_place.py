"""Render paired Val placement evidence and export exact action plans for each chosen block."""
from pathlib import Path
import csv
import json
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

from diagnose_b1_place import read, compare

EPISODES = (14,22,43)
ARMS = ('expert','original','gen','gt')


def yes(value):
    return '是' if value else '否'


def plot(root, datasets):
    fig, axes = plt.subplots(3,3,figsize=(16,9),layout='constrained')
    names = ('Expert replay','B1 full rollout','Expert → B1','B1 → recorded future')
    for i, ep in enumerate(EPISODES):
        for arm,label in zip(ARMS,names):
            data=datasets[ep,arm]; rows=data['rows'][:400]
            times=[q['t'] for q in rows]
            axes[i,0].plot(times,[100*np.linalg.norm(r['book_delta'][:2]) for r in rows],label=label)
            axes[i,1].plot(times,[100*r['lift_m'] for r in rows],label=label)
            axes[i,2].plot(times,[1000*r['width_m'] for r in rows],label=label)
            if 'handover' in data:
                for axis in axes[i]:axis.axvline(data['handover'],color='0.6',lw=.8,ls=':')
        horizon=datasets[ep,'expert']['summary']['steps']
        for axis in axes[i]:
            axis.axvline(horizon,color='0.3',lw=1,ls='--')
            axis.set_xlabel('20 Hz control step');axis.grid(alpha=.2)
        axes[i,0].set_ylabel(f'Val demo {ep}')
    for ax,col in zip(axes[0],('Book XY to goal (cm)','Book lift (cm)','Physical finger width (mm)')):
        ax.set_title(col)
    axes[0,0].legend(loc='upper right',fontsize=8)
    fig.savefig(root/'placement_timeline.png',dpi=150)
    plt.close(fig)


def report(root):
    d={(ep,arm):read(root/f'demo{ep}/{arm}.json') for ep in EPISODES for arm in ARMS}
    plot(root,d)
    data=read(root/'training_tail_audit.json')
    lines=['# B1 放置失败定位与双视角核查','',
           '在三个隔离 Val 初态，以已有 B1 2,000 步权重、冻结 A、主种子 173 与原 16 步闭环协议执行配对交接。控制步 $t$ 表示已经执行 $t$ 次控制。旧日志按历史动作重放获取绝对世界坐标，原始状态与接触对齐通过。后格中心使用环境成功谓词实际读取的 MuJoCo site；各轴最小距离可出现在不同时间。','']
    def table(headers,rows):
        lines.extend(['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |'])
        lines.extend('| '+' | '.join(map(str,r))+' |' for r in rows);lines.append('')
    def show_min(s,side):
        item=s['min_'+side]
        return f"{item['xy_cm']:.2f} @ {item['xy_t']} / {item['z_cm']:.2f} @ {item['z_t']}"
    lines+=['## 原始 800 步动作重放','']
    rows=[]
    for ep in EPISODES:
        s=d[ep,'original']['summary'];impact=s['first_collision']
        rows.append([ep,s['first_lift_bilateral'],f"{s['peak_height_cm']:.2f} @ {s['peak_t']}",
            show_min(s,'book'),show_min(s,'eef'),s['lost_first_lift_t'],s['carried_in_goal_xy'],
            f"{impact['t']}（{impact['peak_n']:.0f} N 峰值）" if impact else '无'])
    table(['Val','首次双指离桌','最高抬升 cm @ 步','书距后格 XY / Z（cm @ 步）','末端距后格 XY / Z（cm @ 步）',
           '首次持续失去抓持','持书且中心进入后格 XY 步数','首碰撞控制步'],rows)
    lines+=['## 夹爪、首次碰撞与专家时钟','']
    rows=[]
    for ep in EPISODES:
        info=d[ep,'original'];s=info['summary'];r=s['first_open_after_grasp'];impact=s['first_collision'];before=d[ep,'expert']['summary']['steps']
        if r:
            rows.append([ep,before,r['t'],round(r['width_m']*1000,1),round(100*np.linalg.norm(r['book_delta'][:2]),1),
                     round(s['max_width_mm_after_5cm'],1)])
        if impact:
            offset=lambda key: ', '.join(f'{100*v:+.1f}' for v in impact[key])
            lines += [f"演示 {ep} 第 {impact['t']} 步第 {impact['impact_tick']}/25 个物理 tick 首次超过 5 N。该步峰值接触对为 {impact['peak_pair'][0]} 与 {impact['peak_pair'][1]}。步末 EEF−书、EEF−后格、书−后格的世界 XYZ（cm）分别为 ({offset('eef_minus_book')})、({offset('eef_delta')})、({offset('book_delta')})。",'']
    table(['Val','专家控制数','稳定抬升后首次张爪指令步','该步实测指宽 mm','该步书距后格 XY cm','抬升后最大指宽 mm'],rows)
    lines+=['轨迹条件用 $\\min(t+k,T)$ 截断到专家最后一个投影点，$k=0..16$。完全耗尽后的整块位置输入为重复末点，步间位移为零。以下为 240 前后真仿真位置，Z 为书中心减后格中心。','']
    rows=[]
    for ep in EPISODES:
        for t in (224,240,256):
            r=d[ep,'original']['rows'][t-1]
            rows.append([ep,t,f"{100*np.linalg.norm(r['book_delta'][:2]):.1f}",f"{100*r['book_delta'][2]:+.1f}",
                f"{100*np.linalg.norm(r['eef_delta'][:2]):.1f}",f"{100*r['lift_m']:+.1f}",len(r['fingertips']),f"{1000*r['width_m']:.1f}"])
    table(['Val','步','书 XY cm','书 Z cm','EEF XY cm','抬高 cm','有接触的手指','指宽 mm'],rows)
    lines+=['## 阶段配对交接','']
    rows=[]
    for ep in EPISODES:
        for arm,label in [('expert','专家'),('gen','专家前段 → B1'),('gt','B1 前段 → 专家未来')]:
            x=d[ep,arm];s=x['summary'];o=x.get('same_clock')
            last=x['rows'][-1]
            rows.append([ep,label,x.get('handover','—'),
                f"{o['eef_error_cm']:.2f} / {o['book_error_cm']:.2f} / {o['orientation_deg']:.1f}°" if o else '—',
                f"{s['min_book']['xy_cm']:.2f}",s['first_lift_bilateral'],f"{s['peak_height_cm']:.2f}",
                yes(bool(s['first_collision'])),yes(s['placement']),s['steps'],
                f"{1000*last['width_m']:.1f} / {len(last['fingertips'])}"])
    table(['Val','执行方式','交接步','交接差 EEF cm / 书 cm / EEF 姿态','全程最小书 XY cm','首次双指离桌','最高抬升 cm','碰撞','达到后格谓词','总步数','末步指宽 mm / 接触手指数'],rows)
    lines+=['相位匹配差也记录在逐例 JSON。B1 前半程抓起较早，因此主对照保留原时钟，同步另列相对专家稳定抬升边界的偏差。硬切换真实未来仍引用同时间的专家视角，跨状态错位会影响可恢复性解释。','']
    lines+=['截至交接的专家或历史 B1 动作均重新执行。专家前缀的交接状态与独立专家重放逐坐标相同。模型在前缀期间维护由真实观测对账的原生滚动状态，前缀执行命令取自专家或原始 B1 日志。','']
    handover=[]
    for ep in EPISODES:
        x=d[ep,'gt'];a=x['same_clock'];b=x['phase_matched']
        handover.append([ep,x['handover'],x['expert_matched_phase_t'],
            f"{a['eef_error_cm']:.2f} / {a['book_error_cm']:.2f} / {a['orientation_deg']:.1f}°",
            f"{b['eef_error_cm']:.2f} / {b['book_error_cm']:.2f} / {b['orientation_deg']:.1f}°",
            f"{b['book_tilt_difference_deg']:.1f}° / {b['width_diff_mm']:+.1f}"])
    table(['Val','B1 拿起边界','专家拿起边界','同钟 EEF / 书 XYZ 模长差 cm / 姿态差',
        '相位参照 EEF / 书 XYZ 模长差 cm / 姿态差','相位参照书姿态差 / 指宽差 mm'],handover)
    lines+=['## 关键窗口','']
    panels=[]
    with (root/'key_window_actions.csv').open('x',newline='') as out:
        writer=csv.writer(out);writer.writerow(['demo','anchor_t','window','video','step_in_chunk','dx','dy','dz','gripper'])
        for ep in EPISODES:
            for f in sorted((root/f'demo{ep}/panels').glob('*.json')):
                x=read(f);stem=f.stem
                for k,seq in x['info'].items():
                    for j,s in enumerate(seq['steps']):writer.writerow([ep,x['t'],stem,k,j,*s])
                a=x['info']['real_future'];b=x['info']['generated_future']
                vec=lambda seq: '/'.join(f'{v:+.2f}' for v in seq['sum_xyz'])
                panels.append([ep,x['t'],f"[{stem}]({f.relative_to(root).with_suffix('.jpg')})",
                    vec(a),vec(b),str(a['open_steps']),str(b['open_steps']),f"{x['flow']['wrist']['projection']:+.2f}"])
    table(['Val','窗口首步','双视角 RGB','真实视频 A 累计 XYZ','生成视频 A 累计 XYZ','真实张爪步','生成张爪步','腕图光流投影'],panels)
    lines+=['动作增量采用原始 OSC 控制量，夹爪负值对应张开，步号为块内 0 到 15。光流投影用真实视频中光流超过 1 px 的像素。两支当前物理状态相同，局部动作比较用同一个冻结 A 和相同种子；原闭环使用带历史的官方组合路由。完整逐步输出在 [动作 CSV](key_window_actions.csv)。','']
    cf=data['cf_first_16'];ex=data['expert_book_train']
    lines+=['## 数据覆盖','',
            f"32 对训练实际只使用 64 个分支起始 16 步块。{sum(x['close_to_open_count']>0 for x in cf)}/64 含闭转开指令，单靠指令无法确认释放物体。抓书 Train 专家有 {len(ex)} 条完整演示，只有 {sum(bool(x['release_actions']) for x in ex)} 条在结束前记录到闭转开。后格成功谓词只检查书是否进入区域，不能据此确认实际松爪。专家完整轨迹可以补搬运和入格，释放监督仍需核对数据终止点。 [训练数据清单](training_tail_audit.json)",'',
            '[空间时间线](placement_timeline.png)']
    lines += ['', '## 归因与配方', '',
        '直接失败发生在持书搬运和后格三维对位。原始三例中书和末端都未进入后格 XY 投影。专家状态交接让 demo 14 成功，说明前半程抓姿与搬运起点会影响后续结果。专家状态交接后 demo 22、43 仍失败，后半程的视频、动作或者二者接口也存在误差。B1 前半程的三条都未由同钟专家视频救回，交接 EEF 已偏离 14.4–20.3 cm。相位参照仍偏离 7.6–15.9 cm，因而这一对照不能单独证明冻结 A 接收真实视频时的极限。此前从初态输入完整真实未来的冻结 A 在 Val 14、43 成功，22 失败。', '',
        '四项候选中，①数据阶段覆盖为首要训练假设。实际参与训练的 6 个抓书 CF 窗口共 96 步均为张爪，没有持书搬运、入格与释放示范。②腕图几何偏差为已观察到的伴随现象，对应用户提出的第 ③ 项；例如 demo 22 的专家交接 t=128 腕图光流投影 −0.14，外图局部追踪也出现纵向反号。两路同时偏离，腕图的独立因果贡献仍待单视角互换。③固定专家时钟会放大发电落后，对应用户提出的第 ④ 项；原始偏移在专家耗尽前已发生，成功的 demo 14 甚至在耗尽后才放置。④缺少夹爪意图信号对应用户提出的第 ② 项，可能影响精确释放，当前 0/3 的主要可观察瓶颈发生得更早。', '',
        '下一轮建议把 B1 的高噪声差分保留在 CF 兄弟对上，同时混入完整 Train 专家轨迹，对专家只算视频 FM。显式覆盖抬升、持书穿过收纳架及后格对位。若用 10% 整轨迹 Dropout，保留同预算无 Dropout 的参照，Trajectory-CFG 由锁定多种子 Val 选择，并同时检查放置退化。夹爪意图位宜留作独立小消融，前提是取得真正的后格释放数据。当前 39 条书任务专家数据中只有 1 条记录到关转开，优先补足释放监督。编码器容量沿用当前 2,768 参数和 48 维固定基，待排除阶段覆盖后再验证容量限制。', '',
        '本轮只做权重读取、仿真与日志分析。推理时窗为主种子 173 加沿用的块索引，文本和轨迹 CFG 均为 1。4 个隔离 Test 初态未使用。']
    (root/'report.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':report(Path(sys.argv[1]))
