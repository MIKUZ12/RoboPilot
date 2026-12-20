"""Compare the four native fold_clothes episodes at the same simulation step."""
import csv
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def compare(earlier, later):
    rows, readers, labels = [], [], []
    for root in (earlier, later):
        for use_agent in (False, True):
            folder = Path(str(root) + ('-terra' if use_agent else ''))
            with open(folder / 'closed.csv') as f:
                row, = [r for r in csv.DictReader(f) if r['task'] == 'fold_clothes']
            step = int(folder.name.split('step')[1].split('-')[0])
            log = Path(row['sim'])
            assert (log / 'exit').read_text().strip() == '0'
            assert f'Loading step {step}\n' in (log.parent / 'worker-0.log').read_text()
            assert row['layout'] == '0'
            src, = (folder / 'videos/fold_clothes').glob('*_cam_head_*.mp4')
            v = cv2.VideoCapture(str(src))
            assert v.isOpened()
            readers.append(v)
            agent = 'Terra' if use_agent else 'No agent'
            labels.append(f"{step}   {agent}   score {row['score']}")
            rows.append(dict(step=step, agent=agent, head=str(src), **row))

    with open(later / 'fold_results.csv', 'w') as out:
        writer = csv.DictWriter(out, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)

    out = later / f"fold_{rows[0]['step']//1000}k_{rows[-1]['step']//1000}k.mp4"
    tmp = out.with_suffix('.tmp.mp4')
    fps, = {v.get(cv2.CAP_PROP_FPS) for v in readers}
    length = max(int(r['views']) for r in rows)
    frames = np.linspace(0, length - 1, 6).round().astype(int)
    samples = [[] for _ in readers]
    ff = os.environ.get('FFMPEG', 'ffmpeg')
    cmd = [ff, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
           '-s', '960x784', '-r', str(fps), '-i', '-', '-an', '-c:v', 'libx264',
           '-profile:v', 'baseline', '-preset', 'veryfast', '-threads', '3',
           '-crf', '17', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(tmp)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(length):
            tiles = []
            for j, reader in enumerate(readers):
                ok, img = reader.read()
                assert ok == (i < int(rows[j]['views'])), (i, j)
                tile = np.full((392, 480, 3), 25, np.uint8)
                if ok:
                    tile[32:] = cv2.resize(img, (480, 360), interpolation=cv2.INTER_AREA)
                title = labels[j] + (f'     t={i}' if ok else '     Ended')
                cv2.putText(tile, title, (9, 22), 0, .56, (247, 247, 247), 1, cv2.LINE_AA)
                if i in frames:
                    samples[j].append(cv2.resize(tile, (240, 196), interpolation=cv2.INTER_AREA))
                tiles.append(tile)
            proc.stdin.write(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('video encoding failed')
    for v in readers:
        v.release()
    v = cv2.VideoCapture(str(tmp))
    assert sum(iter(v.grab, False)) == length
    v.release()
    tmp.replace(out)
    assert cv2.imwrite(str(out.with_suffix('.jpg')), np.vstack([np.hstack(s) for s in samples]))
    print(out, length, fps)


if __name__ == '__main__':
    compare(*map(Path, sys.argv[1:]))
