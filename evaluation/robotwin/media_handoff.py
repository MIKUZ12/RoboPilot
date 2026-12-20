"""Validate every source frame and build browser previews from the annotated H.264 replays."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av

from score_handoff import digest, read_rows


def check_video(file, frames, width, height, fps):
    with av.open(str(file)) as container:
        assert len(container.streams.video) == 1
        v = container.streams.video[0]
        v.thread_count = 1
        assert (v.frames, v.width, v.height, v.average_rate, v.codec_context.name) == (
            frames, width, height, fps, 'h264'), (file, frames, v.frames, v.width, v.height, v.average_rate)
        assert sum(1 for _ in container.decode(v)) == frames, file


def transcode(row, root, cache, group):
    key = row['case']
    directory = root / 'episodes' / key
    dst = cache / group / key
    dst.mkdir(parents=True, exist_ok=True)
    source = directory / 'replay.mp4'
    rec = json.loads((directory / 'episode.json').read_text())
    total = int(row['steps']) + 10
    assert rec['case'] == key and rec['frames'] == total
    assert rec['movie_sha256'] == row['movie_sha256'] == digest(source)
    result = dst / 'view.mp4'
    stamp = dst / 'verified.json'
    if stamp.exists():
        data = json.loads(stamp.read_text())
        assert data['movie_sha256'] == rec['movie_sha256'] and data['clip_sha256'] == digest(result)
        return data
    check_video(source, total, 1056, 720, 10)
    with tempfile.TemporaryDirectory(dir=dst) as tmp:
        part = Path(tmp) / 'view.mp4'
        subprocess.run([
            os.environ.get('FFMPEG', 'ffmpeg'), '-nostdin', '-hide_banner', '-loglevel', 'error',
            '-threads', '1', '-i', str(source), '-an', '-filter_threads', '1',
            '-vf', 'fps=5:round=up,scale=792:540:flags=lanczos',
            '-vcodec', 'libx264', '-threads', '2', '-crf', '26', '-g', '20', '-preset', 'fast',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-y', str(part)
        ], check=True)
        check_video(part, (total + 1) // 2, 792, 540, 5)
        part.replace(result)
    doc = dict(group=group, case=key, source_frames=total, preview_frames=(total + 1) // 2,
               movie_sha256=row['movie_sha256'], clip_sha256=digest(result), bytes=result.stat().st_size)
    stamp.write_text(json.dumps(doc, indent=2) + '\n')
    return doc


def run(args):
    root, previous, cache = args.root, args.previous, args.cache
    rows = read_rows(args.folder / 'episodes.csv')
    old = {e['case']: e for e in read_rows(previous / 'reports/episodes.csv') if e['stage'] in ('c2c', 'c2r')}
    assert len(rows) == len(old) == 500
    inputs = []
    for row in rows:
        k = row['case']
        assert row['old_record_sha256'] == old[k]['record_sha256']
        inputs.extend([(row, root, cache, 'now'), (old[k], previous, cache, 'ref')])
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        files = list(ex.map(lambda tpl: transcode(*tpl), inputs))
    assert len({(r['group'], r['case']) for r in files}) == 1000
    (args.folder / 'media.json').write_text(json.dumps(files, indent=2) + '\n')
    print('VERIFIED', len(files), 'source and preview pairs,', sum(x['source_frames'] for x in files),
          'source frames,', sum(x['bytes'] for x in files), 'preview bytes')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('root', 'previous', 'folder', 'cache'):
        p.add_argument('--' + arg, required=True, type=Path)
    p.add_argument('--workers', default=10, type=int)
    run(p.parse_args())
