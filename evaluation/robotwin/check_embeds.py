"""Verify each embedded MP4 payload against a previously decoded preview."""
import argparse
import base64
import hashlib
import json
import re
from pathlib import Path

from score_handoff import digest, read_rows


def inspect(page, spec, media, outcomes):
    assert digest(page) == spec['sha256'] and page.stat().st_size == spec['bytes']
    head = b'<script class="mp4" id="'
    with page.open('rb') as stream:
        data = {}
        for line in stream:
            if line.startswith(b'<script type="application/json" id="data">'):
                data = json.loads(line.split(b'>', 1)[1].rsplit(b'</', 1)[0])
                break
        rows = data['records']
        assert len(rows) == spec['episodes']
        for r in rows:
            rec = outcomes[r['case']]
            assert rec['instruction'] == r['instruction']
            assert all(int(rec[k]) == r[k] for k in ('success', 'old_success', 'seed', 'chunks', 'steps'))
            assert len(r['blocks']) == r['chunks']
            assert sum(b[0] == 'KEYPOSE' for b in r['blocks']) == int(rec['direct_chunks'])
        expected = {r[g]: media[g, r['case']] for r in rows for g in ('now', 'ref') if g in r}
        assert len(expected) == spec['clips']
        assert len(data['selected']) == len(set(data['selected']))
        assert {r['case'] for r in rows if r.get('now')} == set(data['selected'])
        consumed = 0
        for line in stream:
            if not line.startswith(head):
                continue
            tag = line.split(b'"')[3].decode()
            assert re.fullmatch(r'(?:now|ref)[0-9]+', tag)
            x = expected.pop(tag)
            raw = base64.b64decode(line.split(b'>', 1)[1].rsplit(b'<', 1)[0], validate=True)
            assert len(raw) == x['bytes'] and hashlib.sha256(raw).hexdigest() == x['clip_sha256']
            consumed += 1
        assert consumed == spec['clips'] and not expected


def verify(folder):
    media = {(r['group'], r['case']): r for r in json.loads((folder / 'media.json').read_text())}
    assert len(media) == 1000
    reports = json.loads((folder / 'html.json').read_text())
    assert len(reports) == 52
    outcomes = {r['case']: r for r in read_rows(folder / 'episodes.csv')}
    for spec in reports:
        inspect(folder / spec['name'], spec, media, outcomes)
    print('VERIFIED', len(reports), 'reports and', sum(r['clips'] for r in reports), 'embedded replays')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    verify(p.parse_args().folder)
