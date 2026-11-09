"""Independent published human concept annotations, projected into six entity families."""
import ast
import hashlib
import json
import re

import numpy as np
import pandas as pd

from .logtag_data import RAW, RUN, digest, load_parts

FAMILIES = {
    'identity': ['user', 'uid', 'euid', 'ruser', 'logname', 'authentication', 'permission', 'kerberos', 'user.name'],
    'network': ['rhost', 'host', 'address', 'port', 'src', 'dest', 'client', 'session', 'sessionid',
                'channel', 'server', 'network', 'route', 'proxy', 'transport', 'source'],
    'storage': ['block', 'block*', 'blockmap', 'file', 'files', 'disk', 'image', 'partition',
                'split', 'variable', 'snapshot', 'invalidset', 'namesystem.addstoredblock',
                'namesystem.delete', 'namesystem.allocateblock', 'datanode', 'used_disk', 'phys_disk'],
    'execution': ['task', 'taskattempt', 'stage', 'tid', 'thread', 'packetresponder', 'sendworker',
                  'executor', 'container', 'containerid', 'instance', 'instances', 'vm', 'hypervisor', 'process'],
    'resource': ['size', 'bytes', 'free', 'capacity', 'memory', 'vcores', 'vcpus', 'vcpu', 'pages',
                 'cpu', 'totalpages', 'resources', 'resource', 'headroom', 'used_ram', 'phys_ram'],
    'timing': ['time', 'timeout', 'seconds', 'boot', 'init', 'finish', 'total', 'sleeptime',
               'maxretries', 'minsessiontimeout', 'maxsessiontimeout', 'ticktime'],
}


def human_rule_prob(texts):
    # Dictionary presence is deliberately strong: these tags concern semantic entity roles.
    patterns = [re.compile(r'(?<!\w)(?:' + '|'.join(re.escape(w) for w in words) + r')(?!\w)', re.I)
                for words in FAMILIES.values()]
    return [[float(bool(p.search(t))) for p in patterns] for t in texts]


def prepare_human():
    out = RUN / 'human'
    out.mkdir(exist_ok=True)
    (out / 'families.json').write_text(json.dumps(FAMILIES, indent=2))
    tables = []
    manifest = json.loads((RUN / 'semparser_downloads.json').read_text())
    for item in manifest['files']:
        path = RAW / f'{item["source"]}_gt.csv'
        if not path.exists():
            import urllib.request
            path.write_bytes(urllib.request.urlopen(item['url'], timeout=120).read())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256']
        source = item['source']
        gt = pd.read_csv(path, keep_default_na=False)
        raw = pd.read_csv(RAW / f'{source}_2k.log_structured.csv', keep_default_na=False)
        frame = gt.merge(raw, left_on='LineID', right_on='LineId', validate='one_to_one')
        norm = lambda t: re.sub('[^a-z0-9]', '', t.lower())
        assert all(norm(' '.join(ast.literal_eval(a))) == norm(b) for a, b in zip(frame.log, frame.Content))
        frame['text'] = frame.Content
        frame['source'] = source
        frame['row_id'] = source + ':' + frame.LineID.astype(str)
        frame['group'] = frame.EventTemplate.map(digest)
        concepts = frame.concept.map(lambda s: {x.lower() for x in ast.literal_eval(s)})
        frame['target'] = concepts.map(lambda cs: [int(bool(cs & set(words))) for words in FAMILIES.values()])
        # Use the same hash-ordered template protocol, with independent held-out applications.
        groups = sorted(frame.group.unique())
        a, b = int(.6 * len(groups)), int(.8 * len(groups))
        membership = {g: ('source_test' if source in ['Zookeeper', 'OpenStack'] else
                         'train' if i < a else 'val' if i < b else 'template_test')
                      for i, g in enumerate(groups)}
        frame['split'] = frame.group.map(membership)
        tables.append(frame[['row_id', 'source', 'text', 'group', 'target', 'split']])
    full = pd.concat(tables, ignore_index=True)
    seen, selected = set(), []
    for split in ['train', 'val', 'template_test', 'source_test']:
        frame = full[full.split == split].sort_values('row_id').drop_duplicates('text')
        frame = frame[~frame.text.isin(seen)].groupby(['source', 'group'], sort=False).head(4 if split == 'train' else 8)
        selected.append(frame)
        seen.update(frame.text)
    data = pd.concat(selected, ignore_index=True)
    data.to_json(RAW / 'human_selected.jsonl', orient='records', lines=True)
    ids = data[['row_id', 'source', 'group', 'split', 'target']].copy()
    ids['text_sha256'] = data.text.map(digest)
    ids.to_csv(out / 'rows.csv', index=False)
    for a in data.split.unique():
        for b in data.split.unique():
            if a != b:
                assert not set(data[data.split == a].group) & set(data[data.split == b].group)
    audit = {'raw_rows': len(full), 'selected_rows': len(data), 'families': FAMILIES,
             'raw_positive_counts': dict(zip(FAMILIES, np.stack(full.target).sum(0).tolist())),
             'splits': {s: {'rows': len(f), 'templates': f.group.nunique(), 'sources': sorted(f.source.unique()),
                           'positive_counts': dict(zip(FAMILIES, np.stack(f.target).sum(0).tolist()))}
                        for s, f in data.groupby('split')},
             'rows_sha256': hashlib.sha256((out / 'rows.csv').read_bytes()).hexdigest(),
             'provenance': 'SemParser data/test/label/*_gt.csv human concept column only; never prediction files. '
                           'Author-defined fixed entity-family projection; does not validate operational outcome tags.',
             'alignment': 'All 12000 human token sequences match original Content after removing nonalphanumerics and case.'}
    (out / 'audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


def load_human_parts():
    return load_parts(RAW / 'human_selected.jsonl')


if __name__ == '__main__':
    prepare_human()
