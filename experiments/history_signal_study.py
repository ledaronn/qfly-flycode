"""Probe neural context on existing matched windows; no new actor training."""

import json
from pathlib import Path

from flycore.connectome_data import sha256_file
from flycore.neural_history import NeuralHistory
from .output_signal_study import scores


def main():
    root = Path('data/runs/output-signal-study')
    records = []
    for seed in (1701,1702,1703):
        rows = json.loads((root/f'seed-{seed}.json').read_text(encoding='utf-8'))
        states = {}
        for row in rows:
            key = (row['split'],row['block'],row['task'])
            if row['position']==0:states[key] = NeuralHistory()
            history = states[key]
            assert history.steps==row['position']
            history.push(row['smooth_8'])
            row['history'] = history.features().tolist()
            row['repeat'] = history.features('repeat').tolist()
        records.append(dict(seed=seed,positions={str(p):{k:scores(rows,k,p)
                             for k in ('smooth_8','repeat','history')} for p in range(3)}))
    result = dict(diagnostic_only=True,source_report_sha256=sha256_file(root/'report.json'),
                  mode='current + previous + first neural features; reset per program',runs=records)
    output = Path('data/analysis/history_signal_summary.json')
    output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({p:{k:sum(r['positions'][p][k]['correct'] for r in records)
                       for k in ('smooth_8','repeat','history')} for p in ('0','1','2')}))


if __name__=='__main__':main()
