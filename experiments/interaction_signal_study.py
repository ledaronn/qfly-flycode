"""Fixed diagnostics for contextual versus current-only neural products."""

import json
from pathlib import Path

from flycore.neural_history import NeuralHistory
from flycore.neural_interactions import interaction_features
from .output_signal_study import scores


def main():
    root=Path('data/runs/output-signal-study');runs=[]
    for seed in (1701,1702,1703):
        rows=json.loads((root/f'seed-{seed}.json').read_text(encoding='utf-8'))
        states={}
        for row in rows:
            key=(row['split'],row['block'],row['task'])
            if row['position']==0:states[key]=NeuralHistory()
            state=states[key];assert state.steps==row['position']
            state.push(row['smooth_8'])
            row['history']=state.features().tolist()
            for mode in ('self','context'):row[mode]=interaction_features(state,mode).tolist()
        runs.append(dict(seed=seed,positions={str(p):{k:scores(rows,k,p) for k in ('history','self','context')}
                                              for p in range(3)}))
    result=dict(diagnostic_only=True,classifier='train-standardized ridge alpha=1',runs=runs)
    Path('data/analysis/interaction_signal_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({p:{k:sum(r['positions'][p][k]['correct'] for r in runs) for k in ('history','self','context')}
                     for p in ('0','1','2')}))


if __name__=='__main__':main()
