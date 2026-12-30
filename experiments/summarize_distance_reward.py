"""Audit reward shaping, own-trace replay and heldout shortcut diagnostics."""

import inspect
import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.readout import RewardReadout
from flycore.reward_diagnostics import record_trace
from worlds.distance_reward import shape_evaluation
from worlds.evaluator import Evaluation
from worlds.python_worker import ACTIONS,execute
from worlds.python_world import ARITHMETIC_KINDS,MIXED_SPLITS,target_for
from .window_learning_study import summary
from .summarize_window_learning import new_rate


def assess(results,task,inputs):
    valid=all(r['status'] in ('ok','no_output') for r in results)
    executable=all(r['status']=='ok' for r in results)
    passed=sum(r['status']=='ok' and r['output']==target_for(task,x) for r,x in zip(results,inputs))
    fraction=passed/len(inputs);success=passed==len(inputs)
    status=next((r['status'] for r in results if r['status']!='ok'),'ok')
    reward=1. if success else -1. if status=='timeout' else -.75 if not valid else -.1-.4*(1-fraction)
    return Evaluation(valid,executable,passed,len(inputs),fraction,0.,success,reward,status,
                      sum(r['steps'] for r in results),tuple(results))


def main():
    root=Path('data/runs/distance-reward-study')
    report=json.loads((root/'report.json').read_text(encoding='utf-8'));protocol=report['protocol']
    assert report['status']=='completed' and not protocol['automatic_promotion']
    assert sha256_file(root/'source_live_state.npz')==protocol['source_sha256']
    for name,value in json.loads((root/'source_hashes.json').read_text(encoding='utf-8')).items():assert sha256_file(name)==value
    with np.load(root/'source_live_state.npz',allow_pickle=False) as archive:
        matrix=archive['matrix_data'].copy();source=json.loads(str(archive['metadata']));weights=archive['readout_weights'].copy()
    settings={k:v for k,v in source['readout'].items() if k in inspect.signature(RewardReadout).parameters}
    source_policy=RewardReadout(8,8,**settings);source_policy.weights[:]=weights
    source_policy.baseline=source['readout']['baseline'];source_policy.updates=source['readout']['updates']
    source_policy.temperature=2;source_policy.entropy_bonus=.05;source_policy.warmup_updates=0
    phases=['before','training','after','after_zero','after_wrong']
    totals={v:{p:{k:dict(attempts=0,successes=0) for k in ARITHMETIC_KINDS} for p in phases} for v in protocol['variants']}
    diagnostics={v:{p:dict(attempts=0,constant_outputs=0,identity_on_new_tasks=0,proximity_sum=0.,absolute_error_sum=0.,executable=0)
                    for p in phases if p!='training'} for v in totals}
    sequences={};initial={};timeouts={v:0 for v in totals};reconstruction=[];bonuses=[]
    train_count=eval_count=0
    assert len(report['runs'])==len({(r['seed'],r['variant']) for r in report['runs']})==6
    for run in report['runs']:
        seed,variant=run['seed'],run['variant'];folder=root/f'seed-{seed}'/variant
        assert run['initial_updates']==source_policy.updates and run['updates']==source_policy.updates+128
        policy=copy_policy(source_policy)
        with np.load(folder/'endpoint.npz',allow_pickle=False) as archive:
            endpoint_weights=archive['readout'].copy();endpoint=json.loads(str(archive['metadata']))
            assert endpoint_weights.shape==(8,9) and np.isfinite(endpoint_weights).all()
            np.testing.assert_array_equal(archive['matrix_data'],matrix)
            assert endpoint['episodes']==source['agent']['episodes_completed']+128
        for phase in phases:
            if phase=='training':
                rows=[json.loads(line) for line in (folder/'training.jsonl').read_text(encoding='utf-8').splitlines()]
                expected=protocol['training_per_seed'];train_count+=len(rows)
            else:
                rows=json.loads((folder/f'{phase}.json').read_text(encoding='utf-8'))
                expected=16 if phase=='before' else 32;eval_count+=len(rows)
            assert len(rows)==expected and summary(rows)==run[phase]
            assert all(sum(r['task']==k for r in rows)==expected//4 for k in ARITHMETIC_KINDS)
            sequences[(seed,variant,phase)]=[(r['task'],r['examples']) for r in rows]
            if phase=='before':initial[(seed,variant)]=[r['program'] for r in rows]
            for row in rows:
                task=row['task'];assert all(y==target_for(task,x) for x,y in row['examples'])
                assert len(row['program']) in (3,5) and row['simulation_steps']==36+12*len(row['program'])
                timeouts[variant]+=int(row['status']=='timeout' or row['hidden_status']=='timeout')
                if phase=='training':
                    inputs=list(MIXED_SPLITS['train'][1]);results=row['results']
                    if row['status']!='timeout':assert results==execute(row['program'],inputs,16)
                    base=assess(results,task,inputs)
                    evaluation=shape_evaluation(base,[(x,target_for(task,x)) for x in inputs]) if variant=='distance' else base
                    assert evaluation.success==row['success'] and evaluation.status==row['status']
                    np.testing.assert_allclose(evaluation.reward,row['reward'],rtol=0,atol=1e-12)
                    np.testing.assert_allclose(evaluation.output_proximity,row['output_proximity'],rtol=0,atol=1e-12)
                    assert row['reward']==1 if row['success'] else row['reward']<0
                    if variant=='distance':bonuses.append(row['reward']-base.reward)
                    assert row['hidden_success'] is None and row['hidden_status'] is None
                    np.testing.assert_allclose(row['baseline_before'],policy.baseline,rtol=0,atol=1e-12)
                    assert len(row['trace'])==len(row['program'])
                    for state,token in zip(row['trace'],row['program']):assert ACTIONS[state['action']]==token
                    policy=record_trace(policy,row['trace']);metrics=policy.update(row['reward'])
                    for key,value in metrics.items():np.testing.assert_allclose(row['metrics'][key],value,rtol=0,atol=1e-10)
                else:
                    assert row['metrics']=={}
                    inputs=list(MIXED_SPLITS['heldout'][2]);results=execute(row['program'],inputs,16)
                    measured=assess(results,task,inputs)
                    if row['hidden_status']!='timeout':assert measured.success==row['hidden_success']
                    item=diagnostics[variant][phase];item['attempts']+=1
                    if measured.executable:
                        outputs=[r['output'] for r in results];errors=[abs(y-target_for(task,x)) for y,x in zip(outputs,inputs)]
                        item['executable']+=1;item['constant_outputs']+=int(len(set(outputs))==1)
                        item['identity_on_new_tasks']+=int(task!='identity' and outputs==inputs)
                        item['absolute_error_sum']+=sum(errors)/len(errors)
                        item['proximity_sum']+=sum(1/(1+e) for e in errors)/len(errors)
                item=totals[variant][phase][task];item['attempts']+=1
                item['successes']+=int(row['success'] if phase=='training' else row['hidden_success'])
        difference=float(np.max(np.abs(policy.weights-endpoint_weights)))
        np.testing.assert_allclose(policy.weights,endpoint_weights,rtol=0,atol=1e-10)
        np.testing.assert_allclose(policy.baseline,endpoint['baseline'],rtol=0,atol=1e-12)
        assert policy.updates==endpoint['updates']==run['updates']
        reconstruction.append(dict(seed=seed,variant=variant,endpoint_max_difference=difference))
    for seed in protocol['seeds']:
        assert initial[(seed,'original')]==initial[(seed,'distance')]
        for phase in phases:assert sequences[(seed,'original',phase)]==sequences[(seed,'distance',phase)]
        for variant in protocol['variants']:
            after=sequences[(seed,variant,'after')]
            assert sequences[(seed,variant,'before')]==after[:16]
            for phase in ('after_zero','after_wrong'):assert sequences[(seed,variant,phase)]==after
    assert train_count==768 and eval_count==672 and 0<=min(bonuses)<=max(bonuses)<=.1+1e-12
    candidate,control=totals['distance'],totals['original']
    components=dict(new_task_threshold=all(candidate['after'][k]['successes']/candidate['after'][k]['attempts']>=.25 for k in ARITHMETIC_KINDS[1:]),
        beats_original=new_rate(candidate['after'])>new_rate(control['after']),learning_gain=new_rate(candidate['after'])>new_rate(candidate['before']),
        interventions_below_live=all(new_rate(candidate['after'])>new_rate(candidate[p]) for p in ('after_zero','after_wrong')),
        identity_retained=candidate['after']['identity']['successes']>=control['after']['identity']['successes'],
        constant_outputs_not_increased=diagnostics['distance']['after']['constant_outputs']<=diagnostics['original']['after']['constant_outputs'],no_timeouts=not any(timeouts.values()))
    for variant in diagnostics:
        for phase,item in diagnostics[variant].items():
            n=item['executable'];item['mean_absolute_error']=item.pop('absolute_error_sum')/n if n else None
            item['mean_proximity']=item.pop('proximity_sum')/n if n else None
    result=dict(status='audited',totals=totals,diagnostics=diagnostics,timeouts=timeouts,components=components,
        reconstruction=reconstruction,bonus_min=min(bonuses),bonus_max=max(bonuses),training_episodes=train_count,
        evaluation_episodes=eval_count,candidate_gate_passed=all(components.values()),automatic_promotion=False)
    output=Path('data/analysis');(output/'distance_reward_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# Çıktı uzaklığıyla sınırlı ödül karşılaştırması','',
        'Üç seed, aynı 200 güncellemeli kaynak, 128 eğitim/seed; toplam 768 eğitim ve 672 değerlendirme. Hatalı çalışan programlara yalnız eğitim testlerinde en fazla +0,1 yakınlık bonusu; yanlış ödül negatif, tam başarı 1, invalid/çıktısız/timeout cezası aynı.','',
        '| Yöntem / aşama | identity | artırma | azaltma | iki kat |','|---|---:|---:|---:|---:|']
    for variant in protocol['variants']:
        for phase in phases:
            cells=' | '.join(f"{totals[variant][phase][k]['successes']}/{totals[variant][phase][k]['attempts']}" for k in ARITHMETIC_KINDS)
            lines.append(f'| {variant} / {phase} | {cells} |')
    lines+=['',f"Yeni görevler: original {new_rate(control['after']):.1%}, distance {new_rate(candidate['after']):.1%}.",
        f"Önceden belirlenen eşik: {'geçti' if result['candidate_gate_passed'] else 'geçmedi'}. `{components}`.",
        f"Normal heldout davranışları: original `{diagnostics['original']['after']}`, distance `{diagnostics['distance']['after']}`.",
        f"Timeout `{timeouts}`; gözlenen bonus aralığı {min(bonuses):.6f}..{max(bonuses):.6f}.",'',
        '- Ortalama hata/yakınlık aynı gizli testlerde dış ölçümdür; öğrenmeye verilmedi. Sabit çıktı beş ayrı gizli girdide aynı çıktıdır. Yeni görevlerde identity davranışı yanlış da olsa ayrıca kaydedildi. Hata azalması tam doğru program üretimini kanıtlamaz.',
        '- Shaped reward önceki-ödül nöral geri bildirimine de girer; yalnız gradient ölçeği müdahalesi değildir. Değerlendirme her koşulda eski evaluator/ödül ile yapıldı. Eğitim ödülü ortalamaları doğrudan başarı karşılaştırması olarak yorumlanmamalıdır.',
        '- İç connectome sabit, sekiz ölçülmüş nöral özellik ve aynı actor başlangıcı korundu. Görev etiketi/ham hedefler actor girdisine eklenmedi, hazır alternatif program eğitimi ve öz-pekiştirme yok. Üç seed ve küçük aritmetik ailesi genel Python becerisini kanıtlamaz.',
        '- Kod/kaynak hashleri, ilk programlar, eşlenmiş görev/örnek/kontroller, worker sonuçları ve şekillendirme sınırları doğrulandı. 768 güncelleme kendi izlerinden yeniden hesaplandı; altı endpoint ağırlık/baseline/sayaçları eşleşti. Gizli sonuçlar yeniden yürütüldü.',
        '- Araştırma endpoint’i tam canlı oturum checkpoint’i değildir. Otomatik aktarım yok; ana kayıt korunur.','',
        'Ham kayıtlar `data/runs/distance-reward-study/`; özet `data/analysis/distance_reward_summary.json`.']
    (output/'distance_reward_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


def copy_policy(policy):
    import copy
    return copy.deepcopy(policy)


if __name__=='__main__':main()
