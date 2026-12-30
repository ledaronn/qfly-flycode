"""Audit paired task reward references, including signed failures and controls."""

import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from worlds.python_worker import execute
from worlds.python_world import ARITHMETIC_KINDS,MIXED_SPLITS,target_for
from .window_learning_study import summary
from .summarize_window_learning import new_rate


def main():
    root=Path('data/runs/task-critic-study')
    report=json.loads((root/'report.json').read_text(encoding='utf-8'));protocol=report['protocol']
    assert report['status']=='completed' and not protocol['automatic_promotion']
    assert sha256_file(root/'source_live_state.npz')==protocol['source_sha256']
    for name,value in json.loads((root/'source_hashes.json').read_text(encoding='utf-8')).items():
        assert sha256_file(name)==value
    with np.load(root/'source_live_state.npz',allow_pickle=False) as archive:
        matrix=archive['matrix_data'].copy();source=json.loads(str(archive['metadata']))
    initial_baseline=source['readout']['baseline'];initial_updates=source['readout']['updates']
    phases=['before','training','after','after_zero','after_wrong']
    totals={v:{p:{k:dict(attempts=0,successes=0) for k in ARITHMETIC_KINDS} for p in phases}
            for v in protocol['variants']}
    sequences={};initial={};timeouts={v:0 for v in totals};relative_failures={v:0 for v in totals}
    train_count=eval_count=0
    assert len(report['runs'])==6
    for run in report['runs']:
        seed,variant=run['seed'],run['variant'];folder=root/f'seed-{seed}'/variant
        assert run['initial_updates']==initial_updates and run['updates']==initial_updates+128
        with np.load(folder/'endpoint.npz',allow_pickle=False) as archive:
            assert archive['readout'].shape==(8,9) and np.isfinite(archive['readout']).all()
            np.testing.assert_array_equal(archive['matrix_data'],matrix)
            endpoint=json.loads(str(archive['metadata']))
            assert endpoint['updates']==initial_updates+128
            assert endpoint['episodes']==source['agent']['episodes_completed']+128
        baseline=initial_baseline;banks=dict.fromkeys(ARITHMETIC_KINDS,initial_baseline)
        counts=dict.fromkeys(ARITHMETIC_KINDS,0)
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
                task=row['task']
                assert all(y==target_for(task,x) for x,y in row['examples'])
                assert len(row['program']) in (3,5)
                assert row['simulation_steps']==36+12*len(row['program']) and np.isfinite(row['reward'])
                timeouts[variant]+=int(row['status']=='timeout' or row['hidden_status']=='timeout')
                if phase=='training':
                    assert row['hidden_success'] is None and row['hidden_status'] is None
                    reference=baseline if variant=='global' else banks[task]
                    np.testing.assert_allclose(row['baseline_before'],reference,rtol=0,atol=1e-12)
                    advantage=row['reward']-reference
                    np.testing.assert_allclose(row['metrics']['advantage'],advantage,rtol=0,atol=1e-12)
                    baseline=reference+.05*advantage
                    relative_failures[variant]+=int(not row['success'] and row['reward']<0 and advantage>0)
                    if variant=='per_task':
                        assert row['metrics']['critic_task']==task
                        np.testing.assert_allclose(row['metrics']['critic_baseline_after'],baseline,rtol=0,atol=1e-12)
                        banks[task]=baseline;counts[task]+=1
                else:
                    assert row['metrics']=={}
                    if row['hidden_status']!='timeout':
                        values=execute(row['program'],list(MIXED_SPLITS['heldout'][2]),16)
                        success=all(v['status']=='ok' and v['output']==target_for(task,x)
                                    for v,x in zip(values,MIXED_SPLITS['heldout'][2]))
                        assert success==row['hidden_success']
                item=totals[variant][phase][task];item['attempts']+=1
                item['successes']+=int(row['success'] if phase=='training' else row['hidden_success'])
        np.testing.assert_allclose(endpoint['baseline'],baseline,rtol=0,atol=1e-12)
        if variant=='per_task':
            critic=json.loads((folder/'critic.json').read_text(encoding='utf-8'))
            assert critic['format']=='task-reward-reference-v1' and critic['rate']==.05
            assert critic['counts']==counts==dict.fromkeys(ARITHMETIC_KINDS,32)
            for task in ARITHMETIC_KINDS:
                np.testing.assert_allclose(critic['baselines'][task],banks[task],rtol=0,atol=1e-12)
    for seed in protocol['seeds']:
        assert initial[(seed,'global')]==initial[(seed,'per_task')]
        for phase in phases:assert sequences[(seed,'global',phase)]==sequences[(seed,'per_task',phase)]
        for variant in protocol['variants']:
            after=sequences[(seed,variant,'after')]
            assert sequences[(seed,variant,'before')]==after[:16]
            for phase in ('after_zero','after_wrong'):assert sequences[(seed,variant,phase)]==after
    assert train_count==768 and eval_count==672
    candidate,control=totals['per_task'],totals['global']
    components=dict(new_task_threshold=all(candidate['after'][k]['successes']/candidate['after'][k]['attempts']>=.25
                                           for k in ARITHMETIC_KINDS[1:]),
                    beats_global=new_rate(candidate['after'])>new_rate(control['after']),
                    learning_gain=new_rate(candidate['after'])>new_rate(candidate['before']),
                    interventions_below_live=all(new_rate(candidate['after'])>new_rate(candidate[p])
                                                 for p in ('after_zero','after_wrong')),
                    identity_retained=candidate['after']['identity']['successes']>=control['after']['identity']['successes'],
                    no_timeouts=not any(timeouts.values()))
    result=dict(status='audited',totals=totals,timeouts=timeouts,components=components,
                negative_reward_positive_advantage_failures=relative_failures,
                training_episodes=train_count,evaluation_episodes=eval_count,
                candidate_gate_passed=all(components.values()),automatic_promotion=False)
    output=Path('data/analysis');(output/'task_critic_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# Görev bazında ödül referansı karşılaştırması','',
           'Üç seed, aynı 200 güncellemeli kaynak model, aynı örnekler ve başlangıç politikası. Global tek hareketli ortalama; per_task dört ayrı ortalama. Her ikisinde oran %5, başlangıç referansı aynı. 128 eğitim/seed; toplam 768 eğitim ve 672 değerlendirme.','',
           '| Yöntem / aşama | identity | artırma | azaltma | iki kat |','|---|---:|---:|---:|---:|']
    for variant in protocol['variants']:
        for phase in phases:
            cells=' | '.join(f"{totals[variant][phase][k]['successes']}/{totals[variant][phase][k]['attempts']}" for k in ARITHMETIC_KINDS)
            lines.append(f'| {variant} / {phase} | {cells} |')
    lines+=['',f"Yeni görevler: global {new_rate(control['after']):.1%}, per_task {new_rate(candidate['after']):.1%}.",
            f"Önceden belirlenen geçiş eşiği: {'geçti' if result['candidate_gate_passed'] else 'geçmedi'}. `{components}`.",
            f"Negatif puan fakat pozitif göreli advantage alan başarısız programlar: `{relative_failures}`. Timeout: `{timeouts}`.",'',
            'Görev adı yalnız program tamamlandıktan sonra eğitim ödülünün referansını seçmek için kullanıldı. Actor özellikleri, maske ve dağılımında görev etiketi yok. Gizli testler eğitimde kullanılmadı; ödül/ceza miktarı aynı, yalnız referans değişti. İç connectome sabit, readout ödülle güncellendi.',
            'Ayrı referanslar, görevler arası ortak actor ağırlıklarını ayırmaz ve negatif puanın göreli olarak pekişmesini tamamen engellemez. Üç seed ve küçük görev ailesi genel Python kodlama becerisini kanıtlamaz. İfade müfredatı OUTPUT/STOP için sözdizimi desteğidir.',
            'Kaynak/kod hashleri, ilk programların eşitliği, görev/örnek eşleşmeleri, tüm reward/advantage hesapları, critic sayaçları, endpoint baseline/ağırlıkları ve sabit connectome denetlendi. Gizli sonuçlar tekrar yürütüldü.',
            'Critic durumu ayrı `critic.json` dosyasındadır; endpoint tek başına bu araştırma eğitimini sürdürmek için yeterli değildir. Canlı UI oturumuna aktarım veya otomatik terfi yapılmadı.','',
            'Ham kayıtlar `data/runs/task-critic-study/`; özet `data/analysis/task_critic_summary.json`.']
    (output/'task_critic_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
