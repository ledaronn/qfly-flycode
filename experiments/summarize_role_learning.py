"""Audit paired position routing, full own-trace update replay and controls."""

import inspect
import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from flycore.readout import RewardReadout
from flycore.reward_diagnostics import record_trace
from flycore.role_readout import expand_role_readout,role_features
from worlds.python_worker import ACTIONS,execute
from worlds.python_world import ARITHMETIC_KINDS,MIXED_SPLITS,target_for
from .window_learning_study import summary
from .summarize_window_learning import new_rate


def main():
    root=Path('data/runs/role-learning-study')
    report=json.loads((root/'report.json').read_text(encoding='utf-8'));protocol=report['protocol']
    assert report['status']=='completed' and not protocol['automatic_promotion']
    assert sha256_file(root/'source_live_state.npz')==protocol['source_sha256']
    for name,value in json.loads((root/'source_hashes.json').read_text(encoding='utf-8')).items():assert sha256_file(name)==value
    with np.load(root/'source_live_state.npz',allow_pickle=False) as archive:
        matrix=archive['matrix_data'].copy();source=json.loads(str(archive['metadata']))
        source_weights=archive['readout_weights'].copy()
    settings={k:v for k,v in source['readout'].items() if k in inspect.signature(RewardReadout).parameters}
    source_policy=RewardReadout(8,8,**settings)
    source_policy.weights[:]=source_weights;source_policy.baseline=source['readout']['baseline']
    source_policy.updates=source['readout']['updates'];source_policy.temperature=2
    source_policy.entropy_bonus=.05;source_policy.warmup_updates=0
    phases=['before','training','after','after_zero','after_wrong','after_swap']
    totals={v:{p:{k:dict(attempts=0,successes=0) for k in ARITHMETIC_KINDS} for p in phases} for v in ('shared','roles')}
    sequences={};initial={};timeouts={v:0 for v in totals};train_count=eval_count=0;reconstruction=[]
    assert len(report['runs'])==len({(r['seed'],r['variant']) for r in report['runs']})==6
    for run in report['runs']:
        seed,variant=run['seed'],run['variant'];folder=root/f'seed-{seed}'/variant
        assert run['initial_updates']==source_policy.updates and run['updates']==source_policy.updates+128
        with np.load(folder/'endpoint.npz',allow_pickle=False) as archive:
            endpoint_weights=archive['readout'].copy()
            assert endpoint_weights.shape==(8,19) and np.isfinite(endpoint_weights).all()
            assert not endpoint_weights[:,-1].any()
            np.testing.assert_array_equal(archive['matrix_data'],matrix)
            endpoint=json.loads(str(archive['metadata']))
            assert endpoint['updates']==run['updates'] and not endpoint['include_bias']
            assert endpoint['episodes']==source['agent']['episodes_completed']+128
        policy=expand_role_readout(source_policy,variant)
        if variant=='shared':np.testing.assert_array_equal(endpoint_weights[:,:9],endpoint_weights[:,9:18])
        for phase in phases:
            if variant=='shared' and phase=='after_swap':continue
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
                assert len(row['program']) in (3,5) and row['simulation_steps']==36+12*len(row['program'])
                assert np.isfinite(row['reward'])
                timeouts[variant]+=int(row['status']=='timeout' or row['hidden_status']=='timeout')
                if phase=='training':
                    assert row['hidden_success'] is None and row['hidden_status'] is None
                    np.testing.assert_allclose(row['baseline_before'],policy.baseline,rtol=0,atol=1e-12)
                    assert len(row['trace'])==len(row['program'])
                    trace=[]
                    for i,(state,token) in enumerate(zip(row['trace'],row['program'])):
                        assert state['position']==i and ACTIONS[state['action']]==token
                        expected_features=role_features(state['activity'],i,variant)
                        np.testing.assert_array_equal(state['features'],expected_features)
                        np.testing.assert_allclose(np.linalg.norm(expected_features),np.linalg.norm(np.r_[state['activity'],1.]),rtol=0,atol=1e-12)
                        trace.append(dict(activity=state['features'],mask=state['mask'],action=state['action']))
                    policy=record_trace(policy,trace);metrics=policy.update(row['reward'])
                    for key,value in metrics.items():
                        np.testing.assert_allclose(row['metrics'][key],value,rtol=0,atol=1e-10)
                else:
                    assert row['metrics']=={}
                    if row['hidden_status']!='timeout':
                        values=execute(row['program'],list(MIXED_SPLITS['heldout'][2]),16)
                        success=all(v['status']=='ok' and v['output']==target_for(task,x) for v,x in zip(values,MIXED_SPLITS['heldout'][2]))
                        assert success==row['hidden_success']
                item=totals[variant][phase][task];item['attempts']+=1
                item['successes']+=int(row['success'] if phase=='training' else row['hidden_success'])
        difference=float(np.max(np.abs(policy.weights-endpoint_weights)))
        np.testing.assert_allclose(policy.weights,endpoint_weights,rtol=0,atol=1e-10)
        np.testing.assert_allclose(policy.baseline,endpoint['baseline'],rtol=0,atol=1e-12)
        assert policy.updates==endpoint['updates']
        reconstruction.append(dict(seed=seed,variant=variant,endpoint_max_difference=difference))
    for seed in protocol['seeds']:
        assert initial[(seed,'shared')]==initial[(seed,'roles')]
        for phase in phases[:-1]:assert sequences[(seed,'shared',phase)]==sequences[(seed,'roles',phase)]
        for variant in protocol['variants']:
            after=sequences[(seed,variant,'after')]
            assert sequences[(seed,variant,'before')]==after[:16]
            for phase in ('after_zero','after_wrong'):assert sequences[(seed,variant,phase)]==after
        assert sequences[(seed,'roles','after_swap')]==sequences[(seed,'roles','after')]
    assert train_count==768 and eval_count==768
    candidate,control=totals['roles'],totals['shared']
    components=dict(new_task_threshold=all(candidate['after'][k]['successes']/candidate['after'][k]['attempts']>=.25 for k in ARITHMETIC_KINDS[1:]),
        beats_shared=new_rate(candidate['after'])>new_rate(control['after']),learning_gain=new_rate(candidate['after'])>new_rate(candidate['before']),
        interventions_below_live=all(new_rate(candidate['after'])>new_rate(candidate[p]) for p in ('after_zero','after_wrong','after_swap')),
        identity_retained=candidate['after']['identity']['successes']>=control['after']['identity']['successes'],no_timeouts=not any(timeouts.values()))
    result=dict(status='audited',totals=totals,timeouts=timeouts,components=components,reconstruction=reconstruction,
        training_episodes=train_count,evaluation_episodes=eval_count,candidate_gate_passed=all(components.values()),automatic_promotion=False)
    output=Path('data/analysis');(output/'role_learning_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# Karar konumuna göre ayrı readout ile ödüllü öğrenme','',
        'İlk karar / sonraki kararlar için iki ağırlık bloğu (roles), aynı tensor boyutunda ortak kontrolle (shared) karşılaştırıldı. Üç seed, aynı kaynak 200 güncellemeli model, 128 eğitim/seed; toplam 768 eğitim ve 768 değerlendirme.','',
        '| Yöntem / aşama | identity | artırma | azaltma | iki kat |','|---|---:|---:|---:|---:|']
    for variant in protocol['variants']:
        for phase in phases:
            if variant=='shared' and phase=='after_swap':continue
            cells=' | '.join(f"{totals[variant][phase][k]['successes']}/{totals[variant][phase][k]['attempts']}" for k in ARITHMETIC_KINDS)
            lines.append(f'| {variant} / {phase} | {cells} |')
    lines+=['',f"Yeni görev başarısı: shared {new_rate(control['after']):.1%}, roles {new_rate(candidate['after']):.1%}.",
        f"Önceden belirlenen geçiş eşiği: {'geçti' if result['candidate_gate_passed'] else 'geçmedi'}. `{components}`.",f"Timeout: `{timeouts}`.",'',
        '## Kontrol ve sınırlar','',
        '- İki koşulun başlangıç komut olasılıkları ve özellik normları eşit; ilk programlar aynı. Shared iki özdeş bloğu √2 ile ölçekler, roles yalnız ilgili bloğu açar. Shared bloklar redundant/tied, roles karar konumuna göre ayrı davranabilir: tensor boyutu eşitliği etkin kapasite eşitliği değildir. Ortak norm kırpması farklı gradyan toplamlarından etkilenebilir.',
        '- İlk karar ayrılır; operand dışındaki sonraki kararlar da ikinci bloğu kullanır. Bu bütün dil için ayrı karar başlıkları değildir. Sıfır kontrolü nöral kanalları kapatır, yönlendirilmiş bias açıktır. Swap değerlendirmesi başlıkları değiştirir, sinir dinamiklerini değiştirmez.',
        '- Yönlendirme program içindeki karar sayısından gelir; görev etiketi, hedef program veya yerel alternatif puanları actor girdisine/eğitimine eklenmedi. Gizli testler değerlendirme içindir. İç connectome sabit, yalnız readout ödülle güncellenir. Tek bir bölüm reward/baseline kullanıldı; öz-pekiştirme kapalı.',
        '- Üç seed ve küçük aritmetik ailesiyle sınırlıdır. 18 girişli araştırma endpoint, canlı 8 girişli modelin tam oturum checkpoint’i değildir; yönlendirme protokolü olmadan yorumlanamaz. Otomatik terfi yok.','',
        '## Denetim','',
        'Kod/kaynak hashleri, eşlenmiş örnekler, tick/sayaçlar, bias kapsamı, sabit connectome ve sonlu 8×19 ağırlıklar doğrulandı. 768 güncelleme kendi kayıtlı özellik/maske/seçimlerinden yeniden kuruldu; endpoint ağırlık/baseline/sayaçları eşleşti. Gizli sonuçlar tekrar yürütüldü.',
        f"Endpoint yeniden kurma farkları: `{reconstruction}`.",
        'Ham kayıtlar `data/runs/role-learning-study/`; özet `data/analysis/role_learning_summary.json`.']
    (output/'role_learning_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
