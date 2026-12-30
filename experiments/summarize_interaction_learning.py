"""Audit equal-width contextual neural-product evidence, including failures."""

import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from worlds.python_worker import execute
from worlds.python_world import ARITHMETIC_KINDS,MIXED_SPLITS,target_for
from .window_learning_study import summary
from .summarize_window_learning import new_rate


def main():
    root=Path('data/runs/interaction-learning-study')
    report=json.loads((root/'report.json').read_text(encoding='utf-8'));protocol=report['protocol']
    assert sha256_file(root/'source_live_state.npz')==protocol['source_sha256']
    for name,value in json.loads((root/'source_hashes.json').read_text(encoding='utf-8')).items():assert sha256_file(name)==value
    with np.load(root/'source_live_state.npz',allow_pickle=False) as archive:original_matrix=archive['matrix_data'].copy()
    phases=['before','training','after','after_zero','after_wrong','after_drop_interactions']
    totals={v:{p:{k:dict(attempts=0,successes=0) for k in ARITHMETIC_KINDS} for p in phases} for v in ('self','context')}
    sequences={};initial={};timeouts={v:0 for v in totals};ticks={v:0 for v in totals}
    for run in report['runs']:
        seed,variant=run['seed'],run['variant'];folder=root/f'seed-{seed}'/variant
        assert run['updates']-run['initial_updates']==protocol['training_per_seed']
        with np.load(folder/'endpoint.npz',allow_pickle=False) as archive:
            assert archive['readout'].shape==(8,89) and np.isfinite(archive['readout']).all()
            np.testing.assert_array_equal(archive['matrix_data'],original_matrix)
        for phase in phases:
            if phase=='after_drop_interactions' and variant=='self':continue
            if phase=='training':
                rows=[json.loads(line) for line in (folder/'training.jsonl').read_text(encoding='utf-8').splitlines()]
                expected=protocol['training_per_seed']
            else:
                rows=json.loads((folder/f'{phase}.json').read_text(encoding='utf-8'));expected=16 if phase=='before' else 32
            assert len(rows)==expected and summary(rows)==run[phase]
            assert all(sum(r['task']==k for r in rows)==expected//4 for k in ARITHMETIC_KINDS)
            sequences[(seed,variant,phase)]=[(r['task'],r['examples']) for r in rows]
            if phase=='before':initial[(seed,variant)]=[r['program'] for r in rows]
            for row in rows:
                assert all(y==target_for(row['task'],x) for x,y in row['examples'])
                assert row['simulation_steps']==36+12*len(row['program']) and np.isfinite(row['reward'])
                ticks[variant]+=row['simulation_steps'];timeouts[variant]+=int(row['status']=='timeout' or row['hidden_status']=='timeout')
                if phase=='training':assert row['hidden_success'] is None and row['hidden_status'] is None
                else:
                    assert row['metrics']=={}
                    if row['hidden_status']!='timeout':
                        values=execute(row['program'],list(MIXED_SPLITS['heldout'][2]),16)
                        success=all(v['status']=='ok' and v['output']==target_for(row['task'],x)
                                    for v,x in zip(values,MIXED_SPLITS['heldout'][2]))
                        assert success==row['hidden_success']
                item=totals[variant][phase][row['task']];item['attempts']+=1
                item['successes']+=int(row['success'] if phase=='training' else row['hidden_success'])
    for seed in protocol['seeds']:
        assert initial[(seed,'self')]==initial[(seed,'context')]
        for phase in phases[:-1]:assert sequences[(seed,'self',phase)]==sequences[(seed,'context',phase)]
        for variant in ('self','context'):
            after=sequences[(seed,variant,'after')]
            assert sequences[(seed,variant,'before')]==after[:16]
            for phase in ('after_zero','after_wrong'):assert sequences[(seed,variant,phase)]==after
        assert sequences[(seed,'context','after_drop_interactions')]==sequences[(seed,'context','after')]
    candidate,control=totals['context'],totals['self']
    components=dict(new_task_threshold=all(candidate['after'][k]['successes']/candidate['after'][k]['attempts']>=.25
                                           for k in ARITHMETIC_KINDS[1:]),
                    beats_self=new_rate(candidate['after'])>new_rate(control['after']),
                    learning_gain=new_rate(candidate['after'])>new_rate(candidate['before']),
                    interventions_below_live=all(new_rate(candidate['after'])>new_rate(candidate[p])
                                                 for p in ('after_zero','after_wrong','after_drop_interactions')),
                    identity_retained=candidate['after']['identity']['successes']>=control['after']['identity']['successes'],
                    no_timeouts=not any(timeouts.values()))
    result=dict(status='audited',totals=totals,simulation_ticks=ticks,timeouts=timeouts,components=components,
                candidate_gate_passed=all(components.values()),automatic_promotion=False)
    output=Path('data/analysis');(output/'interaction_learning_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# Nöral sinyal etkileşimleriyle ödülle öğrenme','',
           'Her iki koşulda 24 geçmiş özelliği + 64 çarpım özelliği, toplam 88 giriş. Self: mevcut×mevcut; context: mevcut×ilk. Üç seçim seed’i, aynı kaynak kopyası, başlangıç politikası, örnekler ve 128 eğitim/seed.','',
           '| Temsil / aşama | identity | artırma | azaltma | iki kat |','|---|---:|---:|---:|---:|']
    for variant in ('self','context'):
        for phase in phases:
            if variant=='self' and phase=='after_drop_interactions':continue
            cells=' | '.join(f"{totals[variant][phase][k]['successes']}/{totals[variant][phase][k]['attempts']}" for k in ARITHMETIC_KINDS)
            lines.append(f'| {variant} / {phase} | {cells} |')
    lines+=['',f"Yeni görevler: self {new_rate(control['after']):.1%}, context {new_rate(candidate['after']):.1%}.",
            f"Önceden yazılan geçiş eşiği: {'geçti' if result['candidate_gate_passed'] else 'geçmedi'}. `{components}`.",
            f"Timeout: `{timeouts}`; gerçek tick toplamları `{ticks}`. Context toplamı ek müdahale içerir.",'',
            '## Yorum ve sınırlar','',
            '- Çarpımlar sadece ölçülen nöral özelliklerden hesaplanır. Görev etiketi, ham gözlem, gizli hedef ve hazır program politikaya verilmez. Yeni ağırlıklar sıfır, eski ağırlık/bias ve öğrenme sayacı korunur.',
            '- Kontrol parametre sayısını eşler; özellik normları ve optimizasyon dinamikleri farklı olabilir. Context katkısı ayrıca son 64 kanalı kapatarak ölçülür; ilk 24 geçmiş kanalı korunur. Sıfır müdahalesi tüm 88 kanalı kapatır.',
            '- İfade müfredatı OUTPUT/STOP için sözdizimi desteğidir; öğrenilmiş seçim değildir. İç connectome ağırlıkları sabit, yalnız readout ödülle güncellenir. Gizli testler eğitimde kullanılmadı.',
            '- İlk tanısal ridge ölçümünde context konum 1’de 126/240, history 132/240; konum 2’de context 108/240, history 121/240 oldu. Tanısal üstünlük gösterilmedi. Kod üretimi ayrı ölçümdür; heldout verileriyle özellik veya alpha ayarlanmadı.',
            '- Üç seed sınırlı bir araştırma ölçümüdür. Endpoint 8×89 araştırma ağırlıklarıdır, canlı 8×9 modele doğrudan yüklenemez; tam canlı oturum geri yükleme dosyası değildir. Otomatik terfi yok.','',
            '## Denetim','',
            'Kaynak/kod hash’leri, aynı başlangıç programları, eşlenmiş örnek/kontroller, tick/sayaçlar, değişmeyen connectome ve sonlu 8×89 ağırlıklar; gizli sonuçlar yeniden yürütüldü.',
            'Toplam 768 eğitim ve 768 değerlendirme. Ham kayıtlar `data/runs/interaction-learning-study/`.']
    (output/'interaction_learning_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
