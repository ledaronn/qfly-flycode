"""Audit neural-context learning and paired interventions without promotion."""

import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from worlds.python_worker import execute
from worlds.python_world import ARITHMETIC_KINDS,MIXED_SPLITS,target_for
from .window_learning_study import summary
from .summarize_window_learning import new_rate


def main():
    root=Path('data/runs/history-learning-study')
    report=json.loads((root/'report.json').read_text(encoding='utf-8'))
    protocol=report['protocol']
    assert sha256_file(root/'source_live_state.npz')==protocol['source_sha256']
    for name,value in json.loads((root/'source_hashes.json').read_text(encoding='utf-8')).items():
        assert sha256_file(name)==value
    phases=['training','before','after','after_zero','after_wrong','after_drop_history']
    totals={v:{p:{k:dict(attempts=0,successes=0) for k in ARITHMETIC_KINDS} for p in phases} for v in ('repeat','history')}
    sequences={};initial_programs={};ticks={v:0 for v in totals};timeouts={v:0 for v in totals}
    for run in report['runs']:
        seed,variant=run['seed'],run['variant']
        folder=root/f'seed-{seed}'/variant
        assert run['updates']-run['initial_updates']==protocol['training_per_seed']
        with np.load(folder/'endpoint.npz',allow_pickle=False) as archive:
            assert archive['readout'].shape==(8,25) and np.isfinite(archive['readout']).all()
        for phase in phases:
            if phase=='after_drop_history' and variant=='repeat':continue
            if phase=='training':
                rows=[json.loads(line) for line in (folder/'training.jsonl').read_text(encoding='utf-8').splitlines()]
                expected=protocol['training_per_seed']
            else:
                rows=json.loads((folder/f'{phase}.json').read_text(encoding='utf-8'))
                expected=16 if phase=='before' else 32
            assert len(rows)==expected and summary(rows)==run[phase]
            assert all(sum(r['task']==k for r in rows)==expected//4 for k in ARITHMETIC_KINDS)
            sequences[(seed,variant,phase)]=[(r['task'],r['examples']) for r in rows]
            if phase=='before':initial_programs[(seed,variant)]=[r['program'] for r in rows]
            for row in rows:
                assert all(y==target_for(row['task'],x) for x,y in row['examples'])
                assert row['simulation_steps']==36+12*len(row['program'])
                assert np.isfinite(row['reward'])
                ticks[variant]+=row['simulation_steps']
                timeouts[variant]+=int(row['status']=='timeout' or row['hidden_status']=='timeout')
                if phase=='training':assert row['hidden_success'] is None and row['hidden_status'] is None
                else:
                    assert row['metrics']=={}
                    if row['hidden_status']!='timeout':
                        values=execute(row['program'],list(MIXED_SPLITS['heldout'][2]),16)
                        success=all(v['status']=='ok' and v['output']==target_for(row['task'],x)
                                    for v,x in zip(values,MIXED_SPLITS['heldout'][2]))
                        assert success==row['hidden_success']
                item=totals[variant][phase][row['task']]
                item['attempts']+=1
                item['successes']+=int(row['success'] if phase=='training' else row['hidden_success'])
    for seed in protocol['seeds']:
        assert initial_programs[(seed,'repeat')]==initial_programs[(seed,'history')]
        for phase in phases[:-1]:assert sequences[(seed,'repeat',phase)]==sequences[(seed,'history',phase)]
        for variant in ('repeat','history'):
            after=sequences[(seed,variant,'after')]
            assert sequences[(seed,variant,'before')]==after[:16]
            for phase in ('after_zero','after_wrong'):assert sequences[(seed,variant,phase)]==after
        assert sequences[(seed,'history','after_drop_history')]==sequences[(seed,'history','after')]
    candidate,control=totals['history'],totals['repeat']
    components=dict(new_task_threshold=all(candidate['after'][k]['successes']/candidate['after'][k]['attempts']>=.25
                                           for k in ARITHMETIC_KINDS[1:]),
                    beats_repeat=new_rate(candidate['after'])>new_rate(control['after']),
                    learning_gain=new_rate(candidate['after'])>new_rate(candidate['before']),
                    interventions_below_live=all(new_rate(candidate['after'])>new_rate(candidate[p])
                                                 for p in ('after_zero','after_wrong','after_drop_history')),
                    identity_retained=candidate['after']['identity']['successes']>=control['after']['identity']['successes'],
                    no_timeouts=not any(timeouts.values()))
    result=dict(status='audited',totals=totals,simulation_ticks=ticks,timeouts=timeouts,
                components=components,candidate_gate_passed=all(components.values()),automatic_promotion=False)
    output=Path('data/analysis')
    (output/'history_learning_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    signal=json.loads((output/'history_signal_summary.json').read_text(encoding='utf-8'))
    assert sha256_file('data/runs/output-signal-study/report.json')==signal['source_report_sha256']
    signal_rows=[]
    for p in ('0','1','2'):
        cells=' | '.join(f"{sum(r['positions'][p][k]['correct'] for r in signal['runs'])}/240"
                         for k in ('smooth_8','repeat','history'))
        signal_rows.append(f'| {p} | {cells} |')
    lines=['# Nöral geçmişle ödülle öğrenme','',
           'Aynı kullanıcı modelinden üç seçim seed’i. 24 özellikli geçmiş ve eş boyutlu mevcut-sinyal-tekrarı kontrolü; 128 eğitim/seed. Program bütçesi ve nöral karar süresi aynı, örnek sıraları eşlenmiş. İlk politika aynı, yeni ağırlıklar sıfır.','',
           '## Dış tanı: örneklerden görev ayrımı','',
           '| Karar konumu | mevcut 8 | tekrar 24 | geçmiş 24 |',
           '|---|---:|---:|---:|',*signal_rows,'',
           'Bu sınıflandırıcı yalnız ölçüm içindir; görev etiketleri ajanın politikasına verilmedi. Tanı seed’leri eğitimdeki seçim seed’lerinden farklıdır.','',
           '## Gerçek Python programları','',
           '| Temsil / aşama | identity | artırma | azaltma | iki kat |',
           '|---|---:|---:|---:|---:|']
    for variant in ('repeat','history'):
        for phase in phases:
            if variant=='repeat' and phase=='after_drop_history':continue
            cells=' | '.join(f"{totals[variant][phase][k]['successes']}/{totals[variant][phase][k]['attempts']}" for k in ARITHMETIC_KINDS)
            lines.append(f'| {variant} / {phase} | {cells} |')
    lines+=['',f"Yeni görevler: repeat {new_rate(control['after']):.1%}; history {new_rate(candidate['after']):.1%}.",
            f"Önceden yazılan geçiş eşiği: {'geçti' if result['candidate_gate_passed'] else 'geçmedi'}. `{components}`.",
            f"Timeout: `{timeouts}`. Tick toplamları: `{ticks}`; history ek müdahale değerlendirmesi içerdiğinden bu toplamlar eşit bütçeler değildir.",'',
            '## Neyi ölçtük?','',
            '- Geçmiş mevcut, önceki ve ilk kararın ölçülmüş yumuşak nöral çıkışlarından oluşur. İlk sinyal program boyunca sabitlenir, bütün bağlam yeni programda sıfırlanır. Ham gözlem, görev etiketi, gizli hedef veya doğru çözüm eklenmez.',
            '- Repeat aynı 24 boyutta mevcut sinyali üç kez verir. Bu kontrol parametre sayısını eşler; yalnız boyut artırma ve geçmiş taşıma ayrılır. Özellik normları/optimizasyon dinamikleri yine farklı olabilir.',
            '- Sıfır kontrolü bütün 24 kanalı; drop_history yalnız önceki/ilk 16 kanalı kapatır. Gerçek LIF dinamiği değiştirilmez. Yanlış örnek yalnız verilen y değerlerini değiştirir; gerçek görev testleri aynı kalır.',
            '- Eğitim görünür test ödülüyle readout’u günceller; gizli testler yalnız değerlendirmedir. İç connectome sabit; genel Python veya biyolojik bellek iddiası yoktur. Ortak ifade müfredatı OUTPUT/STOP için sözdizimi yardımıdır.',
            '- Önceki tanısal sınıflandırmada geçmiş ayrımı artırdı; bu, ödülle kod üretim artışıyla aynı ölçüm değildir. Üç seed sınırlı bir araştırma karşılaştırmasıdır.',
            '- Endpoint’ler 8×25 araştırma ağırlıklarıdır; tam canlı kayıt değildir. Aynı geçmiş/sinyal adaptörü gereklidir, mevcut canlı 8×9 modele doğrudan yüklenemez. Otomatik terfi yapılmadı.','',
            '## Denetim','',
            'Kaynak/kod hash’leri, ilk programların eşitliği, görev/girdi ve kontrol eşleşmeleri, ölçülen süreler, sayaçlar, sonlu genişletilmiş ağırlıklar ve yeniden yürütülen gizli sonuçlar geçti.',
            'Toplam 768 eğitim ve 768 değerlendirme. Ham kayıtlar `data/runs/history-learning-study/`.']
    if (root/'recovery.json').exists():
        recovery=json.loads((root/'recovery.json').read_text(encoding='utf-8'))
        assert recovery['retrained_episodes']==0
        lines+=['','Oturum kesintisinden sonra yalnız eksik son geçmiş-kapat kontrolü kaydedilmiş endpoint’ten tamamlandı. Eğitim tekrarı 0; endpoint’in normal program/sonuçlarını eşleyen 32 ek doğrulama deney bütçesinden ayrı tutuldu. `recovery.json` kurtarma kaydıdır.']
    (output/'history_learning_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
