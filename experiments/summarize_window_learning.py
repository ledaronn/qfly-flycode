"""Audit reward-learning evidence for longer neural decision windows."""

import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from worlds.python_worker import execute
from worlds.python_world import ARITHMETIC_KINDS, MIXED_SPLITS, target_for
from .window_learning_study import summary


def new_rate(counts):
    kinds = ARITHMETIC_KINDS[1:]
    return sum(counts[k]['successes'] for k in kinds)/sum(counts[k]['attempts'] for k in kinds)


def main():
    root = Path('data/runs/window-learning-study-final')
    report = json.loads((root/'report.json').read_text(encoding='utf-8'))
    protocol = report['protocol']
    assert sha256_file(root/'source_live_state.npz')==protocol['source_sha256']
    for name,value in json.loads((root/'source_hashes.json').read_text(encoding='utf-8')).items():
        assert sha256_file(name)==value
    totals = {str(w):{phase:{k:dict(attempts=0,successes=0) for k in ARITHMETIC_KINDS}
                     for phase in ('training','before','after','after_zero','after_wrong')} for w in (12,36)}
    ticks = {str(w):0 for w in (12,36)}
    timeouts = {str(w):0 for w in (12,36)}
    sequences = {}
    for run in report['runs']:
        window = run['window_ms']
        key = str(window)
        seed = run['seed']
        folder = root/f'seed-{seed}'/f'window-{window}'
        assert run['updates']-run['initial_updates']==protocol['training_per_seed']
        with np.load(folder/'endpoint.npz',allow_pickle=False) as archive:
            assert archive['readout'].shape==(8,9) and np.isfinite(archive['readout']).all()
        for phase,expected in [('training',protocol['training_per_seed']),('before',16),
                               ('after',48),('after_zero',48),('after_wrong',48)]:
            if phase=='training':
                rows = [json.loads(line) for line in (folder/'training.jsonl').read_text(encoding='utf-8').splitlines()]
            else:
                rows = json.loads((folder/f'{phase}.json').read_text(encoding='utf-8'))
            assert len(rows)==expected
            assert all(sum(r['task']==k for r in rows)==expected//4 for k in ARITHMETIC_KINDS)
            assert summary(rows)==run[phase]
            sequences[(seed,window,phase)] = [(r['task'],r['examples']) for r in rows]
            for row in rows:
                assert all(y==target_for(row['task'],x) for x,y in row['examples'])
                assert row['simulation_steps']==36+window*len(row['program'])
                assert np.isfinite(row['reward'])
                ticks[key]+=row['simulation_steps']
                timeouts[key]+=int(row['status']=='timeout' or row['hidden_status']=='timeout')
                if phase=='training':
                    assert row['hidden_success'] is None and row['hidden_status'] is None
                else:
                    assert row['metrics']=={}
                    if row['hidden_status']!='timeout':
                        values = execute(row['program'],list(MIXED_SPLITS['heldout'][2]),16)
                        expected_success = all(v['status']=='ok' and v['output']==target_for(row['task'],x)
                                               for v,x in zip(values,MIXED_SPLITS['heldout'][2]))
                        assert row['hidden_success']==expected_success
                item = totals[key][phase][row['task']]
                item['attempts']+=1
                item['successes']+=int(row['success'] if phase=='training' else row['hidden_success'])
    for seed in protocol['seeds']:
        for phase in ('training','before','after','after_zero','after_wrong'):
            assert sequences[(seed,12,phase)]==sequences[(seed,36,phase)]
        for w in (12,36):
            assert sequences[(seed,w,'after_zero')]==sequences[(seed,w,'after')]==sequences[(seed,w,'after_wrong')]
            assert sequences[(seed,w,'before')]==sequences[(seed,w,'after')][:16]
    candidate,control = totals['36'],totals['12']
    components = dict(new_task_threshold=all(candidate['after'][k]['successes']/candidate['after'][k]['attempts']>=.25
                                             for k in ARITHMETIC_KINDS[1:]),
                      beats_short=new_rate(candidate['after'])>new_rate(control['after']),
                      learning_gain=new_rate(candidate['after'])>new_rate(candidate['before']),
                      paired_controls_below_live=all(new_rate(candidate['after'])>new_rate(candidate[p])
                                                     for p in ('after_zero','after_wrong')),
                      identity_retained=candidate['after']['identity']['successes']>=control['after']['identity']['successes'],
                      no_timeouts=not any(timeouts.values()))
    result = dict(status='audited',totals=totals,simulation_ticks=ticks,timeouts=timeouts,
                  components=components,candidate_gate_passed=all(components.values()),automatic_promotion=False)
    output = Path('data/analysis')
    (output/'window_learning_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines = ['# Karar penceresi ve ödülle öğrenme', '',
             'Aynı kullanıcı kaydından üç seçim seed’i (7,11,23). Her koşulda 128 eğitim/seed; önce 16, sonra 48 program değerlendirmesi ve 48’er sıfır/yanlış örnek kontrolü. Yalnız 12/36 ms karar penceresi değişti.', '',
             '| Pencere / aşama | identity | artırma | azaltma | iki kat |',
             '|---|---:|---:|---:|---:|']
    for window in ('12','36'):
        for phase in ('before','training','after','after_zero','after_wrong'):
            cells = ' | '.join(f"{totals[window][phase][k]['successes']}/{totals[window][phase][k]['attempts']}" for k in ARITHMETIC_KINDS)
            lines.append(f'| {window} ms / {phase} | {cells} |')
    lines += ['', 'Eğitim satırları görünür eğitim testlerinden geçen programları sayar; diğer satırlar bütün gizli testlerden geçen yeni programları sayar. Gizli testler eğitimi etkilemedi.', '',
              f"Eğitim sonrası yeni görevlerin toplam başarı oranı: 12 ms {new_rate(control['after']):.1%}, 36 ms {new_rate(candidate['after']):.1%}. 36 ms eğitim öncesi {new_rate(candidate['before']):.1%}; eşlenmiş sıfır kontrolü {new_rate(candidate['after_zero']):.1%}, yanlış örnek kontrolü {new_rate(candidate['after_wrong']):.1%}.", '',
              f"Önceden yazılan geçiş eşiği: {'geçti' if result['candidate_gate_passed'] else 'geçmedi'}. Bileşenler: `{components}`.",
              'Bu ölçümde uzun pencere yeni görevlerde kısa pencereyi geçmedi.' if not components['beats_short']
                  else 'Bu ölçümde uzun pencere yeni görevlerde kısa pencereyi geçti; diğer eşikler ayrıca değerlendirilir.',
              f"Timeout: `{timeouts}`. Gerçek simülasyon tick toplamları: `{ticks}`.", '',
              '## Sınırlar', '',
              '- Göreli örnek kodlaması, yumuşak sekiz nöral çıkış, ilk 36 ms bekleme, sıcaklık 2, entropy 0.05 ve signed reward ortak. İç connectome bağlantıları sabit, yalnız readout ödülle öğrenir.',
              '- İfade müfredatı her görevde aynıdır. OUTPUT/STOP zorunlu sözdizimi desteğidir; öğrenilmiş seçim sayılmaz. Öz-pekiştirme kullanılmadı; hazır çözümler veya görev etiketleri politikaya verilmedi.',
              '- Program bütçeleri eşit, nöral hesaplama ve süre bütçeleri farklıdır. Başarı farkı tek başına hesaplama verimliliği veya biyolojik üstünlük kanıtı değildir. Üç seçim seed’i sınırlı bir araştırma ölçümüdür.',
              '- Önceki tanısal sınıflandırma görevi ile bu ödülle program üretimi farklı ölçümlerdir. Örnek ayrımının daha iyi ölçülmesi, tek başına Python öğreniminde artış kanıtı değildir.',
              '- Eğitim öncesi ve sonrası değerlendirmeler öğrenmez; örnek sırası ve RNG başlangıcı eşlenir. Kontroller son testle aynı sayıda program kullanır.',
              '- Endpoint dosyaları araştırma ağırlık kayıtlarıdır; tam canlı oturum değildir. Aynı world/sinyal adaptörleri olmadan canlı modele yüklenemez. Otomatik model değişimi yapılmadı.', '',
              '## Denetim', '',
              'Kaynak ve kod hash’leri, dengeli eşlenmiş görev/örnek sıraları, gerçek tick sayıları, sayaç artışı, sonlu 8×9 readout ağırlıkları ve yeniden yürütülen gizli test sonuçları doğrulandı.',
              'Tam bütçede toplam 768 eğitim ve 960 değerlendirme; ham kayıtlar `data/runs/window-learning-study-final/`.']
    (output/'window_learning_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
