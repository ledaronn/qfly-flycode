"""Audit matched output-resolution probes and export their bounded conclusions."""

import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from worlds.python_world import ARITHMETIC_KINDS, MIXED_SPLITS
from .output_signal_study import scores


def main():
    keys = ['smooth_8','groups_1','groups_4','groups_8','groups_16','zero']
    aggregate, sequences = {}, {}
    for folder in ('output-signal-study','output-signal-long-study'):
        root = Path('data/runs')/folder
        report = json.loads((root/'report.json').read_text(encoding='utf-8'))
        protocol = report['protocol']
        window = protocol['decision_ms']
        assert window in (12,36)
        assert sha256_file(root/'source_live_state.npz')==protocol['source_sha256']
        assert sha256_file(protocol['source'])==protocol['source_sha256']
        assert all(report[k] for k in ('weights_unchanged','updates_unchanged','source_unchanged'))
        assert protocol['diagnostic_only'] and not protocol['automatic_promotion']
        totals = {str(p):{key:dict(correct=0,total=0) for key in keys} for p in range(3)}
        for run in report['runs']:
            seed = run['seed']
            rows = json.loads((root/f'seed-{seed}.json').read_text(encoding='utf-8'))
            assert len(rows)==480
            sequences[(window,seed)] = [(r['split'],r['block'],r['task'],r['position'],r['examples']) for r in rows]
            for row in rows:
                assert row['ticks']==36+(row['position']+1)*window
                assert all(x in MIXED_SPLITS[row['split']][0] for x,y in row['examples'])
                for groups in protocol['groups']:
                    features = np.asarray(row[f'groups_{groups}'])
                    assert features.shape==(8*groups,) and np.isfinite(features).all()
                    assert np.all((features>=0)&(features<=1))
                    np.testing.assert_allclose(features.reshape(8,groups).mean(axis=1),row['groups_1'])
                assert not any(row['zero'])
            for split in ('train','heldout'):
                for block in range(20):
                    for p in range(3):
                        group = [r for r in rows if r['split']==split and r['block']==block and r['position']==p]
                        assert [r['task'] for r in group]==list(ARITHMETIC_KINDS)
                        assert all([x for x,y in r['examples']]==[x for x,y in group[0]['examples']] for r in group)
            for p in range(3):
                for key in keys:
                    measured = scores(rows,key,p)
                    assert measured==run['positions'][str(p)][key]
                    totals[str(p)][key]['correct']+=measured['correct']
                    totals[str(p)][key]['total']+=measured['total']
        for position in totals.values():
            for item in position.values():item['accuracy']=item['correct']/item['total']
        aggregate[str(window)] = totals
    for seed in (1701,1702,1703):assert sequences[(12,seed)]==sequences[(36,seed)]
    result = dict(status='audited',diagnostic_only=True,automatic_promotion=False,results=aggregate)
    output = Path('data/analysis')
    (output/'output_signal_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines = ['# Çıkış ayrıntısı ve karar penceresi', '',
             'Aynı MaleCNS alt ağı ve kullanıcı kaydının kopyası. Üç örnek seed’i; her konum/koşulda 240 heldout değerlendirmesi. Bunlar bağımsız beyin/eğitim tekrarları değildir. Sınıflandırıcı yalnız tanı içindir; politika bu görev etiketleriyle eğitilmedi.', '',
             '| Pencere | Konum | yumuşak 8 | ham 8 | ham 32 | ham 64 | ham 128 | sıfır |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for window in ('12','36'):
        for p in ('0','1','2'):
            row = aggregate[window][p]
            cells = ' | '.join(f"{row[k]['correct']}/240 ({row[k]['accuracy']:.1%})" for k in keys)
            lines.append(f'| {window} ms | {p} | {cells} |')
    lines += ['',
              'Konum 0 boş program; 1 INPUT sonrası; 2 INPUT/CONST_1 sonrası. Sabit önekler ölçüm içindir, doğru program gösterimi değildir. Bütün görevlerde stage ipucu ve geri bildirim aynıdır; yalnız verilen (x,y) örnekleri değişir.', '',
              '## Yorumlama sınırları', '',
              '- Grup sayısı sabit nöron sırasıyla belirlenir; hedef/etiketle nöron seçilmedi. Yeni özellikler yalnız ölçülen çıkış spike oranlarıdır. 128 nöron bu alt ağın seçilen çıkış hücreleridir, bütün beyin değildir.',
              '- Ham 8/32/64/128 aynı sinyal dönüşümünü kullanır. Yumuşak 8 ayrıca eski kalibrasyon ölçeği ve doygunluk dönüşümünü kullanır; bu iki etki karıştırılmamalıdır.',
              '- Sınıflandırıcı eğitim girdilerinde standartlaştırılmış ridge (alpha=1). Daha ayrıntılı özelliklerin bu sabit tanıda zayıf olması, nöronlarda hiç görev bilgisi bulunmadığını kanıtlamaz; sonlu veri ve sınıflandırıcıya bağlıdır.',
              '- 36 ms koşulu, 12 ms sonucu görüldükten sonra eklenen takip ölçümüdür. Daha fazla simülasyon işi yapar; hesaplama bütçeleri eşit değildir. Heldout sonuçlarına göre alpha veya nöron sırası ayarlanmadı.',
              '- Görev sınıflandırma doğruluğu Python üretim başarısı değildir. Ödülle öğrenim, önceki beceriyi koruma ve yanlış örnek kontrolü ayrı bir eğitim deneyinde sınanmalıdır. Yeni özellikler veya pencere canlı oturuma geçirilmedi.', '',
              '## Denetim', '',
              'Toplam 2880 karar penceresi ölçümü. Eşlenmiş görev/girdiler, süreler, grup ortalamalarının aynı popülasyon oranına dönmesi, sonlu özellikler, yeniden hesaplanan tanı sonuçları ve kaynak hash’leri geçti. Readout ağırlıkları ve güncelleme sayıları değişmedi.',
              'Ham kayıtlar `data/runs/output-signal-study/` ve `data/runs/output-signal-long-study/`.']
    (output/'output_signal_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
