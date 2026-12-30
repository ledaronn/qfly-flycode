"""Audit frozen-model selection comparisons; no learning gain claims."""

import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from worlds.python_worker import execute
from worlds.python_world import ARITHMETIC_KINDS,MIXED_SPLITS,target_for
from .window_learning_study import summary
from .summarize_window_learning import new_rate


def main():
    root=Path('data/runs/selection-evaluation-study')
    report=json.loads((root/'report.json').read_text(encoding='utf-8'));protocol=report['protocol']
    provenance=json.loads((root/'provenance.json').read_text(encoding='utf-8'))
    assert report['status']=='completed' and protocol['new_training_episodes']==0
    for group in ('code','inputs'):
        for name,digest in provenance[group].items():assert sha256_file(name)==digest
    variants=protocol['variants'];settings=list(protocol['settings']);modes=protocol['controls']
    totals={v:{s:{m:{k:dict(attempts=0,successes=0) for k in ARITHMETIC_KINDS} for m in modes} for s in settings} for v in variants}
    behavior={v:{s:{m:dict(attempts=0,constants=0,identity_on_new_tasks=0) for m in modes} for s in settings} for v in variants}
    timeouts={v:{s:0 for s in settings} for v in variants};sequences={};programs={};count=0;validation_count=0
    assert len(report['runs'])==len({(r['seed'],r['variant'],r['setting'],r['mode']) for r in report['runs']})==54
    old=Path(protocol['source'])
    with np.load(old/'source_live_state.npz',allow_pickle=False) as archive:source_meta=json.loads(str(archive['metadata']))
    for record in report['runs']:
        seed,variant,setting,mode=(record[k] for k in ('seed','variant','setting','mode'))
        assert record['updates']==source_meta['readout']['updates']+128
        folder=root/f'seed-{seed}'/variant
        rows=json.loads((folder/f'{setting}-{mode}.json').read_text(encoding='utf-8'))
        assert len(rows)==32 and summary(rows)==record['summary']
        assert all(sum(r['task']==k for r in rows)==8 for k in ARITHMETIC_KINDS)
        sequences[(seed,variant,setting,mode)]=[(r['task'],r['examples']) for r in rows]
        programs[(seed,variant,setting,mode)]=[r['program'] for r in rows]
        if setting=='explore':
            phase={'live':'after','zero':'after_zero','wrong':'after_wrong'}[mode]
            assert rows==json.loads((old/f'seed-{seed}'/variant/f'{phase}.json').read_text(encoding='utf-8'))
        for row in rows:
            task=row['task']
            assert all(y==target_for(task,x) for x,y in row['examples'])
            assert len(row['program']) in (3,5) and row['simulation_steps']==36+12*len(row['program']) and row['metrics']=={}
            timeouts[variant][setting]+=int(row['status']=='timeout' or row['hidden_status']=='timeout')
            inputs=list(MIXED_SPLITS['heldout'][2]);results=execute(row['program'],inputs,16)
            success=all(r['status']=='ok' and r['output']==target_for(task,x) for r,x in zip(results,inputs))
            if row['hidden_status']!='timeout':assert success==row['hidden_success']
            item=totals[variant][setting][mode][task];item['attempts']+=1;item['successes']+=int(row['hidden_success'])
            item=behavior[variant][setting][mode];item['attempts']+=1
            if all(r['status']=='ok' for r in results):
                outputs=[r['output'] for r in results]
                item['constants']+=int(len(set(outputs))==1)
                item['identity_on_new_tasks']+=int(task!='identity' and outputs==inputs)
        count+=len(rows)
    for seed in protocol['seeds']:
        for variant in variants:
            folder=root/f'seed-{seed}'/variant
            validation=json.loads((folder/'restore_validation.json').read_text(encoding='utf-8'))
            original=json.loads((folder/'explore-live.json').read_text(encoding='utf-8'))
            assert len(validation)==4
            assert [(r['program'],r['hidden_success']) for r in validation]==[(r['program'],r['hidden_success']) for r in original[:4]]
            validation_count+=len(validation)
            reference=sequences[(seed,variant,'explore','live')]
            for setting in settings:
                for mode in modes:assert sequences[(seed,variant,setting,mode)]==reference
        assert sequences[(seed,'original','explore','live')]==sequences[(seed,'distance','explore','live')]
    assert count==1728 and validation_count==24
    gates={}
    for variant in variants:
        baseline=totals[variant]['explore']['live'];gates[variant]={}
        for setting in ('cool','greedy'):
            current=totals[variant][setting]
            components=dict(new_task_threshold=all(current['live'][k]['successes']/current['live'][k]['attempts']>=.25 for k in ARITHMETIC_KINDS[1:]),
                beats_explore=new_rate(current['live'])>new_rate(baseline),
                interventions_below_live=all(new_rate(current['live'])>new_rate(current[m]) for m in ('zero','wrong')),
                identity_retained=current['live']['identity']['successes']>=baseline['identity']['successes'],
                constants_not_increased=behavior[variant][setting]['live']['constants']<=behavior[variant]['explore']['live']['constants'],
                no_timeouts=timeouts[variant][setting]==0)
            gates[variant][setting]=dict(components=components,passed=all(components.values()))
    differences={v:{s:sum(a!=b for seed in protocol['seeds'] for a,b in zip(programs[(seed,v,'explore','live')],programs[(seed,v,s,'live')]))
                    for s in ('cool','greedy')} for v in variants}
    result=dict(status='audited',totals=totals,behavior=behavior,timeouts=timeouts,gates=gates,program_differences= differences,
        comparison_episodes=count,cached_episodes=576,new_comparison_episodes=1152,restore_validation_episodes=validation_count,
        new_training_episodes=0,automatic_promotion=False)
    output=Path('data/analysis');(output/'selection_evaluation_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# Keşif gürültüsü ve kararlı komut seçimi','',
        'Altı sabit original/distance endpoint, üç seçim koşulunda karşılaştırıldı: explore sıcaklık 2, cool sıcaklık 0,5, greedy izinli maksimum olasılık. Yeniden eğitim yok; 576 eski explore bölümü, 1152 yeni değerlendirme ve ayrı 24 restore kontrolü.','',
        '| Eğitim / seçim / kontrol | identity | artırma | azaltma | iki kat | sabit çıktı | yeni görevde identity |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for variant in variants:
        for setting in settings:
            for mode in modes:
                cells=' | '.join(f"{totals[variant][setting][mode][k]['successes']}/{totals[variant][setting][mode][k]['attempts']}" for k in ARITHMETIC_KINDS)
                b=behavior[variant][setting][mode]
                lines.append(f"| {variant} / {setting} / {mode} | {cells} | {b['constants']}/96 | {b['identity_on_new_tasks']}/72 |")
    lines+=['','## Geçiş eşikleri','']
    for variant in variants:
        for setting in ('cool','greedy'):
            item=gates[variant][setting]
            lines.append(f"- {variant}/{setting}: {'geçti' if item['passed'] else 'geçmedi'}, `{item['components']}`.")
    lines+=['','## Yorumlama ve denetim','',
        '- Bu yalnız sabit modellerin seçim yöntemi karşılaştırmasıdır. Başarının değişmesi yeni öğrenme veya genel Python becerisi değildir. Ayarlar gizli sonuçlar görülmeden sabitlendi; bu aynı testlere bakıp seçilmiş yöntemin bağımsız doğrulaması değildir.',
        '- Sıcaklık örnekleme dağılımını değiştirir; greedy en olası komutu seçer, eşitlikte sabit ilk indeksi kullanır ve RNG tüketmez. Örnekleme gürültüsü azalınca hata azalabilir veya yanlış alışkanlık daha kararlı hale gelebilir.',
        '- Normal, sıfır nöral çıktı ve yanlış örnek koşulları eşlenmiş görev/girdileri kullanır. Sıfır kontrolde eski bias açıktır. Sonuçlar farklı nöral/önceki-ödül geçmişlerinden sonra üretildiği için bütün program dağılımı değişebilir; yalnız tek adım sıcaklığı etkisi değildir.',
        '- Endpoint yüklemesinde graph IDs/CSR/ağırlık/scale/condition/bias doğrulandı. Eski normal değerlendirmelerin ilk dört programı ve gizli sonucu her kayıtta tekrar eşleşti. Kod/girdi hashleri, güncelleme sayacı, eşlenmiş örnekler ve bütün gizli sonuçlar yeniden denetlendi.',
        '- Her değerlendirme kopyada: ağırlık/baseline/connectome/update sabit; kaynak RNG ve sinir durumu korunur. Bu çalışma actor girdisine görev etiketi veya hazır program eklemedi. Ana canlı ayar/model değiştirilmedi; otomatik terfi yok.',
        f"Program farklılıkları (normal explore'a göre): `{differences}`.",f"Timeout: `{timeouts}`.",
        'Ham kayıtlar `data/runs/selection-evaluation-study/`; kaynak/kod SHA-256 `provenance.json`.']
    (output/'selection_evaluation_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
