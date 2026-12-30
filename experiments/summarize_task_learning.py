"""Audit paired task-learning evidence and report failed promotion gates too."""

import json
from pathlib import Path

import numpy as np
import yaml

from flycore.connectome_data import sha256_file
from worlds.example_encoding import encode_pair
from worlds.python_worker import execute
from worlds.python_world import ARITHMETIC_KINDS,MIXED_SPLITS,target_for
from .task_signal_study import classify


def audit_hidden(row):
    if row['hidden_status']=='timeout':return
    if len(row['program'])==16 and row['program'][-1]!='STOP':
        success=False
    else:
        values=execute(row['program'],list(MIXED_SPLITS['heldout'][2]),16)
        success=all(r['status']=='ok' and r['output']==target_for(row['task'],x)
                    for r,x in zip(values,MIXED_SPLITS['heldout'][2]))
    if success!=row['hidden_success']:raise ValueError('recorded hidden outcome mismatch')


def main():
    root=Path('data/runs/task-learning-study');probe_root=Path('data/runs/task-signal-study')
    report=json.loads((root/'report.json').read_text(encoding='utf-8'));protocol=report['protocol']
    probe_protocol=json.loads((probe_root/'protocol.json').read_text(encoding='utf-8'))
    assert protocol['source_sha256']==probe_protocol['source_sha256']==sha256_file(root/'source_live_state.npz')==sha256_file(probe_root/'source_live_state.npz')
    samples={};totals={variant:{phase:{kind:dict(attempts=0,successes=0) for kind in ARITHMETIC_KINDS}
                for phase in ('before','after','after_zero','after_wrong')} for variant in protocol['variants']}
    timeouts={variant:0 for variant in protocol['variants']}
    training_success={variant:{k:0 for k in ARITHMETIC_KINDS} for variant in protocol['variants']}
    discoveries=[]
    for run in report['runs']:
        variant=run['variant'];seed=run['seed'];folder=root/f'seed-{seed}'/variant
        assert run['updates']-run['initial_updates']==protocol['training_per_seed']
        with np.load(folder/'endpoint.npz',allow_pickle=False) as archive:
            assert np.isfinite(archive['readout']).all()
        for phase,expected in [('training',protocol['training_per_seed']),('before',32),('after',64),('after_zero',32),('after_wrong',32)]:
            rows=json.loads((folder/(phase+'.json')).read_text(encoding='utf-8'))
            assert len(rows)==expected
            assert all(sum(r['task']==k for r in rows)==expected//4 for k in ARITHMETIC_KINDS)
            samples[(seed,variant,phase)]=[(r['task'],r['examples']) for r in rows]
            for row in rows:
                assert all(y==target_for(row['task'],x) for x,y in row['examples'])
                assert np.isfinite(row['reward'])
                if variant=='relative_smooth_warm':assert row['simulation_steps']==36+12*len(row['program'])
                else:assert row['simulation_steps']==12*len(row['program'])
                timeouts[variant]+=int(row['status']=='timeout' or row['hidden_status']=='timeout')
                if phase=='training':
                    training_success[variant][row['task']]+=int(row['visible_success'])
                    if row['visible_success'] and row['task']!='identity':
                        values=execute(row['program'],list(MIXED_SPLITS['heldout'][2]),16)
                        hidden_ok=all(v['status']=='ok' and v['output']==target_for(row['task'],x)
                                      for v,x in zip(values,MIXED_SPLITS['heldout'][2]))
                        discoveries.append(dict(seed=seed,variant=variant,episode=row['episode'],
                                                task=row['task'],program=row['program'],
                                                posthoc_hidden_success=hidden_ok))
                else:
                    audit_hidden(row)
                    item=totals[variant][phase][row['task']]
                    item['attempts']+=1;item['successes']+=int(row['hidden_success'])
    for seed in protocol['seeds']:
        for phase in ('training','before','after','after_zero','after_wrong'):
            assert samples[(seed,'control',phase)]==samples[(seed,'relative_smooth_warm',phase)]
        for variant in protocol['variants']:
            for phase in ('after_zero','after_wrong'):
                assert samples[(seed,variant,phase)]==samples[(seed,variant,'after')][:32]
    scale=np.array(yaml.safe_load(Path('data/runs/readout-dependence/scaled_bias/config.yaml').read_text(encoding='utf-8'))['feature_scale'])
    probes=[]
    for encoding in probe_protocol['encodings']:
        for warmup in probe_protocol['warmups']:
            data=json.loads((probe_root/f'{encoding}-{warmup}.json').read_text(encoding='utf-8'))
            for row in data['rows']:
                expected=[v for x,y in row['examples'] for v in encode_pair(x,y,encoding)]
                np.testing.assert_allclose(expected,row['observation'][5:11])
                scaled=np.array(row['raw_activity'])*scale
                row['smooth']=(scaled/(1+scaled)).tolist()
            probes.append(dict(encoding=encoding,warmup_ms=warmup,
                               clipped=classify(data['rows'],'features',0),
                               smooth=classify(data['rows'],'smooth',0)))
    candidate=totals['relative_smooth_warm'];control=totals['control']
    reliable=all(candidate['after'][k]['successes']/candidate['after'][k]['attempts']>=.5 for k in ARITHMETIC_KINDS[1:])
    live_rate=sum(v['successes'] for v in candidate['after'].values())/sum(v['attempts'] for v in candidate['after'].values())
    controls_below=all(sum(v['successes'] for v in candidate[phase].values())/sum(v['attempts'] for v in candidate[phase].values())<live_rate
                       for phase in ('after_zero','after_wrong'))
    retained=candidate['after']['identity']['successes']>=control['after']['identity']['successes']
    gate=bool(reliable and controls_below and retained and timeouts['relative_smooth_warm']<=timeouts['control'])
    result=dict(status='audited',source_sha256=protocol['source_sha256'],probes=probes,totals=totals,
                training_success=training_success,discoveries=discoveries,timeouts=timeouts,promotion_gate_passed=gate,
                gate_components=dict(reliable_new_tasks=reliable,interventions_below_live=controls_below,identity_retained=retained),
                automatic_promotion=False)
    out=Path('data/analysis');(out/'task_learning_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# Örneklerden görev ayrımı ve aritmetik öğrenme','',
           'Mevcut kullanıcı kaydının kopyası; üç seed (7,11,23). Her koşul 128 aritmetik eğitim programı. Önce 32, sonra 64 ayrı değerlendirme; son model için ayrıca 32 sıfır-sinyal ve 32 yanlış-örnek kontrolü. Program bütçesi 16. Çözümler veya görev etiketleri nöral gözleme verilmedi.','',
           '## Tanısal sinyal ayrımı','',
           'Aynı x değerleri, başlangıç LIF durumu ve ortak Stage 2 ipucu; nearest-centroid sınıflandırıcısı eğitim girdilerinde kuruldu, ayrı girdilerde ölçüldü. Görev etiketi yalnız bu tanı aracının hedefidir. Bu sınıflandırıcı kod üreten ajana eklenmedi.','',
           '| Kodlama | İlk karar öncesi ek süre | Kırpılmış çıkış /80 | Yumuşak çıkış /80 |',
           '|---|---:|---:|---:|']
    for p in probes:
        lines.append(f"| {p['encoding']} | {p['warmup_ms']} ms | {p['clipped']['correct']} ({p['clipped']['accuracy']:.1%}) | {p['smooth']['correct']} ({p['smooth']['accuracy']:.1%}) |")
    lines+=['','Göreli kodlama ikinci örnek kanalında y-x değişimini temsil eder. Yumuşak dönüşüm z/(1+z), yalnız çıkış popülasyonlarının nöral hızlarına uygulanır; ham gözlem readout katmanına verilmez. 36 ms duyusal bekleme gerçek simülasyon adımlarıdır, bölüm başına bir kez eklenir. Şans düzeyi %25. Bu tanısal sonuçlar doğru program üretimi değildir.','',
            '## Eğitimden sonra bütün gizli testleri geçen programlar','',
            '| Görev | Mevcut sinyal /48 | Deneysel paket /48 | Paket sıfır-sinyal /24 | Paket yanlış-örnek /24 |',
            '|---|---:|---:|---:|---:|']
    for k in ARITHMETIC_KINDS:
        lines.append(f"| {k} | {control['after'][k]['successes']} | {candidate['after'][k]['successes']} | {candidate['after_zero'][k]['successes']} | {candidate['after_wrong'][k]['successes']} |")
    lines+=['',f"Güvenilir yeni görevler + kontroller + identity koruma koşulu: {'geçti' if gate else 'geçmedi'}. Deney ağırlıkları veya gözlem biçimi ana kullanıcı oturumuna otomatik aktarılmadı.",
            f"Timeout (eğitim ve tüm değerlendirmeler): kontrol {timeouts['control']}, paket {timeouts['relative_smooth_warm']}.",'',
            '## Yorum ve sonraki adım','',
            'Sinyal ayrımı iyileşse bile, seyrek başarılı programları keşfetmek ve ödülle pekiştirmek ayrı sorundur. Bu bütçede güvenilir aritmetik öğrenimi gösterilmediyse daha iyi kodlama tek başına çözüm olarak sunulmaz. Sonraki deney, doğru program keşfi ile keşfedilen programın pekişmesini ayrı ölçmelidir; rastgele eğitim süresini artırmak başarı garantisi değildir.',
            'Eğitim karşılaştırması üç değişikliği birlikte dener: göreli örnekler, yumuşak nöral özellikler ve duyusal bekleme. Tanı tablosu sinyal etkilerini ayırır; başarı farkının tek bir değişiklikten kaynaklandığı iddia edilmez.',
            'Görev adları ve doğru önekler yalnız tanı/denetim araçlarında kullanılır. Öğrenme sırasında çözümler enjekte edilmez. Gizli testler ödüle girmez. Eğitim/girdi sıraları eşlenmiştir, değerlendirme parent ağırlıkları ve RNG üzerinde değişiklik yapmaz.',
            'Deneysel endpoint dosyaları, birlikte kaydedilen protokoldeki kodlama/özellik adaptörleriyle yeniden kurulmalıdır; canlı model yerine yüklenmez. İç connectome plastisitesi açılmadı.','',
            '## Doğru program keşfi','',
            '| Koşul | Eğitimde identity | Eğitimde artırma | Eğitimde azaltma | Eğitimde iki kat |',
            '|---|---:|---:|---:|---:|']
    for variant,counts in training_success.items():
        lines.append(f"| {variant} | {counts['identity']} | {counts['increment']} | {counts['decrement']} | {counts['double']} |")
    lines+=['','Yeni görevlerde bulunan doğru programlar, eğitim tamamlandıktan sonra ayrı girdilerde yeniden kontrol edildi. Bu sonuçlar ödüle veya eğitime geri verilmedi. Tek bir doğru programın ardından sınırlı değerlendirmede başarı görülmemesi, tek başına unutmayı kanıtlamaz; güvenilir üretime dönüşmediğini gösterir.','',
            '## Kayıtlar','',
            'Toplam 768 eğitim / 960 değerlendirme. Başarısız koşullar da saklandı. Kaynak hash, sayımlar, simülasyon adımları, örnek sırası ve kayıtlı gizli başarılar yeniden denetlendi.',
            f"Kaynak SHA-256: `{protocol['source_sha256']}`.",
            'Ham kayıtlar: `data/runs/task-signal-study/`, `data/runs/task-learning-study/`.']
    (out/'task_learning_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(gate_passed=gate,totals=totals,timeouts=timeouts),indent=2))


if __name__=='__main__':main()
