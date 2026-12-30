"""Audit stored decisions and heldout results, then report all attempted variants."""
import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from worlds.python_worker import ACTIONS, execute
from worlds.python_world import MIXED_SPLITS, target_for, PythonCodeWorld


def audit(folder, seeds, profile=None, require_output=False):
    results=[]
    for seed in seeds:
        location=folder/f'seed-{seed}'
        if profile:location/=profile
        phases={}
        for phase,expected in [('before',36),('training',96),('after',36)]:
            rows=json.loads((location/(phase+'.json')).read_text(encoding='utf-8'))
            assert len(rows)==expected
            assert {k:sum(r['task']==k for r in rows) for k in ('identity','constant_one','constant_zero')}=={
                k:expected//3 for k in ('identity','constant_one','constant_zero')}
            for row in rows:
                assert len(row['decisions'])==len(row['program'])
                prefix=[]
                for action,d in zip(row['program'],row['decisions']):
                    p=np.array(d['probabilities']);mask=np.array(d['mask'])
                    assert np.isfinite(p).all() and np.all(p>=0) and np.isclose(p.sum(),1)
                    assert np.all(p[~mask]==0) and p[ACTIONS.index(action)]>0
                    world=PythonCodeWorld(require_output=require_output);world.program=prefix.copy()
                    assert np.array_equal(mask,world.action_mask())
                    prefix.append(action)
                if phase!='training' and row['hidden_status']!='timeout':
                    if len(row['program'])==16 and row['program'][-1]!='STOP':
                        success=False
                    else:
                        values=execute(row['program'],list(MIXED_SPLITS['heldout'][2]),16)
                        success=all(r['status']=='ok' and r['output']==target_for(row['task'],x)
                                    for r,x in zip(values,MIXED_SPLITS['heldout'][2]))
                    assert success==row['hidden_success']
            phases[phase]=dict(episodes=len(rows),empty=sum(r['status']=='no_output' for r in rows),
                              executable=sum(r['status']=='ok' for r in rows),
                              success=sum(bool(r['hidden_success']) for r in rows),
                              unique=len({tuple(r['program']) for r in rows}),
                              arithmetic=sum(t in ('ADD','SUB','MUL') for r in rows for t in r['program']),
                              timeouts=sum(r['status']=='timeout' or r['hidden_status']=='timeout' for r in rows))
        results.append(dict(seed=seed,**phases))
    return results


def main():
    root=Path('data/runs/repetition-study');follow=Path('data/runs/productive-exploration')
    protocol=json.loads((root/'protocol.json').read_text())
    other=json.loads((follow/'protocol.json').read_text())
    assert protocol['source_sha256']==other['source_sha256']==sha256_file(root/'source_live_state.npz')==sha256_file(follow/'source_live_state.npz')
    variants={name:audit(root,protocol['seeds'],name) for name in protocol['profiles']}
    variants['productive']=audit(follow,protocol['seeds'],require_output=True)
    # Confirm paired examples, not just balanced task counts.
    for seed in protocol['seeds']:
        for phase in ('before','training','after'):
            paths=[root/f'seed-{seed}'/name/(phase+'.json') for name in protocol['profiles']]
            paths.append(follow/f'seed-{seed}'/(phase+'.json'))
            sequences=[[(r['task'],r['examples']) for r in json.loads(p.read_text())] for p in paths]
            assert all(s==sequences[0] for s in sequences)
    sums={name:{phase:{k:sum(r[phase][k] for r in rows) for k in rows[0][phase]}
                for phase in ('before','training','after')} for name,rows in variants.items()}
    baseline=sums['control']['after'];candidate=sums['productive']['after']
    gate=all(a['after']['empty']<b['after']['empty'] for a,b in zip(variants['productive'],variants['control']))
    gate &= candidate['success']>=baseline['success'] and candidate['executable']>=baseline['executable'] and candidate['timeouts']<=baseline['timeouts']
    result=dict(status='audited',source_sha256=protocol['source_sha256'],variants=variants,totals=sums,
                productive_gate_passed=bool(gate),automatic_weight_promotion=False)
    out=Path('data/analysis');(out/'repetition_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# Tekrara sıkışma: ölçüm ve düzeltme','',
           '100 güncellemeli kullanıcı kaydının kopyası; üç seed (7, 11, 23). Her koşulda seed başına 96 karma görev eğitimi, önce/sonra 36 ayrı değerlendirme. Bütçe 16 komut. Kullanıcı ağırlıkları değiştirilmedi.','',
           '| Koşul | Sonra boş çıktı /108 | Sonra çalışır /108 | Sonra gizli başarı /108 | Farklı program toplamı* | Aritmetik komut | Timeout |',
           '|---|---:|---:|---:|---:|---:|---:|']
    labels={'control':'Mevcut ayarlar','explore':'Geniş keşif','explore_feedback':'Keşif + boş çıktıya daha fazla ceza','productive':'Keşif + çıktı gerektiren bitirme'}
    for name,phases in sums.items():
        r=phases['after'];lines.append(f"| {labels[name]} | {r['empty']} | {r['executable']} | {r['success']} | {r['unique']} | {r['arithmetic']} | {r['timeouts']} |")
    lines+=['','*Her seed içindeki farklı program sayılarının toplamı; seedler arasında tekilleştirilmiş sayı değildir.','',
            '## Ne düzeldi, ne çözülmedi?','',
            '- Seçilen mod, çıktı üretmeden STOP seçimini sözdizimiyle kapatır. Boş çıktının sıfırlanması öğrenilmiş beceri değildir. Program komut sınırına ulaşırsa başarısız olabilir.',
            '- Daha geniş keşif (temperature 2, entropy 0.05), seçilen komutların çeşitliliğini artırır. Aynı doğru kodun tekrarlanmasına ceza verilmez; ödül formülü seçilen modda değişmedi.',
            '- Birincil takip deneyi koşulu sağlandı: her seed daha az boş çıktı; toplam gizli başarı ve çalışır program sayısı kontrolün altında değil, ek timeout yok. Bu küçük takip çalışması güçlü istatistiksel/genel üstünlük iddiası değildir.',
            f"- Seçilen modun kendi eğitim öncesi gizli başarısı {sums['productive']['before']['success']}/108, sonrası {candidate['success']}/108. Rastgelelik ve sözdizimi değişimini tamamen öğrenmeye atfetmek doğru değildir.",
            '- Aritmetik komut kullanmak doğru aritmetik çözmek anlamına gelmez. Bu karşılaştırmanın görevleri identity, constant_one, constant_zero; x+1/x-1/2*x başarısı burada ölçülmedi.',
            '- İlk tanıda aynı örnek girdileriyle dört aritmetik görevin ilk 12 ms çıkışları 24/24 grupta aynıydı. Basit görev sınıflandırıcısı %25 düzeyindeydi. Ek 36 ms bekleme ayrışma sağladı, sınıflandırmayı iyileştirmedi; uygulamaya eklenmedi.',
            '- Sonraki iş, örneklerden görev ayrımını güçlendirmek ve yeni görev başarısını ayrı testlerde göstermek. İç connectome plastisitesi bu değişiklikte açılmadı.','',
            '## Denetim','',
            'Kaynak kopyası hash eşitliği, görev/örnek sırası eşleşmesi, geçerli maskeler ve olasılık toplamları, kaydedilen gizli başarılar yeniden denetlendi. Gizli testler eğitim ödülüne girmez. İlk başarısız keşif/ceza denemeleri de tabloda tutuldu. Toplam 1152 eğitim ve 864 değerlendirme; deney ağırlıkları ana modele aktarılmadı.','',
            f"Kaynak SHA-256: `{protocol['source_sha256']}`.",
            'Ham kayıtlar: `data/runs/repetition-diagnosis`, `data/runs/repetition-study`, `data/runs/productive-exploration`.']
    (out/'repetition_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(gate_passed=bool(gate),totals=sums),indent=2))
    if not gate:raise RuntimeError('candidate did not meet predeclared gate')


if __name__=='__main__':main()
