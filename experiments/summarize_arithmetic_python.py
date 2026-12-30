"""Audit the bounded arithmetic study and write a concise, reproducible report."""

from collections import Counter
import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from worlds.python_worker import execute
from worlds.python_world import ARITHMETIC_KINDS, MIXED_SPLITS, target_for


def summarize(root='data/runs/arithmetic-python-isolated', output='data/analysis'):
    root,output=Path(root),Path(output)
    report=json.loads((root/'report.json').read_text(encoding='utf-8'))
    assert report['status']=='completed' and not report['automatic_promotion']
    protocol=report['protocol']
    assert sha256_file(root/'source_live_state.npz')==protocol['source_sha256']
    totals={phase:{kind:dict(attempts=0,successes=0,hidden_successes=0,timeouts=0)
                   for kind in ARITHMETIC_KINDS} for phase in ('before','after','after_zero')}
    training_timeouts=0
    for run in report['runs']:
        folder=root/f"seed-{run['seed']}"
        training=[json.loads(line) for line in (folder/'training.jsonl').read_text().splitlines()]
        assert len(training)==protocol['training_per_seed']
        assert Counter(row['task'] for row in training)==dict.fromkeys(ARITHMETIC_KINDS,len(training)//4)
        training_timeouts+=sum(row['status']=='timeout' for row in training)
        with np.load(folder/'endpoint.npz',allow_pickle=False) as stored:
            meta=json.loads(str(stored['metadata']))
            assert meta['updates']==run['initial_updates']+len(training)
            assert np.isfinite(stored['readout']).all() and np.isfinite(stored['matrix_data']).all()
        pairs=[]
        for phase in totals:
            measured=json.loads((folder/(phase+'.json')).read_text(encoding='utf-8'))
            assert len(measured['rows'])==protocol['evaluation_per_condition']
            pairs.append([(r['task'],r['examples']) for r in measured['rows']])
            for row in measured['rows']:
                if row['hidden_status']!='timeout':
                    actual=execute(row['program'],list(MIXED_SPLITS['heldout'][2]),16)
                    correct=all(r['status']=='ok' and r['output']==target_for(row['task'],x)
                                for x,r in zip(MIXED_SPLITS['heldout'][2],actual))
                    assert correct==row['hidden_success']
            assert measured['per_task']==run[phase]
            for kind,counts in measured['per_task'].items():
                for key,value in counts.items():totals[phase][kind][key]+=value
        assert pairs[0]==pairs[1]==pairs[2]
    summary=dict(status='audited',source_sha256=protocol['source_sha256'],seeds=protocol['seeds'],
                 training_episodes=len(report['runs'])*protocol['training_per_seed'],
                 evaluation_episodes=len(report['runs'])*3*protocol['evaluation_per_condition'],
                 training_timeouts=training_timeouts,
                 evaluation_episodes_with_timeout=sum(v['timeouts'] for p in totals.values() for v in p.values()),
                 per_task=totals,automatic_promotion=False)
    output.mkdir(parents=True,exist_ok=True)
    (output/'arithmetic_python_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    labels={'identity':'Girdiyi geri ver','increment':'Bir artır','decrement':'Bir azalt','double':'İki katını ver'}
    lines=['# Python aritmetik pilotu','',
           f"Kullanıcının {report['runs'][0]['initial_updates']} güncellemeli kaydının kopyasıyla üç seed (7, 11, 23),",
           f"seed başına {protocol['training_per_seed']} eğitim programı; her ölçümde görev başına 8 değerlendirme.",
           'Program bütçesi 16 komut. Dört görevde aynı Stage 2 ipucu kullanıldı.',
           'Ödül formülü değiştirilmedi; çözümler nöral modele verilmedi.','',
           '| Görev | Önce: gizli testlerin tümü | Sonra: gizli testlerin tümü | Sonra: sıfır sinyal |',
           '|---|---:|---:|---:|']
    for kind,label in labels.items():
        cells=[]
        for phase in totals:
            v=totals[phase][kind];cells.append(f"{v['hidden_successes']}/{v['attempts']} (%{100*v['hidden_successes']/v['attempts']:.1f})")
        lines.append('| '+label+' | '+' | '.join(cells)+' |')
    lines+=['',f"Toplam {summary['training_episodes']} eğitim / {summary['evaluation_episodes']} değerlendirme.",
            f"Eğitim timeout: {training_timeouts}; timeout görülen değerlendirme: {summary['evaluation_episodes_with_timeout']}.",
            '', '## Yorum ve sınırlar','',
            'Bu küçük keşif deneyi güvenilir aritmetik öğrenimini veya genellemeyi kanıtlamaz.',
            'Yeni görevler uygulamada kullanılabilir; aday ağırlıklar kullanıcı modeline aktarılmadı.',
            'Sıfır-sinyal kontrolü, eğitilmiş readout aynı kalırken nöral özellikleri sıfırlar;',
            'rastgele veya karıştırılmış connectome karşılaştırması değildir.',
            'Sonraki araştırma odağı görevleri ayırt eden nöral sinyali ve ödül geri bildirimini ölçmektir.',
            '', '## Doğrulama','',
            f"- Eğitim blokları dengeli, her seed tam {protocol['training_per_seed']} readout güncellemesi yaptı.",
            '- Önce/sonra/kontrol aynı örnek ve görev sırasıyla değerlendirildi; değerlendirme öğrenmez.',
            '- Başarı, eğitimden ayrı beş gizli girdinin tamamının doğru olmasıdır.',
            '- Kaynak kopyası hash eşitliği, sonlu ağırlıklar ve kayıtlı gizli başarılar tekrar denetlendi.',
            '- Kullanıcı kaydı korunur; önceki görevlerin sayaçları yeni görevlerle sıfırlanmaz.',
            '', '## Ön koşu','',
            'İlk koşu `data/runs/arithmetic-python-pilot/` altında korunuyor. Bir başlangıç',
            'ölçümünde üç değerlendirme programında timeout görüldü; aynı sırada tarayıcı',
            'kontrolü de çalışıyordu. Bu yüzden aynı kaynak/seed/bütçeyle tarayıcı ve pytest',
            'koşuları olmadan tekrar yapıldı. Üstteki tablo yalnızca bu ayrı tekrarı gösterir.',
            'İki koşunun toplam maliyeti 480 eğitim / 576 değerlendirmedir.','',
            f"Kaynak SHA-256: `{protocol['source_sha256']}`.",
            f"Ham rapor: `{root.as_posix()}/report.json`."
            ]
    (output/'arithmetic_python_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return summary


if __name__=='__main__':
    print(json.dumps(summarize(),indent=2))
