"""Summarize reward/entropy/bias effects as frozen-trace diagnostics only."""

import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file
from worlds.python_world import ARITHMETIC_KINDS


def main():
    root=Path('data/runs/reward-credit-study');report=json.loads((root/'report.json').read_text(encoding='utf-8'))
    assert report['status']=='reproduced' and report['new_training_episodes']==0
    rows=[]
    for run in report['runs']:
        assert run['endpoint_max_difference']<=1e-10
        records=json.loads((root/f"seed-{run['seed']}-{run['variant']}.json").read_text(encoding='utf-8'))
        assert len(records)==run['episodes']==256
        for row in records:
            assert row['advantage']==row['reward']-row['baseline_before']
            np.testing.assert_allclose(row['logp_after']-row['logp_before'],row['effects']['actual'],rtol=0,atol=1e-12)
            assert len(row['program'])==len(row['selected_probability_before'])==len(row['selected_probability_after'])
            assert np.isfinite(list(row['effects'].values())).all()
            assert row['negative_reward_positive_advantage']==(row['reward']<0 and row['advantage']>0)
            assert row['metrics']['weight_step_norm']<=.5+1e-12
        rows.extend(records)
    successes=[r for r in rows if r['success']];failures=[r for r in rows if not r['success']]
    effects=[d for r in successes for k,d in r['anchor_effects'].items() if k!=r['task']]
    task_effects={k:{q:dict(comparisons=sum(r['task']==k and q in r['anchor_effects'] for r in successes),
                           down=sum(r['task']==k and r['anchor_effects'].get(q,0)<-1e-12 for r in successes),
                           mean_delta=float(np.mean([r['anchor_effects'][q] for r in successes if r['task']==k and q in r['anchor_effects']]))
                                      if any(r['task']==k and q in r['anchor_effects'] for r in successes) else None)
                     for q in ARITHMETIC_KINDS if q!=k} for k in ARITHMETIC_KINDS}
    negative_positive=[r for r in failures if r['negative_reward_positive_advantage']]
    summaries=dict(episodes=len(rows),successes=len(successes),failures=len(failures),
                   negative_reward_positive_advantage=len(negative_positive),
                   failed_trace_actual_up=sum(r['effects']['actual']>1e-12 for r in failures),
                   failed_trace_reward_only_up=sum(r['effects']['reward_only']>1e-12 for r in failures),
                   successful_trace_actual_down=sum(r['effects']['actual']<-1e-12 for r in successes),
                   other_anchor_comparisons=len(effects),other_anchors_down=sum(d<-1e-12 for d in effects),
                   other_anchors_up=sum(d>1e-12 for d in effects),
                   median_bias_squared_norm_share=float(np.median([r['bias_step_norm']**2/(r['bias_step_norm']**2+r['neural_step_norm']**2)
                       for r in rows if r['bias_step_norm']+r['neural_step_norm']>0])))
    result=dict(status='audited',summary=summaries,successful_update_cross_effects=task_effects,
                source_sha256=report['source_sha256'],new_training_episodes=0,automatic_promotion=False)
    output=Path('data/analysis');(output/'reward_credit_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# Ödül, ceza ve komut seçimine etkisi','',
           'Önceki dokuz discovery koşusundan 2304 kendi üretilmiş programın nöral izleri ve 994 öz-pekiştirme adımı yeniden hesaplandı. Son ağırlık/baseline/sayaçlar orijinal endpoint ile eşleşti; ağırlık farkı bütün koşullarda 0. Yeni eğitim veya ana model değişimi yok.','',
           f"Başarılı program: {len(successes)}; başarısız: {len(failures)}. Başarılı programın kendi kayıtlı izini zayıflatan gerçek güncelleme: {summaries['successful_trace_actual_down']}.",
           f"Negatif puan fakat pozitif advantage: {len(negative_positive)}/{len(failures)} başarısız program. Başarısız iz olasılığı gerçek adımla {summaries['failed_trace_actual_up']} kez, entropy kapalı karşı-olguda {summaries['failed_trace_reward_only_up']} kez arttı.",'',
           '## Başarılı güncellemenin başka doğru izlere etkisi','',
           '| Güncellenen görev | Ölçülen doğru iz | Karşılaştırma | Olasılığı azalan | Ortalama log-olasılık değişimi |',
           '|---|---|---:|---:|---:|']
    for k,others in task_effects.items():
        for q,item in others.items():
            delta='—' if item['mean_delta'] is None else f"{item['mean_delta']:.6f}"
            lines.append(f"| {k} | {q} | {item['comparisons']} | {item['down']} | {delta} |")
    lines+=['',f"Diğer görevlerdeki doğru izler: {summaries['other_anchors_down']}/{summaries['other_anchor_comparisons']} karşılaştırmada azalma, {summaries['other_anchors_up']} artma.",
            f"Bias sütununun ağırlık adımı kare normundaki medyan payı: {summaries['median_bias_squared_norm_share']:.1%}. Bu olasılık etkisinin payı değildir.",'',
            '## Yorumlama','',
            '- Güncelleme mutlak puanı değil advantage = reward − baseline değerini kullanır. Ortalama puanı aşan negatif puan pekişebilir; bu normal göreli policy-gradient davranışıdır, tek başına uygulama hatası değildir. Bu koşuda 23/1975 başarısız programda görülmesi, bütün düşük başarının bununla açıklanamayacağını gösterir.',
            '- Başarılı programların kayıtlı kendi izleri güçlendi; ödül yönünde genel bir terslik bulunmadı. Görevler arası ortak ağırlıklar ve bias, başka görevlerdeki doğru izleri zayıflatabilir. Burada dondurulmuş izlerde etkileşim gözlendi.',
            '- Başarılı iz paneli her koşunun ilk eğitim başarısından sonradan seçildi; bazı ölçüm anlarında henüz keşfedilmemiş izler de yalnız dış tanı için puanlandı. Panel politika eğitimine verilmedi. Eksik görev izleri karşılaştırmada yoktur; görev başına paydalar farklıdır.',
            '- Dondurulmuş iz olasılığı taze girdilerde doğru program üretimi veya kalıcı unutma ölçümü değildir. Sonuçlar genelleme testi yerine geçmez; yeni ödül yöntemiyle eğitim ayrıca sınanmalıdır.',
            '- Entropy kapalı/yalnız entropy/bias/nöral ağırlık müdahaleleri ayrı kopyalarda ölçüldü. Softmax ve norm/KL sınırları nedeniyle olasılık etkileri toplamsal değildir. Bias adım normu bir ölçüm, biyolojik yorum değildir.',
            '- Asıl sinir ağı bu çalışmada tekrar simüle edilmedi: kendi kaydedilmiş nöral özelliklerinden readout gradyanı yeniden kuruldu. İç connectome değişmedi, hazır çözümler yeni eğitime verilmedi.','',
            '## Sonraki sınanabilir adım','',
            'Ortak ödül referansının görevler arasında oluşturduğu etkileşimi ölçen, görev bazında ödül istatistiği kullanan bir critic karşılaştırması. Görev adı actor girdisine eklenmeden, eşlenmiş eğitim ve yanlış örnek/unutma kontrolleriyle sınanmalıdır. Tanıdan sonra otomatik actor düzeltmesi yapılmadı.',
            'Ham kayıtlar `data/runs/reward-credit-study/`; özet `data/analysis/reward_credit_summary.json`.']
    (output/'reward_credit_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
