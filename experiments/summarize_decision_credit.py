"""Audit decision-level effects without treating local substitutions as Q."""

import json
from pathlib import Path

import numpy as np

from flycore.connectome_data import sha256_file


def main():
    root=Path('data/runs/decision-credit-study')
    report=json.loads((root/'report.json').read_text(encoding='utf-8'))
    provenance=json.loads((root/'provenance.json').read_text(encoding='utf-8'))
    assert report['status']=='reproduced' and report['new_training_episodes']==0
    assert len(report['runs'])==len({(r['seed'],r['variant']) for r in report['runs']})==9
    assert sum(r['replay_steps'] for r in report['runs'])==994
    for group in ('code','inputs'):
        for name,digest in provenance[group].items():assert sha256_file(name)==digest
    episodes=[];decisions=[];pairs=[];local=[];per_variant={}
    for run in report['runs']:
        assert run['episodes']==256 and run['endpoint_max_difference']<=1e-10
        rows=json.loads((root/f"seed-{run['seed']}-{run['variant']}.json").read_text(encoding='utf-8'))
        assert len(rows)==256
        for row in rows:
            assert len(row['program'])==len(row['decisions'])
            gram=np.asarray(row['gradient_gram']);linear=np.asarray(row['linear_effect_matrix'])
            n=len(row['program']);assert gram.shape==linear.shape==(n,n)
            assert np.isfinite(gram).all() and np.isfinite(linear).all()
            np.testing.assert_allclose(gram,gram.T,rtol=0,atol=1e-12)
            assert row['step_reconstruction_error']<1e-12
            assert row['advantage']==row['reward']-row['baseline_before']
            for i,d in enumerate(row['decisions']):
                np.testing.assert_allclose(linear[i].sum(),d['linear_logp_delta'],rtol=0,atol=1e-12)
                np.testing.assert_allclose(d['own_linear_effect']+d['other_linear_effect'],d['linear_logp_delta'],rtol=0,atol=1e-12)
                np.testing.assert_allclose(np.log(d['probability_after']/d['probability_before']),
                                           d['actual_logp_delta'],rtol=0,atol=1e-12)
                if d['forced']:
                    assert d['gradient_norm']==d['step_component_norm']==d['actual_logp_delta']==0
                else:decisions.append(dict(**d,success=row['success'],advantage=row['advantage']))
                for j in range(i+1,n):
                    if not d['forced'] and not row['decisions'][j]['forced']:
                        pairs.append(dict(dot=float(gram[i,j]),positions=[i,j],variant=run['variant'],
                                          binary_operands=len(row['program'])==5 and [i,j]==[0,1]))
            if run['variant']=='free':assert not row['substitutions']
            for substitution in row['substitutions']:
                assert row['program'][substitution['position']]==substitution['token']
                assert row['decisions'][substitution['position']]['forced'] is False
                assert abs(substitution['rewards'][substitution['token']]-row['reward'])<1e-12
                assert 0<substitution['family_probability']<=1+1e-12
                d=row['decisions'][substitution['position']]
                local.append(dict(**substitution,success=row['success'],advantage=row['advantage'],
                                  actual_logp_delta=d['actual_logp_delta']))
            episodes.append(dict(**row,variant=run['variant']))
        per_variant.setdefault(run['variant'],[]).extend(rows)
    assert len(episodes)==2304
    def local_summary(items):
        return dict(decisions=len(items),locally_better_than_weighted_family=sum(r['local_difference']>1e-12 for r in items),
                    local_positive_but_negative_episode_advantage=sum(r['local_difference']>1e-12 and r['advantage']<0 for r in items),
                    local_positive_but_actual_probability_down=sum(r['local_difference']>1e-12 and r['actual_logp_delta']<-1e-12 for r in items),
                    all_substitution_rewards_equal=sum(max(r['rewards'].values())-min(r['rewards'].values())<1e-12 for r in items),
                    better_alternative_exists=sum(r['better_alternative'] for r in items))
    counts=dict(episodes=len(episodes),sampled_decisions=len(decisions),
                forced_decisions=sum(d['forced'] for r in episodes for d in r['decisions']),
                successful_decisions=sum(d['success'] for d in decisions),
                successful_decisions_probability_down=sum(d['success'] and d['actual_logp_delta']<-1e-12 for d in decisions),
                negative_advantage_decisions=sum(d['advantage']<0 for d in decisions),
                negative_advantage_decisions_probability_up=sum(d['advantage']<0 and d['actual_logp_delta']>1e-12 for d in decisions),
                within_program_pairs=len(pairs),opposing_gradient_pairs=sum(p['dot']<-1e-12 for p in pairs),
                expression_operand_pairs=sum(p['variant']!='free' and p['binary_operands'] for p in pairs),
                expression_opposing_operand_pairs=sum(p['variant']!='free' and p['binary_operands'] and p['dot']<-1e-12 for p in pairs),
                semantic_episodes=sum(bool(r['substitutions']) for r in episodes),
                failed_semantic_episodes=sum(not r['success'] and bool(r['substitutions']) for r in episodes),
                one_substitution_can_succeed=sum(not r['success'] and any(any(v==1 for v in s['rewards'].values())
                                                for s in r['substitutions']) for r in episodes),
                local=local_summary(local),local_failures=local_summary([r for r in local if not r['success']]))
    variant_counts={v:dict(episodes=len(rows),successes=sum(r['success'] for r in rows),
                          successful_decisions_probability_down=sum(r['success'] and not d['forced'] and d['actual_logp_delta']<-1e-12
                            for r in rows for d in r['decisions'])) for v,rows in per_variant.items()}
    result=dict(status='audited',counts=counts,variants=variant_counts,new_training_episodes=0,
                replay_steps=sum(r['replay_steps'] for r in report['runs']),automatic_promotion=False)
    output=Path('data/analysis')
    (output/'decision_credit_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# Program ödülünün tek tek kararlara etkisi','',
           'Önceki dokuz discovery koşusunun 2304 kendi programı ve 994 öz-pekiştirme adımı yeniden hesaplandı. Son endpoint ağırlık/baseline/sayaçları eşleşti. Yeni eğitim yok.','',
           f"Serbest seçimler: {counts['sampled_decisions']}; zorunlu seçimler: {counts['forced_decisions']} (sıfır gradyan).",
           f"Başarılı programlardaki {counts['successful_decisions']} seçimin {counts['successful_decisions_probability_down']} tanesinin olasılığı toplam güncellemede azaldı.",
           f"Negatif advantage alan {counts['negative_advantage_decisions']} seçimin {counts['negative_advantage_decisions_probability_up']} tanesinin olasılığı arttı.",
           f"Program içi seçim çiftleri: {counts['opposing_gradient_pairs']}/{counts['within_program_pairs']} negatif gradyan iç çarpımı. İki operandlı ifade koşullarında ilk iki karar: {counts['expression_opposing_operand_pairs']}/{counts['expression_operand_pairs']}.",'',
           '## Yerel program değişiklikleri','',
           f"İfade koşullarında {counts['semantic_episodes']} program incelendi; {counts['failed_semantic_episodes']} başarısız. Başarısız programların {counts['one_substitution_can_succeed']} tanesi tek operand/işleç değişikliğiyle eğitim testlerini geçebiliyor.",
           f"Toplam yerel karşılaştırma: {counts['local']['decisions']}; bütün alternatiflerin aynı puanı aldığı: {counts['local']['all_substitution_rewards_equal']}.",
           f"Başarısız programlarda yerel ağırlıklı alternatif ortalamasından iyi seçim: {counts['local_failures']['locally_better_than_weighted_family']}. Bunlardan negatif bölüm advantage alan: {counts['local_failures']['local_positive_but_negative_episode_advantage']}; gerçek olasılığı azalan: {counts['local_failures']['local_positive_but_actual_probability_down']}.",'',
           '## Ölçümün anlamı ve sınırları','',
           '- Her kararın policy-gradient/entropy katkısı aynı toplam ödülle güncellenir. Ağırlık bileşenleri toplam gerçek adımı yeniden kurar; ilk derece log-olasılık etkileri türev ölçümüdür, sonlu softmax olasılık etkilerinin toplamı değildir.',
           '- Aynı readout ağırlıklarını kullanan farklı kararlar birbirini güçlendirebilir veya azaltabilir. Başarılı programın toplam iz olasılığının artması her seçim olasılığının artmasını gerektirmez. Bu policy-gradient uygulamasında tek başına işaret hatası değildir.',
           '- Yerel karşılaştırma yalnız operand/işleç ailesi içindedir ve kalan program sabittir. Değişen seçimden sonraki sinir aktivitesi yeniden üretilmedi; bu on-policy Q veya tarafsız karar advantage tahmini değildir. Yapısal alternatifler ve OUTPUT/STOP kapsam dışıdır.',
           '- Alternatif puanlar yalnız eğitim testlerindendir. Kısmi test başarısı daha iyi puan alabilir; yerel avantaj doğru genel algoritma veya biyolojik nedensellik anlamına gelmez. Özellikle aynı puanlı alternatifler anlamlı kredi ayrımı sağlamaz.',
           '- Görev etiketi, hedefler ve alternatif çözümler dış tanı içindir; actor girdisine veya eğitime verilmedi. İç connectome tekrar simüle edilmedi, önceden kaydedilmiş kendi nöral özellikleri kullanıldı. Ana model değiştirilmedi.','',
           '## Sonraki sınanabilir adım','',
           'İlk/ikinci operand kararları arasındaki ortak readout etkileşimini azaltan, görevden bağımsız karar konumuna göre readout ayrımı; eş parametreli kontrol, aynı eğitim bütçesi ve yanlış örnek/önceki beceri kontrolleriyle ayrı deney. Yerel alternatif puanları doğrudan eğitime taşınmamalıdır.',
           'Ham kayıtlar `data/runs/decision-credit-study/`; kod/girdi SHA-256 kayıtları `provenance.json`.']
    (output/'decision_credit_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
