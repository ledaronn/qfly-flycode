# Karar konumuna göre ayrı readout ile ödüllü öğrenme

İlk karar / sonraki kararlar için iki ağırlık bloğu (roles), aynı tensor boyutunda ortak kontrolle (shared) karşılaştırıldı. Üç seed, aynı kaynak 200 güncellemeli model, 128 eğitim/seed; toplam 768 eğitim ve 768 değerlendirme.

| Yöntem / aşama | identity | artırma | azaltma | iki kat |
|---|---:|---:|---:|---:|
| shared / before | 4/12 | 0/12 | 0/12 | 0/12 |
| shared / training | 42/96 | 4/96 | 1/96 | 3/96 |
| shared / after | 6/24 | 0/24 | 2/24 | 1/24 |
| shared / after_zero | 7/24 | 2/24 | 0/24 | 0/24 |
| shared / after_wrong | 9/24 | 1/24 | 0/24 | 1/24 |
| roles / before | 4/12 | 0/12 | 0/12 | 0/12 |
| roles / training | 43/96 | 3/96 | 1/96 | 1/96 |
| roles / after | 12/24 | 0/24 | 2/24 | 1/24 |
| roles / after_zero | 7/24 | 3/24 | 1/24 | 0/24 |
| roles / after_wrong | 13/24 | 1/24 | 0/24 | 1/24 |
| roles / after_swap | 7/24 | 2/24 | 0/24 | 1/24 |

Yeni görev başarısı: shared 4.2%, roles 4.2%.
Önceden belirlenen geçiş eşiği: geçmedi. `{'new_task_threshold': False, 'beats_shared': False, 'learning_gain': True, 'interventions_below_live': False, 'identity_retained': True, 'no_timeouts': True}`.
Timeout: `{'shared': 0, 'roles': 0}`.

## Kontrol ve sınırlar

- İki koşulun başlangıç komut olasılıkları ve özellik normları eşit; ilk programlar aynı. Shared iki özdeş bloğu √2 ile ölçekler, roles yalnız ilgili bloğu açar. Shared bloklar redundant/tied, roles karar konumuna göre ayrı davranabilir: tensor boyutu eşitliği etkin kapasite eşitliği değildir. Ortak norm kırpması farklı gradyan toplamlarından etkilenebilir.
- İlk karar ayrılır; operand dışındaki sonraki kararlar da ikinci bloğu kullanır. Bu bütün dil için ayrı karar başlıkları değildir. Sıfır kontrolü nöral kanalları kapatır, yönlendirilmiş bias açıktır. Swap değerlendirmesi başlıkları değiştirir, sinir dinamiklerini değiştirmez.
- Yönlendirme program içindeki karar sayısından gelir; görev etiketi, hedef program veya yerel alternatif puanları actor girdisine/eğitimine eklenmedi. Gizli testler değerlendirme içindir. İç connectome sabit, yalnız readout ödülle güncellenir. Tek bir bölüm reward/baseline kullanıldı; öz-pekiştirme kapalı.
- Üç seed ve küçük aritmetik ailesiyle sınırlıdır. 18 girişli araştırma endpoint, canlı 8 girişli modelin tam oturum checkpoint’i değildir; yönlendirme protokolü olmadan yorumlanamaz. Otomatik terfi yok.

## Denetim

Kod/kaynak hashleri, eşlenmiş örnekler, tick/sayaçlar, bias kapsamı, sabit connectome ve sonlu 8×19 ağırlıklar doğrulandı. 768 güncelleme kendi kayıtlı özellik/maske/seçimlerinden yeniden kuruldu; endpoint ağırlık/baseline/sayaçları eşleşti. Gizli sonuçlar tekrar yürütüldü.
Endpoint yeniden kurma farkları: `[{'seed': 7, 'variant': 'shared', 'endpoint_max_difference': 0.0}, {'seed': 7, 'variant': 'roles', 'endpoint_max_difference': 0.0}, {'seed': 11, 'variant': 'shared', 'endpoint_max_difference': 0.0}, {'seed': 11, 'variant': 'roles', 'endpoint_max_difference': 0.0}, {'seed': 23, 'variant': 'shared', 'endpoint_max_difference': 0.0}, {'seed': 23, 'variant': 'roles', 'endpoint_max_difference': 0.0}]`.
Ham kayıtlar `data/runs/role-learning-study/`; özet `data/analysis/role_learning_summary.json`.
