# Çıktı uzaklığıyla sınırlı ödül karşılaştırması

Üç seed, aynı 200 güncellemeli kaynak, 128 eğitim/seed; toplam 768 eğitim ve 672 değerlendirme. Hatalı çalışan programlara yalnız eğitim testlerinde en fazla +0,1 yakınlık bonusu; yanlış ödül negatif, tam başarı 1, invalid/çıktısız/timeout cezası aynı.

| Yöntem / aşama | identity | artırma | azaltma | iki kat |
|---|---:|---:|---:|---:|
| original / before | 4/12 | 0/12 | 0/12 | 0/12 |
| original / training | 42/96 | 4/96 | 1/96 | 3/96 |
| original / after | 6/24 | 0/24 | 2/24 | 1/24 |
| original / after_zero | 7/24 | 2/24 | 0/24 | 0/24 |
| original / after_wrong | 9/24 | 1/24 | 0/24 | 1/24 |
| distance / before | 4/12 | 0/12 | 0/12 | 0/12 |
| distance / training | 33/96 | 5/96 | 1/96 | 5/96 |
| distance / after | 8/24 | 0/24 | 0/24 | 1/24 |
| distance / after_zero | 6/24 | 1/24 | 0/24 | 0/24 |
| distance / after_wrong | 10/24 | 1/24 | 0/24 | 1/24 |

Yeni görevler: original 4.2%, distance 1.4%.
Önceden belirlenen eşik: geçmedi. `{'new_task_threshold': False, 'beats_original': False, 'learning_gain': True, 'interventions_below_live': False, 'identity_retained': True, 'constant_outputs_not_increased': True, 'no_timeouts': True}`.
Normal heldout davranışları: original `{'attempts': 96, 'constant_outputs': 45, 'identity_on_new_tasks': 29, 'executable': 96, 'mean_absolute_error': 1578.9937500000008, 'mean_proximity': 0.21963910755751137}`, distance `{'attempts': 96, 'constant_outputs': 43, 'identity_on_new_tasks': 31, 'executable': 96, 'mean_absolute_error': 2296.9020833333343, 'mean_proximity': 0.21617236852718758}`.
Timeout `{'original': 0, 'distance': 0}`; gözlenen bonus aralığı 0.000000..0.050000.

- Ortalama hata/yakınlık aynı gizli testlerde dış ölçümdür; öğrenmeye verilmedi. Sabit çıktı beş ayrı gizli girdide aynı çıktıdır. Yeni görevlerde identity davranışı yanlış da olsa ayrıca kaydedildi. Hata azalması tam doğru program üretimini kanıtlamaz.
- Shaped reward önceki-ödül nöral geri bildirimine de girer; yalnız gradient ölçeği müdahalesi değildir. Değerlendirme her koşulda eski evaluator/ödül ile yapıldı. Eğitim ödülü ortalamaları doğrudan başarı karşılaştırması olarak yorumlanmamalıdır.
- İç connectome sabit, sekiz ölçülmüş nöral özellik ve aynı actor başlangıcı korundu. Görev etiketi/ham hedefler actor girdisine eklenmedi, hazır alternatif program eğitimi ve öz-pekiştirme yok. Üç seed ve küçük aritmetik ailesi genel Python becerisini kanıtlamaz.
- Kod/kaynak hashleri, ilk programlar, eşlenmiş görev/örnek/kontroller, worker sonuçları ve şekillendirme sınırları doğrulandı. 768 güncelleme kendi izlerinden yeniden hesaplandı; altı endpoint ağırlık/baseline/sayaçları eşleşti. Gizli sonuçlar yeniden yürütüldü.
- Araştırma endpoint’i tam canlı oturum checkpoint’i değildir. Otomatik aktarım yok; ana kayıt korunur.

Ham kayıtlar `data/runs/distance-reward-study/`; özet `data/analysis/distance_reward_summary.json`.
