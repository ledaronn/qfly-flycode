# Nöral sinyal etkileşimleriyle ödülle öğrenme

Her iki koşulda 24 geçmiş özelliği + 64 çarpım özelliği, toplam 88 giriş. Self: mevcut×mevcut; context: mevcut×ilk. Üç seçim seed’i, aynı kaynak kopyası, başlangıç politikası, örnekler ve 128 eğitim/seed.

| Temsil / aşama | identity | artırma | azaltma | iki kat |
|---|---:|---:|---:|---:|
| self / before | 4/12 | 0/12 | 0/12 | 0/12 |
| self / training | 40/96 | 5/96 | 1/96 | 5/96 |
| self / after | 9/24 | 2/24 | 1/24 | 1/24 |
| self / after_zero | 6/24 | 1/24 | 0/24 | 0/24 |
| self / after_wrong | 8/24 | 4/24 | 0/24 | 1/24 |
| context / before | 4/12 | 0/12 | 0/12 | 0/12 |
| context / training | 42/96 | 5/96 | 0/96 | 6/96 |
| context / after | 9/24 | 2/24 | 1/24 | 1/24 |
| context / after_zero | 5/24 | 2/24 | 0/24 | 0/24 |
| context / after_wrong | 12/24 | 2/24 | 1/24 | 1/24 |
| context / after_drop_interactions | 6/24 | 1/24 | 1/24 | 1/24 |

Yeni görevler: self 5.6%, context 5.6%.
Önceden yazılan geçiş eşiği: geçmedi. `{'new_task_threshold': False, 'beats_self': False, 'learning_gain': True, 'interventions_below_live': False, 'identity_retained': True, 'no_timeouts': True}`.
Timeout: `{'self': 0, 'context': 0}`; gerçek tick toplamları `{'self': 59280, 'context': 66336}`. Context toplamı ek müdahale içerir.

## Yorum ve sınırlar

- Çarpımlar sadece ölçülen nöral özelliklerden hesaplanır. Görev etiketi, ham gözlem, gizli hedef ve hazır program politikaya verilmez. Yeni ağırlıklar sıfır, eski ağırlık/bias ve öğrenme sayacı korunur.
- Kontrol parametre sayısını eşler; özellik normları ve optimizasyon dinamikleri farklı olabilir. Context katkısı ayrıca son 64 kanalı kapatarak ölçülür; ilk 24 geçmiş kanalı korunur. Sıfır müdahalesi tüm 88 kanalı kapatır.
- İfade müfredatı OUTPUT/STOP için sözdizimi desteğidir; öğrenilmiş seçim değildir. İç connectome ağırlıkları sabit, yalnız readout ödülle güncellenir. Gizli testler eğitimde kullanılmadı.
- İlk tanısal ridge ölçümünde context konum 1’de 126/240, history 132/240; konum 2’de context 108/240, history 121/240 oldu. Tanısal üstünlük gösterilmedi. Kod üretimi ayrı ölçümdür; heldout verileriyle özellik veya alpha ayarlanmadı.
- Üç seed sınırlı bir araştırma ölçümüdür. Endpoint 8×89 araştırma ağırlıklarıdır, canlı 8×9 modele doğrudan yüklenemez; tam canlı oturum geri yükleme dosyası değildir. Otomatik terfi yok.

## Denetim

Kaynak/kod hash’leri, aynı başlangıç programları, eşlenmiş örnek/kontroller, tick/sayaçlar, değişmeyen connectome ve sonlu 8×89 ağırlıklar; gizli sonuçlar yeniden yürütüldü.
Toplam 768 eğitim ve 768 değerlendirme. Ham kayıtlar `data/runs/interaction-learning-study/`.
