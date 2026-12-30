# Karar penceresi ve ödülle öğrenme

Aynı kullanıcı kaydından üç seçim seed’i (7,11,23). Her koşulda 128 eğitim/seed; önce 16, sonra 48 program değerlendirmesi ve 48’er sıfır/yanlış örnek kontrolü. Yalnız 12/36 ms karar penceresi değişti.

| Pencere / aşama | identity | artırma | azaltma | iki kat |
|---|---:|---:|---:|---:|
| 12 ms / before | 4/12 | 0/12 | 0/12 | 0/12 |
| 12 ms / training | 42/96 | 4/96 | 1/96 | 3/96 |
| 12 ms / after | 11/36 | 0/36 | 4/36 | 2/36 |
| 12 ms / after_zero | 9/36 | 3/36 | 0/36 | 0/36 |
| 12 ms / after_wrong | 16/36 | 1/36 | 2/36 | 1/36 |
| 36 ms / before | 4/12 | 0/12 | 0/12 | 0/12 |
| 36 ms / training | 44/96 | 4/96 | 1/96 | 4/96 |
| 36 ms / after | 17/36 | 1/36 | 2/36 | 3/36 |
| 36 ms / after_zero | 9/36 | 3/36 | 0/36 | 0/36 |
| 36 ms / after_wrong | 17/36 | 1/36 | 3/36 | 3/36 |

Eğitim satırları görünür eğitim testlerinden geçen programları sayar; diğer satırlar bütün gizli testlerden geçen yeni programları sayar. Gizli testler eğitimi etkilemedi.

Eğitim sonrası yeni görevlerin toplam başarı oranı: 12 ms 5.6%, 36 ms 5.6%. 36 ms eğitim öncesi 0.0%; eşlenmiş sıfır kontrolü 2.8%, yanlış örnek kontrolü 6.5%.

Önceden yazılan geçiş eşiği: geçmedi. Bileşenler: `{'new_task_threshold': False, 'beats_short': False, 'learning_gain': True, 'paired_controls_below_live': False, 'identity_retained': True, 'no_timeouts': True}`.
Bu ölçümde uzun pencere yeni görevlerde kısa pencereyi geçmedi.
Timeout: `{'12': 0, '36': 0}`. Gerçek simülasyon tick toplamları: `{'12': 70536, '36': 149112}`.

## Sınırlar

- Göreli örnek kodlaması, yumuşak sekiz nöral çıkış, ilk 36 ms bekleme, sıcaklık 2, entropy 0.05 ve signed reward ortak. İç connectome bağlantıları sabit, yalnız readout ödülle öğrenir.
- İfade müfredatı her görevde aynıdır. OUTPUT/STOP zorunlu sözdizimi desteğidir; öğrenilmiş seçim sayılmaz. Öz-pekiştirme kullanılmadı; hazır çözümler veya görev etiketleri politikaya verilmedi.
- Program bütçeleri eşit, nöral hesaplama ve süre bütçeleri farklıdır. Başarı farkı tek başına hesaplama verimliliği veya biyolojik üstünlük kanıtı değildir. Üç seçim seed’i sınırlı bir araştırma ölçümüdür.
- Önceki tanısal sınıflandırma görevi ile bu ödülle program üretimi farklı ölçümlerdir. Örnek ayrımının daha iyi ölçülmesi, tek başına Python öğreniminde artış kanıtı değildir.
- Eğitim öncesi ve sonrası değerlendirmeler öğrenmez; örnek sırası ve RNG başlangıcı eşlenir. Kontroller son testle aynı sayıda program kullanır.
- Endpoint dosyaları araştırma ağırlık kayıtlarıdır; tam canlı oturum değildir. Aynı world/sinyal adaptörleri olmadan canlı modele yüklenemez. Otomatik model değişimi yapılmadı.

## Denetim

Kaynak ve kod hash’leri, dengeli eşlenmiş görev/örnek sıraları, gerçek tick sayıları, sayaç artışı, sonlu 8×9 readout ağırlıkları ve yeniden yürütülen gizli test sonuçları doğrulandı.
Tam bütçede toplam 768 eğitim ve 960 değerlendirme; ham kayıtlar `data/runs/window-learning-study-final/`.
