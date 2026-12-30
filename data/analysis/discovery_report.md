# Program keşfi ve kendi başarısından öğrenme

Üç seed (7,11,23), aynı kullanıcı kaydının kopyası; koşul başına 256 eğitim, önce 24 ve sonra 48 değerlendirme, sonrasında 24 sıfır-sinyal ve 24 yanlış-örnek kontrolü. Çözümler enjekte edilmedi; gizli testler eğitimi etkilemedi.

## Eğitimde doğru program keşfi

| Koşul | identity /192 | artırma /192 | azaltma /192 | iki kat /192 | Ek öz-pekiştirme adımı |
|---|---:|---:|---:|---:|---:|
| free | 75 | 3 | 2 | 1 | 0 |
| expression | 83 | 11 | 1 | 10 | 0 |
| expression_replay | 88 | 20 | 1 | 34 | 994 |

## Eğitim sonrası bütün gizli testlerden geçen programlar

| Koşul | identity /36 | artırma /36 | azaltma /36 | iki kat /36 |
|---|---:|---:|---:|---:|
| free | 18 | 2 | 0 | 1 |
| expression | 13 | 1 | 0 | 3 |
| expression_replay | 9 | 6 | 0 | 12 |

## Öz-pekiştirme kontrolleri

| Kontrol | identity /18 | artırma /18 | azaltma /18 | iki kat /18 |
|---|---:|---:|---:|---:|
| after_matched | 4 | 2 | 0 | 6 |
| after_zero | 6 | 1 | 0 | 2 |
| after_wrong | 3 | 1 | 0 | 8 |

Önceden yazılan %25 yeni görev eşiği ve kontrol koşulları: geçmedi. Otomatik model değişimi yapılmadı.
Timeout toplamları: {'free': 0, 'expression': 0, 'expression_replay': 0}.

`after_matched`, her seed için son değerlendirmenin ilk 24 programıdır; sıfır/yanlış örnek kontrolleriyle aynı görev ve girdi sırasını kullanır. Tam değerlendirme ve eşlenmiş alt küme ayrı gösterilir.
Azaltma başarısı 0/36. Identity, ifade koşulunda 13/36, öz-pekiştirmede 9/36. Eşlenmiş yeni görevlerde canlı sinyal 8/54, sıfır sinyal 3/54, yanlış örnek 9/54. Bunlar üç seed’li sınırlı ölçümlerdir; güvenilir aritmetik beceri iddiası değildir.

## Nasıl yorumlanmalı?

- İfade müfredatı tek değer veya tek ikili ifadeyle arama alanını daraltır. OUTPUT/STOP gerektiğinde tek seçenektir; bu sözdizimi desteği öğrenilmiş başarı değildir. Geçerli ifade hâlâ göreve yanlış cevap verebilir.
- Öz-pekiştirme, yalnız ajanın kendisinin üretip eğitim testlerinden geçirdiği programların nöral izlerini kullanır. Görev adları yalnız replay bankasını dengelemek içindir; politikaya verilmez. Mevcut ödül gradyanına ek, off-policy çapraz entropi adımıdır.
- Yeniden kullanılan izde olasılığın artması, yeni girdilerde doğru program üretiminin kanıtı değildir. İlk başarılı izlerin ödül öncesi/sonrası ve deney sonu log-olasılıkları JSON özetinde yer alır. Tek bir başarıdan sonra sınırlı değerlendirmede başarı olmaması, tek başına unutma değildir.
- Bütün koşullar önceki deneysel göreli kodlama/yumuşak çıkış/36 ms bekleme sinyalini kullanır; bunlar mevcut canlı modelde açılmış değildir. Bu karşılaştırma insan öğreticiliği veya connectome iç plastisitesi deneyi değildir.
- `endpoint.npz` dosyaları araştırma adaylarının ağırlık kaydıdır; canlı oturumun tam geri yükleme dosyası değildir. Yeniden değerlendirmede aynı world ve nöral sinyal adaptörleri gereklidir.
- Program bütçeleri eşittir; ifade programları 3–5 komut olduğundan nöral hesaplama ve süre bütçeleri eşit değildir. Örnek/test sıraları eşlenmiştir; ek öz-pekiştirme adımları ayrı sayılır.
- Başarısız koşullar tutulur. Yeni görev eşiği geçmiyorsa daha fazla keşif veya replay tek başına çözüm olarak sunulmaz.

## Denetim

Kaynak hash, görev/örnek sıraları, nöral iz/maskeler, replay kaynağının gerçekten başarılı olması, güncelleme sınırları, sonlu ağırlıklar ve gizli başarılar tekrar kontrol edildi.
Toplam 2304 eğitim ve 1080 değerlendirme. Deney adayları kullanıcı modeline aktarılmadı.
Kaynak SHA-256: `69f08a50ba0e20dffe354adf5b613f4b2cb651c3a7b97e2f8b972eadca4e9ff4`.
Ham kayıtlar: `data/runs/discovery-reinforcement/`.
