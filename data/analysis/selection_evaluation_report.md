# Keşif gürültüsü ve kararlı komut seçimi

Altı sabit original/distance endpoint, üç seçim koşulunda karşılaştırıldı: explore sıcaklık 2, cool sıcaklık 0,5, greedy izinli maksimum olasılık. Yeniden eğitim yok; 576 eski explore bölümü, 1152 yeni değerlendirme ve ayrı 24 restore kontrolü.

| Eğitim / seçim / kontrol | identity | artırma | azaltma | iki kat | sabit çıktı | yeni görevde identity |
|---|---:|---:|---:|---:|---:|---:|
| original / explore / live | 6/24 | 0/24 | 2/24 | 1/24 | 45/96 | 29/72 |
| original / explore / zero | 7/24 | 2/24 | 0/24 | 0/24 | 50/96 | 25/72 |
| original / explore / wrong | 9/24 | 1/24 | 0/24 | 1/24 | 45/96 | 30/72 |
| original / cool / live | 21/24 | 0/24 | 0/24 | 0/24 | 10/96 | 64/72 |
| original / cool / zero | 15/24 | 0/24 | 0/24 | 0/24 | 45/96 | 33/72 |
| original / cool / wrong | 21/24 | 0/24 | 0/24 | 0/24 | 9/96 | 65/72 |
| original / greedy / live | 24/24 | 0/24 | 0/24 | 0/24 | 0/96 | 72/72 |
| original / greedy / zero | 16/24 | 0/24 | 0/24 | 0/24 | 32/96 | 48/72 |
| original / greedy / wrong | 24/24 | 0/24 | 0/24 | 0/24 | 0/96 | 72/72 |
| distance / explore / live | 8/24 | 0/24 | 0/24 | 1/24 | 43/96 | 31/72 |
| distance / explore / zero | 6/24 | 1/24 | 0/24 | 0/24 | 52/96 | 23/72 |
| distance / explore / wrong | 10/24 | 1/24 | 0/24 | 1/24 | 42/96 | 31/72 |
| distance / cool / live | 21/24 | 0/24 | 0/24 | 0/24 | 11/96 | 63/72 |
| distance / cool / zero | 13/24 | 0/24 | 0/24 | 0/24 | 46/96 | 31/72 |
| distance / cool / wrong | 21/24 | 0/24 | 0/24 | 0/24 | 9/96 | 65/72 |
| distance / greedy / live | 24/24 | 0/24 | 0/24 | 0/24 | 0/96 | 72/72 |
| distance / greedy / zero | 8/24 | 0/24 | 0/24 | 0/24 | 64/96 | 24/72 |
| distance / greedy / wrong | 24/24 | 0/24 | 0/24 | 0/24 | 0/96 | 72/72 |

## Geçiş eşikleri

- original/cool: geçmedi, `{'new_task_threshold': False, 'beats_explore': False, 'interventions_below_live': False, 'identity_retained': True, 'constants_not_increased': True, 'no_timeouts': True}`.
- original/greedy: geçmedi, `{'new_task_threshold': False, 'beats_explore': False, 'interventions_below_live': False, 'identity_retained': True, 'constants_not_increased': True, 'no_timeouts': True}`.
- distance/cool: geçmedi, `{'new_task_threshold': False, 'beats_explore': False, 'interventions_below_live': False, 'identity_retained': True, 'constants_not_increased': True, 'no_timeouts': True}`.
- distance/greedy: geçmedi, `{'new_task_threshold': False, 'beats_explore': False, 'interventions_below_live': False, 'identity_retained': True, 'constants_not_increased': True, 'no_timeouts': True}`.

## Yorumlama ve denetim

- Bu yalnız sabit modellerin seçim yöntemi karşılaştırmasıdır. Başarının değişmesi yeni öğrenme veya genel Python becerisi değildir. Ayarlar gizli sonuçlar görülmeden sabitlendi; bu aynı testlere bakıp seçilmiş yöntemin bağımsız doğrulaması değildir.
- Sıcaklık örnekleme dağılımını değiştirir; greedy en olası komutu seçer, eşitlikte sabit ilk indeksi kullanır ve RNG tüketmez. Örnekleme gürültüsü azalınca hata azalabilir veya yanlış alışkanlık daha kararlı hale gelebilir.
- Normal, sıfır nöral çıktı ve yanlış örnek koşulları eşlenmiş görev/girdileri kullanır. Sıfır kontrolde eski bias açıktır. Sonuçlar farklı nöral/önceki-ödül geçmişlerinden sonra üretildiği için bütün program dağılımı değişebilir; yalnız tek adım sıcaklığı etkisi değildir.
- Endpoint yüklemesinde graph IDs/CSR/ağırlık/scale/condition/bias doğrulandı. Eski normal değerlendirmelerin ilk dört programı ve gizli sonucu her kayıtta tekrar eşleşti. Kod/girdi hashleri, güncelleme sayacı, eşlenmiş örnekler ve bütün gizli sonuçlar yeniden denetlendi.
- Her değerlendirme kopyada: ağırlık/baseline/connectome/update sabit; kaynak RNG ve sinir durumu korunur. Bu çalışma actor girdisine görev etiketi veya hazır program eklemedi. Ana canlı ayar/model değiştirilmedi; otomatik terfi yok.
Program farklılıkları (normal explore'a göre): `{'original': {'cool': 64, 'greedy': 64}, 'distance': {'cool': 65, 'greedy': 64}}`.
Timeout: `{'original': {'explore': 0, 'cool': 0, 'greedy': 0}, 'distance': {'explore': 0, 'cool': 0, 'greedy': 0}}`.
Ham kayıtlar `data/runs/selection-evaluation-study/`; kaynak/kod SHA-256 `provenance.json`.
