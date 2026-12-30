# Nöral geçmişle ödülle öğrenme

Aynı kullanıcı modelinden üç seçim seed’i. 24 özellikli geçmiş ve eş boyutlu mevcut-sinyal-tekrarı kontrolü; 128 eğitim/seed. Program bütçesi ve nöral karar süresi aynı, örnek sıraları eşlenmiş. İlk politika aynı, yeni ağırlıklar sıfır.

## Dış tanı: örneklerden görev ayrımı

| Karar konumu | mevcut 8 | tekrar 24 | geçmiş 24 |
|---|---:|---:|---:|
| 0 | 111/240 | 111/240 | 111/240 |
| 1 | 78/240 | 78/240 | 132/240 |
| 2 | 81/240 | 81/240 | 121/240 |

Bu sınıflandırıcı yalnız ölçüm içindir; görev etiketleri ajanın politikasına verilmedi. Tanı seed’leri eğitimdeki seçim seed’lerinden farklıdır.

## Gerçek Python programları

| Temsil / aşama | identity | artırma | azaltma | iki kat |
|---|---:|---:|---:|---:|
| repeat / training | 43/96 | 4/96 | 0/96 | 4/96 |
| repeat / before | 4/12 | 0/12 | 0/12 | 0/12 |
| repeat / after | 13/24 | 2/24 | 0/24 | 1/24 |
| repeat / after_zero | 7/24 | 1/24 | 0/24 | 0/24 |
| repeat / after_wrong | 13/24 | 1/24 | 0/24 | 1/24 |
| history / training | 42/96 | 5/96 | 1/96 | 6/96 |
| history / before | 4/12 | 0/12 | 0/12 | 0/12 |
| history / after | 7/24 | 2/24 | 1/24 | 1/24 |
| history / after_zero | 5/24 | 1/24 | 0/24 | 0/24 |
| history / after_wrong | 10/24 | 2/24 | 1/24 | 1/24 |
| history / after_drop_history | 6/24 | 0/24 | 2/24 | 1/24 |

Yeni görevler: repeat 4.2%; history 5.6%.
Önceden yazılan geçiş eşiği: geçmedi. `{'new_task_threshold': False, 'beats_repeat': True, 'learning_gain': True, 'interventions_below_live': False, 'identity_retained': False, 'no_timeouts': True}`.
Timeout: `{'repeat': 0, 'history': 0}`. Tick toplamları: `{'repeat': 58536, 'history': 66336}`; history ek müdahale değerlendirmesi içerdiğinden bu toplamlar eşit bütçeler değildir.

## Neyi ölçtük?

- Geçmiş mevcut, önceki ve ilk kararın ölçülmüş yumuşak nöral çıkışlarından oluşur. İlk sinyal program boyunca sabitlenir, bütün bağlam yeni programda sıfırlanır. Ham gözlem, görev etiketi, gizli hedef veya doğru çözüm eklenmez.
- Repeat aynı 24 boyutta mevcut sinyali üç kez verir. Bu kontrol parametre sayısını eşler; yalnız boyut artırma ve geçmiş taşıma ayrılır. Özellik normları/optimizasyon dinamikleri yine farklı olabilir.
- Sıfır kontrolü bütün 24 kanalı; drop_history yalnız önceki/ilk 16 kanalı kapatır. Gerçek LIF dinamiği değiştirilmez. Yanlış örnek yalnız verilen y değerlerini değiştirir; gerçek görev testleri aynı kalır.
- Eğitim görünür test ödülüyle readout’u günceller; gizli testler yalnız değerlendirmedir. İç connectome sabit; genel Python veya biyolojik bellek iddiası yoktur. Ortak ifade müfredatı OUTPUT/STOP için sözdizimi yardımıdır.
- Önceki tanısal sınıflandırmada geçmiş ayrımı artırdı; bu, ödülle kod üretim artışıyla aynı ölçüm değildir. Üç seed sınırlı bir araştırma karşılaştırmasıdır.
- Endpoint’ler 8×25 araştırma ağırlıklarıdır; tam canlı kayıt değildir. Aynı geçmiş/sinyal adaptörü gereklidir, mevcut canlı 8×9 modele doğrudan yüklenemez. Otomatik terfi yapılmadı.

## Denetim

Kaynak/kod hash’leri, ilk programların eşitliği, görev/girdi ve kontrol eşleşmeleri, ölçülen süreler, sayaçlar, sonlu genişletilmiş ağırlıklar ve yeniden yürütülen gizli sonuçlar geçti.
Toplam 768 eğitim ve 768 değerlendirme. Ham kayıtlar `data/runs/history-learning-study/`.

Oturum kesintisinden sonra yalnız eksik son geçmiş-kapat kontrolü kaydedilmiş endpoint’ten tamamlandı. Eğitim tekrarı 0; endpoint’in normal program/sonuçlarını eşleyen 32 ek doğrulama deney bütçesinden ayrı tutuldu. `recovery.json` kurtarma kaydıdır.
