# Readout bağımlılığı: ölçekleme ve bias kontrolü

Sonuçların doğrulanma tarihi: 26 Eylül 2026. Önceki deney: [gerçek-connectome pilotu](real_connectome_report.md).

**Sonuç:** Nöral çıktı özelliklerinin ölçeklenmesi, bu sınırlı pilotta identity başarısını %12,67'den %52'ye çıkardı. Ayrı müdahale değerlendirmesinde değişen nöral aktivite kaldırılınca başarı düşüyor. Böylece önceki pilotta ölçülen zayıf readout bağımlılığı önemli ölçüde giderildi. Bu sonuç, MaleCNS anatomisinin başka bütün ağlardan üstün olduğunu veya biyolojik beynin aritmetik öğrendiğini göstermez.

## Değişiklik ve korunan koşullar

Önceden sekiz çıktı popülasyonunun ateşleme oranı teorik maksimuma bölünüyordu. Seyrek aktivitede bu özellikler, sabit bias girdisi 1 yanında küçük kalıyordu. Yeni yol her popülasyona sabit bir kazanç uygular ve sonucu [0,1] aralığında sınırlar. Sıfır aktivite sıfır kalır; çıkarma/merkezleme ile yapay aktivite üretilmez. Gözlem veya girdi nöronları readout'a doğrudan verilmez.

Kazançlar eğitim başlamadan önce seed 2026 ile Stage 0–2'de 20'şer eğitimsiz bölümün 261 karar penceresinden çıkarıldı. Her kanal için p95, en az 1/64 payda ile kullanıldı. Tamamen sessiz kanal olsaydı kazancı 1 kalacaktı; örneklemde böyle kanal yoktu. Ölçek hesabı başarı/ödül etiketlerine göre optimize edilmedi. Gözlemde önceki bölüm geri bildirimi bulunması eski world davranışıdır ve korunmuştur.

| Token | Kazanç |
| --- | ---: |
| INPUT | 64 |
| CONST_0 | 32 |
| CONST_1 | 64 |
| ADD | 64 |
| SUB | 64 |
| MUL | 64 |
| OUTPUT | 32 |
| STOP | 32 |

Kalibrasyon örneklerinde kanal başına kırpma oranı %0–3,45; en seyrek iki kanal yalnızca pencerelerin yaklaşık %4,21 ve %2,30'unda aktif. Ölçekleme mevcut bilgiyi güçlendirir; eksik bilgiyi oluşturmaz.

Graf, NT işaretleri, ham sinapslar, LIF parametreleri, 12 ms karar penceresi, giriş akımı, popülasyon ID'leri, ödül ve öğrenme oranı korunmuştur. Aynı 10.000 nöron ve conservative filtre sonrası 95.982 bağlantı kullanılır. İç bağlantılar eğitilmez; öğrenen bölüm readout'tur.

## Protokol ve kontroller

- İki yeni varyant: `scaled_bias` ve `scaled_no_bias`. Eski `raw_bias` pilotu yeniden eğitilmeden referans olarak kullanıldı. Bu, tam faktöriyel tasarım değildir; ham özellik + bias kapalı hücresi yoktur.
- Her yeni varyant: original/shuffled/frozen, seed 7/11/23, Stage 0→1→2, aşama başına 100 eğitim bölümü. Her aşama öncesi ve sonrası 100'er ayrı değerlendirme bölümü. Aşamalar arasında ağırlıklar taşınır.
- Kazançlar original üzerinde bir kez çıkarılır ve bütün kontrollere aynen uygulanır. Bias kapalıyken sabit özellik sıfırdır; bias sütunu gradyanla öğrenmez. Varsayılan eski davranış bias açık kalır.
- 54 yeni koşu, **5.400 eğitim bölümü ve 10.800 pilot değerlendirme bölümü**. Eski 27 koşu ve model dosyaları korunmuştur.
- Üç varyantın toplam 81 son durumu için 20'şer bölümde koşullu politika duyarlılığı; ayrıca 100 canlı ve 100 sıfır özellikli bölümle eş seed'li tam bölüm müdahalesi. Toplam 1.620 koşullu tanı ve 16.200 müdahale değerlendirme bölümü; eğitim yoktur.
- İlk iki seed'de artış görülmesinden sonra eklenen, açıkça **sonradan tasarlanmış** kontrol: original son durumları, aynı eğitim öncesi örneklerden hesaplanan sabit ortalama özellik vektörüyle 100'er bölüm değerlendirilir. Üç varyant × üç seed × üç aşama = 2.700 bölüm. Bu ek kontrol yeni eğitim veya ölçek ayarı yapmaz.

Sayılar örneklemeli bölümleri belirtir; değerlendiricinin ek greedy kontrolü bu bütçe toplamlarına dahil değildir. Ana protokol eğitimden önce [protocol.json](../runs/readout-dependence/protocol.json) içine yazılmıştır. Sabit ortalama kontrolünün sonradan eklenmesi proje durum kaydında belgelenmiştir.

## Eğitim sonrası başarı

Her hücre üç seed'in 100'er bölümden hesaplanan ortalama başarı oranıdır. Keşfedilen en iyi programın skoru değildir.

| Varyant / koşul | Stage 0: geçerlilik | Stage 1: sabit 1 | Stage 2: identity |
| --- | ---: | ---: | ---: |
| Eski ham özellik + bias / original | %90,00 | %13,67 | %12,67 |
| Ölçekli + bias / original | **%95,33** | **%30,00** | **%52,00** |
| Ölçekli + bias / shuffled | %90,00 | %15,67 | %11,33 |
| Ölçekli + bias / frozen | %79,67 | %5,00 | %8,00 |
| Ölçekli, bias kapalı / original | %92,67 | %14,00 | %32,67 |
| Ölçekli, bias kapalı / shuffled | %79,67 | %5,00 | %8,00 |
| Ölçekli, bias kapalı / frozen | %79,67 | %5,00 | %8,00 |

Ölçekli + bias original identity sonuçları seed 7/11/23 için **%43 / %56 / %57**; eski sonuçlar **%12 / %18 / %8**. Artış üç seed'de de görüldü. Bu bütçede bias'ı tamamen kapatmak performansı düşürüyor; sonraki referans için ölçekli + bias açık konfigürasyon daha uygun görünüyor.

## Aktivite karar üzerinde etkili mi?

Bu tablo eğitim sonrası ana tablodan ayrı bir değerlendirme RNG'si kullanır. Her satırda canlı/sıfır/sabit değerlendirmeler aynı seed ile başlar, aynı syntax maskesi kurallarını kullanır ve öğrenmez. Müdahale eylemleri değiştirebildiği için sonraki program ve geri bildirim durumları da farklılaşabilir; bu tam bölüm müdahalesinin parçasıdır.

| Varyant | Aşama | Canlı nöral özellik | Sıfır özellik | Sabit ortalama özellik |
| --- | --- | ---: | ---: | ---: |
| Eski ham + bias | Stage 1 | %11,67 | %11,67 | %11,67 |
| Eski ham + bias | Stage 2 | %9,67 | %10,00 | %9,67 |
| Ölçekli + bias | Stage 1 | **%32,67** | %13,67 | %18,67 |
| Ölçekli + bias | Stage 2 | **%51,67** | %13,00 | %31,00 |
| Ölçekli, bias kapalı | Stage 1 | **%17,00** | %4,33 | %11,00 |
| Ölçekli, bias kapalı | Stage 2 | **%32,00** | %4,33 | %18,67 |

Ölçekli + bias modelinde identity başarısı sıfırlamayla **38,67 yüzde puan**, sabit ortalamayla **20,67 yüzde puan** azalıyor. Sabit ortalama hâlâ %31 başarı sağladığı için bütün kazanımı duruma göre değişen aktiviteye bağlamak doğru olmaz. Bununla birlikte canlı aktivitenin sabit ortalamayı aşması, yalnızca genel bir aktivite düzeyinden daha fazlasının kullanıldığını destekler.

Aynı ziyaret edilen durum ve maske altında özellik sıfırlamanın eylem dağılımına etkisi:

| Varyant | Stage 0 TV | Stage 1 TV | Stage 2 TV | Stage 2 en olası eylem değişimi |
| --- | ---: | ---: | ---: | ---: |
| Eski ham + bias | 0,000078 | 0,000180 | 0,000397 | %0 |
| Ölçekli + bias | 0,069056 | 0,237122 | **0,334143** | %19,88 |
| Ölçekli, bias kapalı | 0,078767 | 0,221470 | 0,366810 | %79,84 |

TV, dağılımlar arasındaki total variation uzaklığıdır; başarı oranı değildir. Bias kapalı sıfır sinyalde bütün izinli eylemler eşit olasılıklıdır; greedy eşitlik bozma kuralı bu koşuldaki yüksek eylem değişim oranını etkiler. Tek başına greedy değişiminden yararlılık sonucu çıkarılmadı.

## Doğrulama ve sınırlamalar

İki yeni varyantın seed/kontrol ön kararlılık sınamaları geçti. Ölçekleme dinamik motorun dışındadır; testler aynı uyarım altında voltajların ve spike dizilerinin değişmediğini doğrular. Bağlantılar kesilince büyütülmüş özellikler de sıfır kalır; girdi bypass'ı yoktur.

54 yeni + 27 eski koşunun kayıt sayıları ve bölüm sıraları, değerlendirme bütçeleri, sonlu ağırlıklar, donmuş readout, bias kapalı sütunun sıfır kalması, endpoint hash'leri ve ölçek metadata'sı kontrol edildi. Eski 27 endpoint'in önceki doğrulama hash'leri aynıdır. Eğitimde kullanılan üretim kodunun başlangıç hash'leri eşleşir; sonradan eklenen kontrol ve testin hash'leri ayrıca kaydedildi. [Doğrulama kaydı](../runs/readout-dependence/verification.json).

Üç seed ve dar görev setiyle genelleme ya da istatistiksel anlamlılık iddiası yoktur. Shuffled grafın çıktı aktivitesi büyük ölçüde zayıflar; bu kontrol aktivite dağılımı eşlenmiş değildir. Ayrıca uçların karıştırılması ham graf üzerinde yapıldığından, NT filtresinden sonraki her düğümün derecesinin korunduğu varsayılamaz. Original üstünlüğü tek başına özel biyolojik anatomi üstünlüğünü kanıtlamaz.

Canlı/sabit farkı girdiyi, program konumunu ve önceki geri bildirimi içeren değişen durumun etkisini birlikte ölçer; aritmetik girdisinin tek başına temsil edildiğini kanıtlamaz. Sabit ortalama müdahalesiyle bütün zamansal/dağılımsal özellikler eşlenmez. Son durum NPZ'leri deney endpoint'leridir; tam yeniden başlatılabilir legacy checkpoint değildir.

Bu aşamada **10 yeni test** eklendi. Son tam suite: **217 passed in 19.70s**. Windows sandbox'ın pytest geçici klasör erişim sorunu nedeniyle aynı suite yeni bir proje içi `--basetemp` ile sandbox dışında çalıştırıldı; test atlanmadı veya değiştirilmedi. Komut, sonuç ve ortam sorunları [test_verification.json](../runs/readout-dependence/test_verification.json) ve [PROJE_DURUMU.md](../../PROJE_DURUMU.md) içinde saklanır.

## Karar ve devam noktası

Ölçekli + bias açık modeli sonraki deney için referans olarak koru. Mevcut ham-model varsayılanları geriye uyumluluk için değiştirilmedi; yeni davranış açık config ile seçilir.

**Henüz increment'e geçme.** Sabit çıktı başarısı %30, identity %52; güvenilir görev çözümü sağlanmış değil. Sonraki sınırlı deney, Stage 1–2'de farklı örnekler üzerinde genellemeyi ve aktivite düzeyi eşlenmiş kontrolleri sınamalı. Amaç, öğrenilmiş sabit bir program tercihinden öte görev girdisine bağlı üretimi ayırmak olmalı. Daha uzun eğitim veya iç plastisite bu raporun kapsamında çalıştırılmadı.

## Dosyalar ve tekrar çalıştırma

- [Makine tarafından okunabilir toplu sonuç](../runs/readout-dependence/summary.json)
- [Özellik kalibrasyonu](../runs/readout-dependence/feature_calibration.json) ve aynı klasörde `feature_samples.npy`
- [Ölçekli + bias config](../runs/readout-dependence/scaled_bias.yaml), [bias kapalı config](../runs/readout-dependence/scaled_no_bias.yaml)
- Her varyantın klasöründe `report.json`, `preflight.json`, `config.yaml`, seed/koşul/aşama bazında `metrics.jsonl`, `summary.json`, `endpoint.npz`
- Aynı kökte `*_diagnostics.json`, `*_constant.json`, `source_hashes.json`, `final_source_hashes.json`

Yeni, kullanılmamış bir çıktı klasöründe protokolü yeniden çalıştırmak için:

```powershell
.\.venv\Scripts\python.exe -m experiments.readout_dependence --output data/runs/readout-dependence-reproduction
```

Bu komut iki yeni pilotu ve sıfır özellik tanılarını üretir. Eski referansın tanısı `experiments.diagnose_readout`, sonradan eklenen sabit ortalama değerlendirmesi `experiments.constant_activity_control` ile ayrı çalıştırılır; mevcut sonuç klasörleri bilerek ezilmez.
