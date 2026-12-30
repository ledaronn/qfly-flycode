# MaleCNS v1.0: alt ağ, kalibrasyon ve sınırlı pilot raporu

Tarih: 22 Eylül 2026. Sonuç: gerçek ölçülmüş bağlantılarla çalışan, kararlı ve girdiye duyarlı bir nöral simülasyon elde edildi. Ancak bu pilot, connectome yapısının program sentezine yarar sağladığını göstermedi. Increment eğitimine geçilmesi önerilmiyor.

Ham veri fiziksel olarak `flybrain/malecns-v1.0/` altında: annotation, neurotransmitter ve connectome-weight Feather tabloları; toplam 1.109.008.094 bayt. Boyut, CRC32C ve kayıtlı SHA-256 değerleri doğrulandı. Eski `data/raw/malecns-v1.0/` yolu bu klasöre junction olarak bağlanır; ikinci kopya değildir. Kaynak [MaleCNS resmi indirme sayfası](https://male-cns.janelia.org/download/), lisans CC-BY-4.0. Bu veri, kullanıcının belirttiği [Google MaleCNS yazısındaki](https://blog.google/innovation-and-ai/technology/research/male-fruit-fly-brain-map/) projedir. İndirilenler yapısal tablolardır; bütün EM görüntüleri, morfolojiler veya biyolojik dinamiklerin birebir kopyası değildir.

Korunan Traced arşivi 165.122 nöron, 25.563.197 kenar ve 124.025.046 sinaps içerir. Pilot bütün bu arşivi simüle etmez: aşağıdaki C alt ağının işaret filtresinden geçen 95.982 bağlantısını kullanır. Eski veri pipeline'ı ve sentetik deneyler korunmuştur.

## 1. Üç alt ağ ve seçim gerekçeleri

Annotation şeması ham tablodan incelendi; ayrıntılı veri tipleri ve doluluk sayıları [annotation_schema.json](subgraphs/annotation_schema.json) içindedir. `superclass`, `class`, `subclass`, `type`, `supertype`, `instance`, `somaSide`, `rootSide`, `somaNeuromere`, `entryNerve`, `exitNerve`, `receptorType` ve başka eşleme alanları bulunur. Genel bir `region` kolonu yoktur; soma/nerve alanları kenar bazında ROI bilgisi anlamına gelmez. İşlenmiş arşivin dar şemasına yeni alanlar zorla eklenmedi; analiz ham annotation kayıtlarını bodyId üzerinden birleştirir.

Traced popülasyondaki örnek sınıflar: ol_intrinsic 89.390; cb_intrinsic 32.160; vnc_intrinsic 13.151; visual_projection 9.201; vnc_sensory 6.365; cb_sensory 4.868; ol_sensory 4.114; ascending 1.846; descending 1.314; vnc_motor 708; visual_centrifugal 563; sensory_ascending 537; cb_motor 107. Bunlar programlama için doğal bir biyolojik kod alanı iddiası olmadan seçimde kullanıldı.

Tam Traced grafın 539 weakly connected component'i (WCC), 1.721 strongly connected component'i (SCC) var; en büyükleri sırasıyla 164.581 ve 163.397 nöron.

| Aday | Seçim | Gerekçe |
| --- | --- | --- |
| A: connected_core | En büyük SCC içinde, yüksek dereceye öncelik vererek komşu sınırından büyüme | Yoğun ve karşılıklı erişilebilir çekirdek |
| B: sensory_central_output | En büyük WCC içinde, sensory/central/output için %15/%70/%15 hedefiyle bağlı büyüme | Girdi, merkezi işlem ve çıktı adaylarını birlikte tutma |
| C: random_connected | En büyük WCC içinde seed 2026 ile rastgele komşu sınırından büyüme | Bağlılığı koruyan seçim kontrolü |

Her biri 10.000 nörondur ve seçilen düğümler arasındaki ölçülmüş kenarların tamamını korur. C, bağımsız rastgele 10.000 düğüm kesiti veya yeniden kablolanmış sentetik ağ değildir. Sınırdan örnekleme de bütün bağlı alt ağlar üzerinde uniform örnekleme değildir. A/B/C aynı yoğunlukta olmadığından aralarındaki fark yalnızca biyolojik bölge farkı olarak yorumlanamaz.

Üretici: `experiments/select_connectome.py`. Her adayın klasöründe YAML, JSON, Markdown, `circuit.npz`, `neurons.parquet`, `neuron_ids.npy` ve `populations.json` vardır: [A](subgraphs/connected_core/report.md), [B](subgraphs/sensory_central_output/report.md), [C](subgraphs/random_connected/report.md).

## 2. Sağlık istatistikleri

Aşağıdaki tablo işaret filtresinden **önceki** ölçülmüş alt ağları gösterir. Kenar sayısı ve sinaps sayısı farklıdır; bir kenarın ağırlığı birden fazla sinapsı temsil edebilir.

| Ölçüm | A | B | C |
| --- | ---: | ---: | ---: |
| Nöron | 10.000 | 10.000 | 10.000 |
| Kenar | 1.740.691 | 1.720.251 | 123.683 |
| Sinaps | 15.032.124 | 14.739.703 | 627.234 |
| İzole nöron | 0 | 0 | 0 |
| Ortalama giriş/çıkış derecesi | 174,0691 | 172,0251 | 12,3683 |
| Medyan giriş / çıkış derecesi | 151 / 147 | 148 / 145 | 8 / 9 |
| WCC / en büyük oranı | 1 / %100 | 1 / %100 | 1 / %100 |
| SCC / en büyük oranı | 1 / %100 | 1 / %100 | 484 / %94,98 |
| Bilinmeyen NT oranı | %2,65 | %2,73 | %1,91 |
| Ham ağırlık min / medyan / max | 1 / 2 / 2591 | 1 / 2 / 2591 | 1 / 2 / 1293 |
| Ham ağırlık ortalaması | 8,63572 | 8,56834 | 5,0713 |
| Ham ağırlık p95 / p99 | 36 / 103 | 36 / 103 | 18 / 50 |
| Girdi / çıktı adayı nöron | 1050 / 1266 | 1500 / 1500 | 1391 / 290 |

NT dağılımları nöron sayısıdır:

| NT | A | B | C |
| --- | ---: | ---: | ---: |
| Acetylcholine | 4196 | 4422 | 6465 |
| GABA | 3204 | 3090 | 1388 |
| Glutamate | 2009 | 1909 | 1802 |
| Histamine | 8 | 8 | 114 |
| Dopamine | 266 | 246 | 31 |
| Octopamine | 33 | 33 | 5 |
| Serotonin | 19 | 19 | 4 |
| Unclear | 265 | 273 | 189 |
| Eksik | 0 | 0 | 2 |

Conservative filtre bağlılığı değiştirir:

| Ölçüm | A | B | C |
| --- | ---: | ---: | ---: |
| Kalan kenar | 1.302.280 | 1.296.665 | 95.982 |
| Kalan sinaps | 12.046.452 | 11.874.923 | 509.045 |
| WCC / en büyük oranı | 1 / %100 | 1 / %100 | 92 / %99,08 |
| SCC / en büyük oranı | 2593 / %74,08 | 2481 / %75,20 | 2740 / %72,18 |

Dolayısıyla seçilen C grafı ham haliyle bağlı olsa da efektif simülasyon grafı tamamen bağlı değildir. Diğer işaret politikalarının da dışlanan kenar/sinaps ve bileşen sonuçları aday JSON raporlarında saklanır.

## 3. NT işaret politikaları

Üçü de simülasyon varsayımıdır; biyolojik gerçek olarak etiketlenmez. İşaret presinaptik nöronun NT kaydından gelir.

| Politika | Pozitif | Negatif | Dışlanan |
| --- | --- | --- | --- |
| conservative | Acetylcholine | GABA, histamine | Glutamate, dopamine, octopamine, serotonin, unclear, eksik |
| glutamate_inhibitory | Acetylcholine | GABA, histamine, glutamate | Dopamine, octopamine, serotonin, unclear, eksik |
| unsigned_control | Bilinen bütün NT'ler | Yok | Unclear, eksik |

YAML dosyaları `configs/sign_policies/` altındadır. Glutamate otomatik olarak inhibitör kabul edilmez; seçilen pilot conservative kullanır.

## 4. Ağırlık kalibrasyonu

Eğitimsiz tarama: 3 graf × 3 politika × 3 dönüşüm × 6 ölçek = **162 kombinasyon**, düşük/orta/yüksek uyarımla **486 probe**. Dönüşümler linear/sqrt/log1p; ölçekler 0,1 / 0,3 / 1 / 3 / 10 / 30. Girdi akımı 40/80/200; her probe 120 ms uyarım ve 60 ms uyarımsız izlem.

[Protokol](calibration_protocol.json) eşikleri taramadan önce kaydedildi: sonlu durum; voltaj [-200, 0]; doygun nöron oranı <%5; ateşleyen oran <%80; son 30 ms uyarımsız spike ortalaması ≤ uyarımlı ortalamanın yarısı + 1 spike/tick. Orta uyarımda doğrudan girdi dışındaki nöronların en az %1'i ve en az dört çıktı popülasyonu aktif olmalı. Bunlar mühendislik eşikleridir.

Altı kombinasyon kısa taramayı geçti: A ve B için conservative/glutamate_inhibitory + log1p ×10; C için aynı iki politika + log1p ×30. Sıralanan adaylar ayrıca sürekli pencerelerle sınandı. B ve A'nın dört kombinasyonu farklı izole girdilere farklı çıktı üretme sınamasını geçemedi (yanıt farkı L2=0). Beşinci doğrulanan aday **C + conservative + log1p ×30** geçti ve pilot için seçildi. C'nin ikinci politikası bundan sonra ek uzun doğrulamaya alınmadı; küresel optimum iddiası yoktur.

Seçilen kombinasyonun 120 ms uyarım sonuçları:

| Akım | Ateşleyen nöron | Ortalama Hz | Medyan Hz | Sessiz | Doygun | Aktif çıktı popülasyonu |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | %0,74 | 0,3242 | 0 | %99,26 | %0 | 0 / 8 |
| 80 | %3,17 | 2,1117 | 0 | %96,83 | %0,03 | 4 / 8 |
| 200 | %3,81 | 3,2658 | 0 | %96,19 | %0,10 | 6 / 8 |

Orta akımda doğrudan girdi dışındaki nöronların %2,50'si ateşler. Uyarımlı ortalama 21,1167 spike/tick iken son 30 ms uyarımsız ortalama 3,8'dir. Düşük girdinin çıktıyı uyaramaması ve çoğu nöronun sessiz kalması açık sınırlamalardır. Zaman serileri ve bütün başarısız kombinasyonlar dahil ölçümler [weight_calibration.json](weight_calibration.json), özet [Markdown raporu](weight_calibration.md) içindedir.

## 5. Önerilen efektif ağırlık modeli

Bu pilot için `w_eff = sign(pre) * 30 * log1p(raw_synapse_count)`. Dışlanan NT kaynaklı kenarlar simülasyona girmez. Ham sinaps sayıları değiştirilmez. Yeni simülasyon yolunda eski motorun 5 ağırlık tavanı uygulanmaz.

LIF: dt=1 ms, tau=20 ms, dinlenim=-70, eşik=-50, reset=-65, refractory=2 tick, sinaptik gecikme=1 tick; karar penceresi=12 ms, dış girdi akımı=80. Bunlar kullanılan model parametreleridir, ölçülmüş MaleCNS biyofiziği değildir. Yapısal veri tek başına tam biyolojik dinamikleri belirlemez.

Çalıştırılmış konfigürasyon [configs/real_connectome_pilot.yaml](../../configs/real_connectome_pilot.yaml) ve pilot klasöründeki config kopyasıdır. `engine: population` ayrı adaptörü seçer; eski sentetik motor yeni config'i sessizce devralamaz.

## 6. Girdi popülasyonları

29 özellik: bias, dört task/stage kanalı, altı örnek girdi/hedef değeri, sekiz program pozisyonu, sekiz önceki token kanalı, önceki tamamlanmış programın geçerlilik durumu ve ödülü. Son iki kanal gelecek sonucu sızdırmaz; yalnızca sonraki bölüm başladığında önceki tamamlanmış değerlendirmeyi taşır. Gizli test sonuçları gözleme verilmez.

Pozitif/negatif kodlama ile 58 kanal × 8 nöron = **464 girdi nöronu**. Popülasyon boyutu yapılandırılabilir. Annotation önceliği ve çıkış/giriş bağlantı oranları kullanılır; eşitlikler seed ile deterministik çözülür ve sıralı adaylar popülasyonlara dengeli dağıtılır. Üç adayda da girdi seçimi için genel havuza fallback gerekmedi. Nöron ID'leri ve kanal eşlemeleri her adayın `populations.json` dosyasındadır.

## 7. Çıktı popülasyonları

INPUT, CONST_0, CONST_1, ADD, SUB, MUL, OUTPUT, STOP için **8 × 16 = 128 nöron**. Çıktı adaylarında annotation ve giriş/çıkış bağlantı oranı kullanılır. Girdi ve çıktı ID'leri ayrıdır; üç adayda da fallback gerekmedi.

Readout yalnızca bu sekiz popülasyonun normalize ateşleme oranını görür. Gözlem vektörüne, doğrudan uyarılan girdi nöronlarına veya bütün nöronların aktivitesine erişmez. Bununla birlikte öğrenilebilir bias vardır; aşağıdaki müdahale testi bu bias'ın pilotta baskın kaldığını gösterir. Popülasyonların eşit büyüklükte olması işlevsel yanıtlarının eşit olduğu anlamına gelmez.

## 8. Nöral kararlılık ve tekrar üretilebilirlik

Seçilen model 120 ardışık 12 ms pencerede, aynı seed ile iki kopyada sınandı. NaN/inf yok; her tick izlenen voltaj aralığı yaklaşık [-136,0093, -50,00015]; en yüksek doygun nöron oranı %0,16. Aynı seed aynı sonucu verdi. İki farklı izole girdi popülasyonunun çıktı hız vektörleri arasındaki L2 farkı **5,89256**; ağ yalnızca girdi nöronlarının spike üretmesinden ibaret değil.

Uyarımlı pencerelerde ortalama 191,825, uyarımsız pencerelerde 127,4 spike var. Uyarım kalkınca aktivite azalır; 12 ms içinde tamamen sıfırlanması iddia edilmiyor. Uzun uyarımsız kuyruğun ölçümleri kalibrasyon dosyasındadır.

Pilot öncesinde üç seed × üç koşul için ayrıca 100'er sürekli pencere çalıştırıldı. Hepsi sayısal güvenliği geçti. Original ve frozen farklı girdilere duyarlılık sınamasını da geçti; shuffled geçmedi (L2=0). Negatif kontrolün çıktı duyarlılığını kaybetmesi kontrol sonucu olarak tutuldu; güvenlik koşulu gevşetilmedi. Sonuçlar [preflight.json](../runs/real-connectome-pilot/preflight.json) içindedir.

## 9. Stage 0–2 pilotu

Tek graf/politika/ölçek, seed 7/11/23, original/shuffled/frozen, her aşamada 100 eğitim bölümü. Stage 0→1→2 arasında öğrenilmiş ağırlıklar taşındı. Her koşul/aşama için önce ve sonra 100'er bölüm ayrı değerlendirme yapıldı; değerlendirme eğitim ağırlıklarını güncellemedi. Toplam **27 koşu, 2.700 eğitim bölümü, 5.400 değerlendirme bölümü**. Stage 3 çalıştırılmadı.

Aşağıdaki değerler eğitim sonrası politikanın değerlendirme başarı oranlarının üç seed ortalamasıdır; keşfedilen en iyi programın başarısı değildir.

| Görev | Original | Shuffled | Frozen readout |
| --- | ---: | ---: | ---: |
| Stage 0: geçerli program | %90,00 | %89,67 | %79,67 |
| Stage 1: sabit 1 | %13,67 | %13,67 | %5,00 |
| Stage 2: identity | %12,67 | %13,00 | %8,00 |

Original seed sonuçları sırasıyla Stage 0: %87/%90/%93; Stage 1: %16/%15/%10; Stage 2: %12/%18/%8. Stage 0 geçerliliği aritmetik başarısı anlamına gelmez. Küçük pilotta Stage 1–2'nin güvenilir öğrenildiği söylenemez.

[Pilot raporu](../runs/real-connectome-pilot/report.json), her koşunun metrics/summary/endpoint dosyaları ve [doğrulama kaydı](../runs/real-connectome-pilot/verification.json) `data/runs/real-connectome-pilot/` altındadır. Son durum NPZ'leri yüklenebilir ve sonludur; **legacy V3 sistemindeki gibi kaldığı yerden eğitime devam ettiren checkpoint değildir**.

## 10. Kontroller ve readout katkısı

Original ve shuffled'da readout eğitilir; iç bağlantılar sabittir. Shuffled hedef uçlarını ayrı graph RNG ile permüte eder; giriş/çıkış kenar uç sayılarını ve kenar ağırlığı kümesini korur, paralel kenarlar sparse matriste birleşebilir. Frozen aynı gerçek grafı kullanır, readout güncellenmez. Original/shuffled farkında ikna edici bir yarar gözlenmedi; üç seed ile istatistiksel anlamlılık testi yapılmadı.

Gerçek graf + eğitilebilir readout, shuffled + eğitilebilir readout, sabit/rastgele aktivite + eğitilebilir readout, gerçek graf + donmuş readout ve gerçek graf + iç plastisite + readout koşulları uygulanmış ve smoke testlerle ayrıştırılmıştır. Sabit/rastgele aktivite yalnızca readout özelliklerini değiştirir; hız dağılımı eşlenmiş kontroller değildir. İç plastisite ve sabit/rastgele aktivite koşullarında uzun görev eğitimi yapılmadı; pilot tabloda sadece istenen üç koşul vardır.

Ek eğitimsiz tanı: 27 pilot son durumunun her birinde 20 değerlendirme bölümü. Ziyaret edilen aynı durumda, aynı syntax maskesi ve bias korunarak nöral özellikler sıfırlandı. Original için gerçek ve sıfırlanmış özellikli eylem dağılımları arasındaki ortalama total variation:

| Aşama | Ortalama TV | En olası eylemin değiştiği karar oranı |
| --- | ---: | ---: |
| Stage 0 | 0,0000781 | %0 |
| Stage 1 | 0,0001798 | %0 |
| Stage 2 | 0,0003970 | %0 |

Stage 2 tanı pencerelerinin tamamında en az bir nöral özellik aktifti; readout özellik ağırlıkları da sıfır değildir. Buna rağmen karar üzerindeki etki küçüktür. Bu, pilotta öğrenilmiş bias'ın baskın olduğuna işaret eder. Ölçüm aynı durumdaki koşullu politika duyarlılığıdır; tüm bölümü yeniden oynatan karşıolgusal başarı testi değildir. Kaynak: [readout_diagnostics.json](readout_diagnostics.json), üretici `experiments/diagnose_readout.py`.

## 11. Bulunan ve düzeltilen sorunlar

- İşlenmiş annotation şeması seçim için gerekli zengin alanları taşımıyordu. Ham kayıtlar ID ile birleştirilerek analiz eklendi; mevcut arşiv değiştirilmedi.
- Büyük arşivin kaynak nöronları sıralı değildi. CSR kurucusu sıralı girdi varsaymak yerine sınırlı bellekle parçalı işlem yapar.
- Eski motorun ağırlık tavanı ve bütün nöronlardan özellik okuma yaklaşımı bu deney için uygun değildi. Ayrı sparse population adaptörü kalibre edilmiş ağırlıkları ve yalnızca çıktı popülasyonlarını kullanır.
- Yeni config'in eski motor tarafından sentetik varsayılanlarla çalıştırılma riski engine doğrulamasıyla kapatıldı.
- Shuffle işleminin politika RNG'sini tüketmesi kontrol karşılaştırmasını etkileyebilirdi. Graf RNG'si ayrıldı.
- İlk kalibrasyon akışı yalnızca ilk adayın ek doğrulamasına dayanıyordu. Tarama eşiklerini geçen sıradaki adayları doğrulayacak şekilde düzeltildi; başarısız denemeler saklandı.
- Yalnızca pencere sonu voltajını kontrol etmek ara taşmaları kaçırabilirdi. Son doğrulama ve pilot öncesi sınamalar her tick'in uç değerlerini izler.
- İlk pilot ön kontrolü shuffled için de işlevsel yanıt şart koşuyordu. Sayısal güvenlik ve işlevsel duyarlılık ayrıldı; negatif kontrolün duyarsızlığı raporlandı. Eğitim başlamamış ilk deneme `data/runs/real-connectome-preflight-initial/` altında korunur.

Çözülmemiş temel modelleme sorunu readout kararının nöral aktiviteye zayıf bağımlılığıdır. Orta girdide yalnızca dört çıktı popülasyonunun aktif olması ve C'nin A/B'den çok daha seyrek olması da yorumu sınırlar. Mevcut bulgularla bütün 25 milyon bağlantının öğrenmeye katkıda bulunduğu söylenemez.

## 12. Testler

Önceki 180 teste **27 yeni test** eklendi. Son tam komut `.venv/Scripts/python.exe -m pytest -q`: **207 passed in 16.40s**.

Yeni testler scalar/vector LIF eşdeğerliğini, bağlantılar kesildiğinde girdi→çıktı bypass olmamasını, işaret politikalarını ve ham ağırlık değişmezliğini, bağlı alt ağ seçimini, sırasız kenar deposunu, büyük nöron ID'lerini, popülasyon ayrıklığını, seed tekrarını, eğitim/donmuş kontrol ayrımını, nedensel önceki ödül geri bildirimini, kalibrasyon/pilot kapılarını ve readout müdahalesini kapsar. Eski pipeline testleri geçmeye devam ediyor.

Buna ek olarak 27 koşunun her birinde tam 100 eğitim kaydı, doğru bölüm sıraları, ayrı değerlendirme bütçeleri, sonlu model dizileri, donmuş readout'un değişmemesi ve aday/son durum SHA-256 değerleri doğrulandı. Dokümantasyon güncellemeleri yeni simülasyon veya ek eğitim başlatmadı.

## 13. Increment kararı ve sonraki adım

**Şu anda increment'e geçmeyi önermiyorum.** Model sayısal olarak çalışıyor ve gerçek nöral yayılım ölçülüyor; fakat sabit çıktı ve identity başarısı düşük, shuffled'a üstünlük gözlenmiyor ve özellikleri sıfırlamak karar dağılımını çok az değiştiriyor.

Sonraki deney, aynı Stage 0–2 bütçelerinde nöral özelliklerin karar üzerindeki etkisini artırıp ölçmelidir: çıktı popülasyonlarının uyarılabilirliğini dengelemek, özellik ölçeklemesi/zamansal okuma ve bias etkisini ayrı kontrollerle sınamak; ardından özellik sıfırlama ve shuffled karşılaştırmasını yinelemek. Değerlendirme hedefi yalnızca başarı oranı artışı değil, gerçek ağ aktivitesinin kaldırılması veya karıştırılmasıyla başarının tutarlı biçimde düşmesidir. Bu kanıt oluşmadan daha uzun eğitim ya da Stage 3, temel sorunun çözülüp çözülmediğini belirsiz bırakır.
