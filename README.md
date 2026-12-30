# QFly / FlyCode

![Python 3.13+](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-327%20passed-2ea44f)
![Connectome](https://img.shields.io/badge/MaleCNS%20v1.0-10%2C000%20neurons%20%7C%2095%2C982%20edges-8957e5)
![Status](https://img.shields.io/badge/Research-Active%20Prototype-blue)

> **Gerçek *Drosophila* (MaleCNS v1.0) connectome tabanlı 10.000 nöronlu LIF sinir ağıyla canlı 3D Python kodu üreten ve girdi/çıktı örneklerinden öğrenen deneysel beyin laboratuvarı.**

<p align="center">
  <img src="docs/assets/desktop.png" alt="QFly / FlyCode Canlı Laboratuvar" width="95%"/>
</p>

<p align="center">
  <img src="docs/assets/brain-live.png" alt="Canlı 3D Beyin (8.806 koordinatlı MaleCNS nöronu)" width="47%"/>
  <img src="docs/assets/fly-3d.png" alt="Canlı 3D Sinek ve Python Kodu" width="47%"/>
</p>

### Son Araştırma Dönüm Noktası (Aralık 2026 — Z-Skor 128 Çıktı Voltajı Readout)

10.000 nöronluk MaleCNS alt ağında görev sinyalinin eşik altı membran voltajında yaşadığı keşfedildi (`output_128_voltage` **%74–83**, iç ara nöronlar **%85–95** heldout ayrımı). Aktif 98 çıktı nöronunun voltajı eğitim ayrımında etiketsiz z-skor standartlaştırılıp sabit başlangıç bias + görev başına 8 izlik kendi-keşif halka tamponuyla eğitildiğinde (**384 bölüm/seed, 3 seed, 0 timeout**), her 3 seed dört görevi (`x`, `x+1`, `x-1`, `2*x`) birden deterministik (greedy) politikayla çözdü (**4 görev toplamı %47,9**, yeni görevler **%40,3**; yanlış örneklerde **%10,4**'e — **4,6× düşüş** — ve sıfır nöral sinyalde yeni görevler **%0,0**'a düştü):

<p align="center">
  <img src="docs/assets/zvoltage_breakthrough.svg" alt="MaleCNS Sinyal Taraması ve Z-Voltaj Readout Sonuçları" width="95%"/>
</p>

**Canlı 3D Python sineği ve nöral aktivite paneli hazır.** Proje klasöründe çalıştırın:

```powershell
.\.venv\Scripts\python.exe -m experiments.live_fly
```

**http://127.0.0.1:8765** adresinde Başlat'a basın. 3D sinek, gerçek nöral
motorun seçtiği sınırlı Python komutlarını canlı üretir; ayrı Python süreci
kodu test eder, ödül/ceza readout öğrenmesine döner. 10.000 nöron, 95.982
ölçülmüş bağlantı; araştırma modelinin dosyaları korunur. Genel Python
programlama ve biyolojik beden/uçuş emülasyonu henüz yoktur.

**Canlı Beyin** panelinde gerçek koordinatlı 8.806 hücreyi döndürüp inceleyin;
ateşleme/voltaj görünümünü seçin, nörona tıklayın veya kimliğiyle arayın.
Konumu eksik 1.194 nöron da simülasyondadır ve aramayla incelenebilir.
Görünüm son 12 ms karar penceresinin gerçek LIF ölçümlerini gösterir;
sinir liflerinin dallanmış morfolojisi henüz yoktur. Karma görev modu da mevcut.

Program uzunluğu **8 / 16 / 32 komut** seçilebilir. **Yeni tur** öğrenmeyi korur;
uygulama yeniden açıldığında son tam kayıt otomatik yüklenir. Yarım program,
ağırlıklar ve öğrenme sayaçları saklanır. Yalnızca **Başlangıç modelinden başla**
veya `--fresh` araştırma modelinden yeni bir eğitim dalı açar.

**Aritmetik eğitimi** ile `x`, `x+1`, `x-1` ve `2*x` görevlerini dengeli sırayla
çalıştırabilirsiniz. Yeni görevler de eski modelin öğrenmesini korur; her
görevin başarı sayacı ayrıdır. [Ölçüm raporu](data/analysis/arithmetic_python_report.md).

**Komut Seçimi** paneli her komutun gerçek seçim olasılığını ve son 40 programın
tekrar/boş çıktı/başarı sayısını gösterir. **Geniş keşif** programlar arasında
açılabilir: farklı komutları deneme eğilimini artırır ve çıktı üretmeden bitirmeyi
engeller. Öğrenilmiş ağırlıkları silmez. Bu sözdizimi yardımı, öğrenilmiş beceri
anlamına gelmez. [Tekrarı azaltma deneyinin sonuçları](data/analysis/repetition_report.md).

[Kullanım ve model sınırları](docs/live-python-lab.md) ·
[Ekran görüntüsü](data/analysis/live-ui-exploration-verified/desktop.png) ·
[Değişiklik kaydı](PROJE_DURUMU.md). Son tam test: **327 passed**.

3 Ekim araştırmasında göreli örnek kodlaması ve nöral çıkış dönüşümü tanısal
görev ayrımını iyileştirdi; güvenilir aritmetik öğrenimi henüz gösterilemedi.
Deneysel paket ana oturuma aktarılmadı.
[Örnek ayrımı ve öğrenme sonuçları](data/analysis/task_learning_report.md).

Sonraki deneyde ajan yalnızca kendi başarılı programlarından yeniden öğrendi.
İfade müfredatına göre artırma başarısı 1/36’dan 6/36’ya, iki kat 3/36’dan
12/36’ya çıktı. Azaltma 0/36; önceki beceriyi koruma ve yanlış örnek kontrolleri
geçmedi. Bu aday canlı modele aktarılmadı; mevcut 200 güncelleme korundu.
[Program keşfi ve pekiştirme raporu](data/analysis/discovery_report.md).

Çıkış sinyalinin sonraki ölçümünde daha fazla nöron özelliği tek başına belirgin
yarar sağlamadı. Karar penceresini 12’den 36 ms’ye uzatmak ilk kararda tanısal
görev ayrımını %46,2’den %53,8’e çıkardı. Bu kod üretim başarısı değildir;
ödülle eğitim ve önceki becerinin korunması ayrıca sınanmalıdır. Canlı modelin
karar süresi değiştirilmedi. [Çıkış sinyali raporu](data/analysis/output_signal_report.md).

36 ms pencere ödülle eğitimde de sınandı: girdiyi geri verme 11/36’dan 17/36’ya
çıktı, yeni işlemlerde toplam başarı iki koşulda da 6/108 kaldı. Yanlış örnek
kontrolü geçmedi; uzun pencere canlı modele aktarılmadı. Kullanıcının 200
öğrenme güncellemesi korundu. [Ödülle eğitim raporu](data/analysis/window_learning_report.md).

Kısa nöral geçmiş araştırma adaptörü de sınandı: önceki ve ilk kararın beyin
sinyalini saklamak tanısal ayrımı iyileştirdi. Ödüllü eğitimde yeni görev
başarısı 3/72’den 4/72’ye çıktı; girdiyi geri verme 13/24’ten 7/24’e düştü ve
yanlış örnek kontrolü geçmedi. Aday canlı modele aktarılmadı. Kesintide eksik
kalan son değerlendirme kayıtlı adaydan tamamlandı, eğitim baştan alınmadı.
[Nöral geçmiş raporu](data/analysis/history_learning_report.md).

Nöral sinyal çarpımlarıyla bağlamı değerlendiren 88 özellikli readout da sınandı.
Eş boyutlu kontrolle yeni görev başarısı aynı kaldı: 4/72; yanlış örnek kontrolü
geçmedi. Yöntem araştırma katmanında tutuldu; canlı model ve 200 öğrenme
güncellemesi korundu. [Nöral etkileşim raporu](data/analysis/interaction_learning_report.md).

Ödül tanısında eski 2304 güncelleme yeniden hesaplandı; son ağırlıklar tam
eşleşti. Başarılı programların kendi izleri güçlendi, fakat diğer görevlerin
sabit doğru izleri 442/741 karşılaştırmada zayıfladı. Negatif puanın pozitif
göreli advantage ile pekişmesi 23/1975 başarısız programda görüldü; tek başına
hata veya bütün düşük başarının açıklaması değildir. Yeni eğitim ve ana model
değişimi yok. [Ödül etkisi raporu](data/analysis/reward_credit_report.md).

Görev bazında ayrı ödül referansı da üç seed ile karşılaştırıldı: yeni görev
başarısı ortak referansta 3/72, ayrı referansta 2/72 oldu; yanlış örnek ve eski
beceriyi koruma ölçütleri geçmedi. Canlı modelin 200 güncellemesi korundu.
[Görev bazında ödül referansı raporu](data/analysis/task_critic_report.md).

Karar başına ödül tanısında başarılı programların 1159 serbest seçiminin
155'inin olasılığı toplam güncellemede azaldı. Ortak readout kararları birbirini
etkileyebiliyor; program başarısı her seçimin güçlenmesini gerektirmiyor.
Yerel operand/işleç alternatifleri yalnız dış analizde değerlendirildi, eğitime
verilmedi. [Karar katkısı raporu](data/analysis/decision_credit_report.md).

İlk/sonraki kararlar için ayrı readout ağırlıkları da karşılaştırıldı: girdiyi
geri verme 6/24'ten 12/24'e çıktı; yeni görevler iki yöntemde de 3/72 kaldı.
Kontrollerin tamamı geçmedi, yöntem canlı modele aktarılmadı.
[Karar konumuna göre öğrenme raporu](data/analysis/role_learning_report.md).

Çıktı hatasına göre sınırlı ödül bonusu da sınandı: yeni görev başarısı 3/72'den
1/72'ye düştü, gizli çıktı hatası arttı. Aday canlı modele aktarılmadı; mevcut
200 güncelleme korundu. [Uzaklık ödülü raporu](data/analysis/distance_reward_report.md).

Kayıtlı modeller daha kararlı seçimle de değerlendirildi: girdiyi geri verme
24/24 oldu, yeni görevler 0/72 kaldı. Yanlış örneklerde de aynı identity programı
üretildi; sorun yalnız keşif gürültüsü değil, göreve göre çözümü değiştirmek.
Yeni eğitim/ayar aktarımı yapılmadı. [Seçim karşılaştırması](data/analysis/selection_evaluation_report.md).

Aynı başlangıç politikasında bias öğrenmesi sabitlenip yalnız nöral readout
ağırlıkları eğitildi: nöral aktivite sıfırlandığında greedy identity 22/24'ten
0/24'e düştü (bias yerine nöral bağımlılık kuruldu), ancak yeni görevler explore'da
1/72, greedy'de 0/72 kaldı ve yanlış örneklerde de 64/72 identity üretildi. Aday
canlı modele aktarılmadı; mevcut 200 güncelleme korundu.
[Sabit bias raporu](data/analysis/frozen_bias_report.md).

Sabit bias koşulunda nöral çıktı özellikleri eğitim-ayrımı ortalamasına göre
merkezlenerek örtük ortalama-bias yolu da kapatıldı: yeni görevde greedy
identity davranışı 59/72'den 43/72'ye düştü, ancak yeni görevler explore'da
1/72, greedy'de 0/72 kaldı (eğitim içi yeni görev keşfi yalnız 3/288). Aday
canlı modele aktarılmadı; mevcut 200 güncelleme korundu.
[Merkezlenmiş readout raporu](data/analysis/centered_readout_report.md).

Kendi-keşif öz-pekiştirme ile merkezlenmiş sabit bias birlikte sınandı: açık
biaslı replay global alışkanlığı `identity`'den `double`'a çevirdi (greedy
`double` live 24/24, zero 24/24, wrong 23/24); merkezlenmiş sabit biaslı
replay'de 492 ek adıma rağmen yeni görevler explore'da 1/72, greedy'de 0/72
kaldı. Bu sonuç darboğazın readout kuralından çok readout öncesi 8 kanallı
nöral temsilde olduğunu gösterdi. Aday canlı modele aktarılmadı; mevcut 200
güncelleme korundu. [Merkezlenmiş replay raporu](data/analysis/centered_replay_report.md).

10.000 nöronluk alt ağda yapılan salt-okunur tanısal taramada 128 çıktı
nöronundan yalnız 8–9'unun ateşlediği, buna karşılık 1.588+ iç ara nöronun
değişen eşik altı membran voltajı taşıdığı ve bu iç voltajda heldout görev
ayrımının %85–95'e ulaştığı (girdi üst sınırı %79–85, mevcut `smooth_8` %33–46)
görüldü. Görev sinyali connectome içinde oluşuyor fakat eşik altında sıkışıp
spike tabanlı 8 kanallı readout'a geçemiyor. Aktör eğitilmedi; mevcut 200
güncelleme korundu. [Connectome sinyal taraması](data/analysis/connectome_signal_probe_report.md).

Ardından yapılan çıktı voltajı ve kazanç kalibrasyon taramasında mevcut kararlı
`1x` (`scale=30.0`) rejiminde 128 çıktı nöronunun 71'inin değişen eşik altı
voltaj taşıdığı ve hiçbir yeni nöron veya etiketli seçim olmadan
`output_128_voltage` heldout görev ayrımının **%74,2 / %83,3 / %77,1**'e ulaştığı
görüldü (`output_8_voltage` %58,3 / %60,0 / %52,9). Kazancı `2x/4x/8x` artırmak
ağı kararsızlaştırdı ve çıktı sinyalini bozdu. Aktör eğitilmedi; mevcut 200
güncelleme korundu. [Kazanç ve voltaj kalibrasyonu](data/analysis/gain_voltage_probe_report.md).

128 çıktı nöronunun normalize eşik altı voltajı merkezlenmiş sabit biaslı
öz-pekiştirmede sınandı (`voltage_centered_replay` vs `spike_centered_replay`,
1152 eğitim + 1344 değerlendirme): explore yeni görevleri 1/72'den 4/72'ye
çıktı, ancak `zero` ve `wrong` kontrolleri de 4/72 verdi ve greedy üç
kontrolde de 24/24 identity kaldı. Nedeni `sigmoid((v+70)/20)` standart
sapmasının çok küçük (ortanca 0,0147) kalıp sabit bias'ı aşamamasıydı; bir
sonraki adım nöron başına z-skor standartlaştırma. Aday canlı modele aktarılmadı.
[Voltaj replay raporu](data/analysis/voltage_replay_report.md).

128 çıktı nöronu voltajı eğitim ayrımında etiketsiz ölçülen `(mean_v, std_v)`
ile nöron başına z-skor standartlaştırıldığında (`z_voltage_replay`, 1152 eğitim
+ 1344 değerlendirme), **proje tarihinde ilk kez hem explore hem greedy seçimde
canlı sinyal hem sıfır hem yanlış-örnek kontrollerini geçti**: greedy `live`
`identity 21/24`, yeni görevler **13/72 (%18,1; artırma 8/24, azaltma 3/24,
iki kat 2/24)** üretirken `zero` **0/72**, `wrong` **4/72**'ye (`identity`
12/24'e) düştü. Tam %25/görev geçiş eşiği henüz geçmediği için canlı modele
aktarılmadı. [Z-voltaj replay raporu](data/analysis/zvoltage_replay_report.md).

Aynı z-voltaj readout 384 bölüm/seed ve görev başına 8 izlik halka tamponla
(0 timeout, 1152 eğitim + 1776 replay + 1248 değerlendirme) sınandığında her 3
seed dört görevi birden çözdü: greedy `live` `identity 17/24 (%70,8)`,
`artırma 13/24 (%54,2)`, `azaltma 13/24 (%54,2)`, `iki kat 3/24 (%12,5)` →
yeni görevler **%40,3** (4 görev toplamı **%47,9**); yanlış örneklerde toplam
başarı **%10,4**'e, `zero`'da yeni görevler **%0,0**'a düştü, yeni görevde
identity kestirmesi **72/72'den 2/72'ye** indi. `iki kat` (%12,5) ve greedy
`identity` (%70,8) eşiği kıl payı geçmediği için canlı modele aktarılmadı.
[384 bölümlük z-voltaj raporu](data/analysis/zvoltage_budget_report.md).

QFly / FlyCode, Drosophila connectome tabanlı nöral simülasyon ve öğrenme mimarisine dayanan bir deneysel araştırma/prototip proje setidir.

**Durum (26 Eylül 2026):** MaleCNS v1.0 ham tabloları `flybrain/malecns-v1.0/`
altında, CRC32C/SHA-256 ile doğrulanmış durumda. İşlenmiş arşiv 165.122 Traced
nöron, 25.563.197 kenar ve 124.025.046 sinaps içeriyor.

Üç bağlı alt ağ ve ağırlık kalibrasyonu tamamlandı. Seçilen 10.000 nöronluk
gerçek alt ağda 95.982 efektif bağlantıyla Stage 0–2 pilotu çalıştırıldı.
İlk pilotta identity başarısı %12,67 idi. Çıktı aktivitelerinin eğitim öncesi
örneklerden ölçeklenmesiyle yeni pilotta **%52,00** oldu; shuffled **%11,33**.
Ayrı müdahale değerlendirmesinde canlı aktiviteyle %51,67 olan başarı,
aktivite sıfırlanınca %13,00'a, sabit ortalamayla değiştirilince %31,00'a düştü.
Bu, değişen nöral sinyalin karara katkısını destekler; biyolojik anatominin
genel üstünlüğünü kanıtlamaz. Bu pilotta Stage 1–2 güvenilir çözülmediğinden
increment değerlendirilmedi. 28 Eylül aritmetik deneyi yukarıdaki ayrı rapordadır;
yeni görevlerin eklenmesi, bu görevlerin güvenilir öğrenildiği anlamına gelmez.

[Yeni ölçekleme ve bias kontrolü raporu](data/analysis/readout_dependence_report.md),
[çalıştırılmış yeni config](data/runs/readout-dependence/scaled_bias.yaml)
ve [güncel test/çalışma kaydı](PROJE_DURUMU.md).

[13 maddelik gerçek-connectome raporu](data/analysis/real_connectome_report.md)
ve [pilot konfigürasyonu](configs/real_connectome_pilot.yaml).
Bu pilot `engine: population` adaptörünü kullanır. Önceki increment deneyleri
62 nöron / 432 bağlantılı sentetik ağa aittir; `configs/default.yaml` içindeki
MaleCNS adı bu varsayılanı gerçek connectome'a dönüştürmez.

[Veri durumu ve testlerin neyi ölçtüğü](docs/data-and-testing.md).

[Son deney: doğru programın keşfi ve 16 programlık güncellemeler](docs/discovery-and-batch-experiment.md).

Amaç:
- connectome verisini işlenebilir veri yapısına dönüştürmek,
- nöral ağ simülasyonu kurmak,
- basit görevleri çözebilen bir ajan üretmek,
- bunun için küçük bir öğretilebilir programlama dili ve güvenli çalışma ortamı tasarlamak.

## Proje felsefesi

- FlyCore, world-agnostic temel sinir sistemi olmalıdır.
- Her yeni deney ortamı bir `World Adapter` ile eklenmelidir.
- Eğitim ve değerlendirme, gerçek biyolojik iddia yerine deneysel sinirsel öğrenme yaklaşımı üzerinden yürütülür.
- Kod tabanında ilk öncelik, doğrulanabilir, küçük ve açıklanabilir prototiplerdir.

## İlk hedef

`x -> x + 1` gibi küçük program sentezi görevlerini öğrenebilen, ödül-temelli plastisite kullanan bir sistem kurmak.

## Dosya yapısı

- `flycore/`: sinir ağı, connectome, plastisite ve eğitim mantığı
- `worlds/`: görev ortamı ve dünya adaptörleri
- `configs/`: eğitim/uygulama konfigürasyonları
- `experiments/`: eğitim ve baseline karşılaştırma komutları
- `tests/`: birim ve entegrasyon testleri

## Geliştirme sırası

1. Veri ve preprocess pipeline hazırlığı
2. Minimal nöral simülasyon ve graph yapısı
3. Input/Output population ve action decoding
4. FlyLang prototipi
5. Reward-modulated learning
6. Baseline karşılaştırmaları
7. İlk gerçek görev eğitimi

## Başlangıç komutları

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

## FlyCore / World döngüsü

FlyCore artık `observation → signed input encoding → LIF simulation → token seçimi
→ World değerlendirmesi → reward → weight update` döngüsünü çalıştırır.
`flycore/training.py` ortak döngüyü, `worlds/code_world.py` program üretimini yönetir.
World her adımda bir FlyLang token'ı alır; `STOP`, geçersiz token veya token bütçesi
episode'u bitirir. Ödül episode sonunda uygulanır.

Desteklenen görevler:

| Stage | Görev | Başarılı program örneği |
| --- | --- | --- |
| 0 | Geçerli sonlanma | `STOP` |
| 1 | Sabit çıktı: 1 | `CONST_1 OUTPUT STOP` |
| 2 | Identity: x | `INPUT OUTPUT STOP` |
| 3 | Increment: x + 1 | `INPUT CONST_1 ADD OUTPUT STOP` |

Stage komutla seçilir; başarıya göre otomatik stage geçişi henüz yoktur.
`SUB` ve `MUL` VM'de bulunur; Stage 4–5 görevleri, koşullar ve bellek henüz eklenmedi.

## Eğitim ve karşılaştırma

Proje kökünden çalıştırın:

```powershell
.\.venv\Scripts\python.exe -m experiments.train_flylang --stage 2 --episodes 100 --seed 7
.\.venv\Scripts\python.exe -m experiments.train_flylang --stage 3 --episodes 100 --seed 7 --compare-baselines --output data/runs/comparison
```

CSV verilmezse küçük, sentetik bir duyusal–motor graph oluşturulur. Varsayılan
konfigürasyondaki dataset adı veri indirmez veya gerçek connectome yüklemez.
`--connectome path/to/edges.csv` bir graph yükler; CSV kolonları
`src,dst,weight,sign` olmalıdır. Simülasyonda ağırlık büyüklüğü `abs(weight)`,
bağlantının yönü ise `sign` (`-1` veya `1`) ile belirlenir. Öğrenilen ağırlıklar
`agent.weights` içinde tutulur; başlangıç graph'ı değiştirilmez.

Özel graph için `--input-neurons` ve `--action-neurons` virgülle ayrılmış neuron ID
listeleri kabul eder. Girdi eşlemesi, tüm pozitif kanallar ve ardından tüm negatif
kanallar şeklindedir; toplam `2 * world.observation_size` ID gerekir. Çıktı sırası
`INPUT, CONST_0, CONST_1, ADD, SUB, MUL, OUTPUT, STOP` şeklindedir. Eşlemeler
verilmezse sıralı ID'lerin ilk duyusal kanal sayısı kadar elemanı girdi, son sekizi
çıktı seçilir. Girdi ve çıktı nöronları ayrık olmalıdır.

`--compare-baselines`, aynı seed, görevler ve bütçeyle dört koşul çalıştırır:

- `original`: verilen graph üzerinde öğrenme.
- `shuffled`: hedef uçları karıştırılmış graph; nöron/kenar sayıları ve giriş/çıkış dereceleri korunur.
- `random`: her iki ucu rastgele seçilmiş graph; nöron/kenar sayıları korunur.
- `frozen`: original graph üzerinde ağırlık güncellemesi kapalı kontrol.

Graph kontrolleri ağırlık/işaret çoklu kümesini korur; öz bağlantılara ve paralel
kenarlara izin verir. Sentetik graph sonuçları biyolojik connectome üstünlüğünü
ölçmez. Anlamlı öğrenme karşılaştırmaları birden fazla seed ve yeterli episode gerektirir.

## Ödül, sınırlar ve tekrarlanabilirlik

Gözlem; görev türü, üç girdi/hedef örneği, token pozisyonu ve önceki token'ı içerir.
Negatif ve pozitif değerler ayrı nöron kanallarına kodlanır. Beş eğitim testinin
başarı oranı ödüle girer; ayrıca beş gizli test yalnızca raporlama için kullanılır.
Gizli testler observation'a veya ağırlık güncellemesine girmez.

Stage 1–3 varsayılan ödülü: temiz sonlanma için `0.05`, bütün testlerde çıktı
üretebilme için `0.10`, geçen test oranı için `0.85 * pass_fraction`.
Stage 0'da temiz sonlanma `0.10` getirir. Süre/token bütçesi aşımı `-0.05`,
diğer geçersiz programların cezası varsayılan olarak `0.0`'dır; bunlar
`configs/default.yaml` üzerinden ayarlanır. Geçerli sonlanma görev başarısı anlamına
gelmez: örneğin Stage 2'de yalnızca `STOP`, geçerli ancak çıktısız ve başarısızdır.
VM'nin `valid` alanı çıktı gerektirir; evaluator'ın `valid` alanı temiz sonlanmayı ölçer.

VM; bilinmeyen komutları, stack taşmasını/eksilmesini, program/adım sınırlarını ve
tamsayı bit sınırını denetler. Üretilen token'lar Python kodu olarak çalıştırılmaz.
Nöral bağlantılar bir simülasyon adımı gecikmeyle iletilir. Eligibility izleri
episode boyunca tutulur; ödül güncellemeleri sınırlandırılır ve öğrenme maskesi
desteklenir. `reset()` ağırlıkları ve RNG ilerlemesini korur.

Her koşulun çıktı klasöründe `metrics.jsonl`, `summary.json`, `config.yaml` ve
`last.npz` bulunur. Telemetri; ödül, geçerlilik, test başarısı, token sayısı,
VM/simülasyon adımları ve spike sayısını içerir. Hebbian modda ayrı bir
optimizasyon loss'u tanımlanmamıştır; policy modunda episode bazlı `policy_loss`,
`advantage`, `policy_entropy` ve `gradient_norm` da kaydedilir. Özet, o çalıştırmada en yüksek eğitim ödüllü
programın gizli test başarısını raporlar; checkpoint ise son ağ durumudur.

```powershell
.\.venv\Scripts\python.exe -m experiments.train_flylang --stage 3 --episodes 100 --seed 7 --resume data/runs/comparison/original/last.npz --output data/runs/resumed
```

Checkpoint; ağırlıklar, nöron durumu, eligibility, öğrenme maskesi, RNG ve episode
sayısını taşır. Policy modunda çıktı ağırlıkları, eylem kredi izleri ve hareketli
ödül ortalaması da saklanır. V3 biçimi kullanılır; önceki V1 spike ve V2 sınırsız
readout checkpoint'leri okunabilir. Politika değişim sınırı etkinse episode'un
nöral durumları, eski olasılıkları ve eylem maskeleri de saklanır. Aynı konfigürasyon ve topolojiyle yüklenir. CLI devamı episode
sınırındadır; yarım kalmış World programı saklanmaz. Aynı yazılım ortamında aynı
seed aynı sonuçları üretir. Mevcut bir kayıt klasörü, `--resume` olmadan tekrar kullanılmaz.

## Doğrulamanın kapsamı

Testler gerçek LIF simülasyonu üzerinden bilinen devrelerin constant/identity/increment
programları üretmesini, ödülle ağırlık değişimini, limitleri, seed tekrarlanabilirliğini
ve checkpoint sonrasında aynı eğitim akışının sürmesini doğrular. Bu devreler test
amacıyla elle bağlanır; başarılı programların kendiliğinden öğrenildiğini göstermez.
Yerel 20 episode/seed 7 Stage 2 smoke karşılaştırmasında dört koşulda da tam görev
başarısı `0` oldu. Bu ilk smoke denemesi yalnızca entegrasyonu doğrulamıştı.

## Ödülle öğrenen çıktı katmanı

`configs/readout.yaml`, nöronların simülasyon penceresindeki spike sayımlarından
token olasılıkları üreten bir softmax çıktı katmanını etkinleştirir. Katman bütün
nöronların normalize aktivitesini, duyusal nöronlar dahil, kullanır. Seçilen token'ın
log-olasılık gradyanı episode boyunca birikir; toplam ödül ile önceki ödüllerin
hareketli ortalaması arasındaki fark, bu izi bir kez günceller. Küçük bir entropy
bonusu keşfi destekler. Katman sıfır ağırlıklarla başlar; çözüm programı verilmez.

Bu konfigürasyonda connectome ağırlıklarının öğrenme hızı sıfırdır. Böylece ölçülen
değişim, geleneksel policy-gradient çıktı katmanının katkısıdır. Biyolojik STDP veya
connectome'a özgü öğrenme üstünlüğü sonucuna varılmaz. Eski `decoder.mode: spikes`
modu ve ödül modülasyonlu Hebbian güncelleme kullanılmaya devam edilebilir.

Üç decoder modu vardır: `spikes` (eski epsilon-greedy seçim), `policy` (softmax'tan
örnekleme) ve `uniform` (izin verilen token'lardan eşit olasılıklı seçim).
`decoder.epsilon` yalnızca spike modunda kullanılır; policy keşfi softmax sıcaklığı
ve entropy bonusuyla ayarlanır.

Readout deneyindeki `training.mask_actions: true`, stack için yetersiz operand
gerektiren ve stack sınırını aşan token'ları seçimden çıkarır. Maske görev hedefini
ve test sonuçlarını kullanmaz; `STOP` çıktısız da seçilebilir. Aynı maske bütün
kontrollere uygulanır. Bu bir sözdizimi yardımıdır; maskesiz öğrenmeyle aynı deney
değildir. Eski varsayılan konfigürasyonda maskeleme kapalıdır.

```powershell
.\.venv\Scripts\python.exe -m experiments.train_flylang --config configs/readout.yaml --stage 2 --episodes 1000 --eval-episodes 100 --seed 7
.\.venv\Scripts\python.exe -m experiments.benchmark_learning --episodes 1000 --eval-episodes 100 --seeds 7 11 23 --stages 1 2 3 --output data/runs/learning-comparison
```

Benchmark her stage ve seed için yeni bir ağ başlatır; görevler arasında aktarım
veya otomatik curriculum geçişi yapmaz. Varsayılan kontroller `original`, `frozen`
ve `uniform`'dur. `--conditions original frozen uniform shuffled random` ile graph
kontrolleri de eklenebilir. Benchmark şu anda sentetik graph kullanır; gerçek CSV
ile tek çalışma/graph karşılaştırması için `train_flylang --connectome` kullanılabilir.

Her koşulda eğitim öncesi ve sonrası politika ayrı kopyalarda, aynı değerlendirme
seed'iyle örneklenir. Değerlendirme, eğitim ağırlıklarını, RNG'yi ve episode sayacını
değiştirmez. `success_rate`, tekrar üretilen programların bütün eğitim testlerini
geçme oranıdır; `hidden_test_accuracy`, aynı programların yalnızca raporlamada
kullanılan gizli testlerdeki ortalama doğruluğudur. Greedy program ayrıca raporlanır.
Tek bir tesadüfi başarılı program, politikanın başarı oranı olarak sunulmaz.

Koşulların JSONL kayıtları, checkpoint'leri ve ayrı özetlerinin yanında `report.json`,
bütün seed sonuçlarını ve seed'ler arasındaki ortalama/standart sapmayı içerir.
`policy_loss`, negatif advantage çarpı episode log-olasılığıdır; test hatası veya
denetimli öğrenme loss'u değildir. Sonuçlar bu küçük görev/test kümesiyle sınırlıdır.

İlk tamamlanmış çoklu-seed deneyinde sabit çıktı başarısı ortalama `%97,7`, identity
başarısı `%99,7` oldu; frozen kontroller sırasıyla `%5` ve `%8`'de kaldı. Increment
üç seed'de de öğrenilemedi. Deney düzeni, bütün koşullar ve sınırlamalar
[deney raporunda](docs/readout-experiment.md) yer alır.

## Increment için ödül ve keşif deneyi

`configs/increment.yaml`, eski varsayılanları değiştirmeden iki seçenek ekler:

- `reward.output_proximity`: geçerli çıktıların hedefe yakınlığını
  `mean(1 / (1 + abs(output - target)))` ile ölçer. Çıktısız veya geçersiz testler
  bu ortalamaya sıfır katkı yapar. Bu değer tam görev başarısı değildir.
- `reward.full_success`: yalnızca bütün eğitim testlerini geçen programa verilen
  ek ödül. Stage 0 kendi `stage0_valid` ödülünü kullanmaya devam eder.

Increment konfigürasyonunda temiz sonlanma `0.05`, çalışabilir çıktı `0.10`,
yakınlık `0.15 * output_proximity`, tam başarı ise `0.70` getirir; tam çözümün
toplam ödülü `1.0`'dır. `per_test_fraction` bu deneyde sıfırdır. Mevcut increment
testlerinde sabit `1` çıktısı yaklaşık `0.2061`, identity programı `0.225` alır;
eski ödülde bu değerler sırasıyla `0.32` ve `0.15` idi. Varsayılan `readout.yaml` ve
`default.yaml` ödülleri korunmuştur; yeni iki katsayı varsayılan olarak sıfırdır.

Readout'ın `warmup_updates: 1000` ayarı ilk 1.000 öğrenme güncellemesinde
`warmup_entropy_bonus: 0.10`, sonrasında `entropy_bonus: 0.03` kullanır. Amaç ilk
keşif döneminde token çeşitliliğinin çok erken daralmasını azaltmaktır. Geçiş,
checkpoint'te zaten saklanan güncelleme sayısından türetilir; yeniden başlatma
keşif dönemini başa sarmaz. Değerlendirme ve frozen koşullar bu sayacı ilerletmez.
Etkin katsayı JSONL kaydındaki `entropy_bonus` alanında bulunur.

```powershell
.\.venv\Scripts\python.exe -m experiments.train_flylang --config configs/increment.yaml --episodes 3000 --eval-episodes 100 --seed 7
.\.venv\Scripts\python.exe -m experiments.compare_increment --episodes 3000 --eval-episodes 100 --output data/runs/increment-reproduction
```

Karşılaştırma aracı aynı seed, graph, maske, token ve simülasyon bütçeleriyle
`baseline`, `shaping_only`, `optimizer_only` ve `combined` koşullarını çalıştırır.
Birleşik koşulda ayrıca frozen ve uniform kontroller bulunur. Aday konfigürasyonun
ödül/readout dışındaki ayarları farklıysa karşılaştırma reddedilir. Her koşulun
ayrı `report.json` dosyasına ek olarak bütün ortalamalar `comparison.json` içinde
toplanır. Farklı ödül tanımları arasındaki ilerleme, ortalama ödül yerine tam
görev başarısı ve gizli test doğruluğuyla değerlendirilmelidir.

Tamamlanan 3.000-episode karşılaştırmasında increment başarısı eski yöntem için
`%0`, yalnız keşif değişikliği için `%33,3`, birleşik yöntem için `%57,3` oldu.
Ayar seçiminde kullanılmamış üç seed'de birleşik yöntemin ortalaması `%35,7`
(`%98, %2, %7`) idi; sonuç hâlâ seed'e duyarlıdır. Bütün koşullar, kesintiden
kurtarılan kayıtlar ve sınırlamalar [increment deney raporunda](docs/increment-experiment.md)
yer alır.

## Politika güncellemelerini sınırlama

`readout.max_policy_kl: 0.01`, episode sonunda önerilen ağırlık güncellemesinin
o episode'da ziyaret edilmiş **her durumdaki** eski/yeni token dağılımını
karşılaştırır. `KL(eski || yeni)` sınırı aşılırsa adım yarıya indirilerek yeniden
denenir; 21 denemede kabul edilemezse ağırlık adımı atlanır. Öğrenme yönü değişmez.
Bu kontrol yalnızca kaydedilen durumları kapsar; gelecekteki bütün programların
başarısı veya bütün durumlarda aynı sınır garanti edilmez. Varsayılanı `None`'dır.

İki deney konfigürasyonu bulunur:

- `configs/increment_bounded.yaml`: sınır eğitimin başından itibaren uygulanır.
- `configs/increment_guarded.yaml`: ek olarak `policy_kl_min_baseline: 0.8` kullanır;
  kontrol yalnızca güncelleme **öncesindeki** hareketli ödül ortalaması en az
  `0.8` iken uygulanır. Ortalama tekrar düşerse kontrol devre dışı kalır. Bu,
  başarı ölçümü değil, eğitim ödülünden türetilen bir koşuldur.

İki seçenek de deneyseldir; `increment.yaml` değiştirilmedi. Özellikle baştan
sınırlama keşif ve öğrenme hızını azaltabilir. Telemetri `update_scale`,
`weight_step_norm`, `policy_constraint_active` ve uygulandığında `max_policy_kl`
alanlarını kaydeder. Koşullu kontrol checkpoint'teki ödül ortalamasından türetilir.

```powershell
.\.venv\Scripts\python.exe -m experiments.probe_update --output data/runs/update-probe-reproduction
.\.venv\Scripts\python.exe -m experiments.benchmark_learning --config configs/increment_guarded.yaml --stages 3 --seeds 7 11 23 61 73 89 --episodes 3000 --eval-episodes 100 --conditions original --output data/runs/guarded-reproduction
```

`probe_update`, aynı ağ/RNG durumunu kopyalayıp aynı tek eğitim episode'unu normal
ve sınırlı güncellemeyle tekrar oynatır. Program ve ödül farklıysa deneyi reddeder.
Tek güncellemenin etkisi ile baştan sona eğitimin başarısı ayrı raporlanmalıdır.

Altı seed'li 3.000-episode deneyinde mevcut increment yöntemi `%76,5`, baştan
sınırlama `%0,3`, ödüle bağlı sınırlama `%71,7` başarı verdi. Tek episode
tekrarında düşüş önlense de tam eğitim iyileşmedi; `increment.yaml` varsayılan
deney yöntemi olarak korundu. Ayrıntılar ve bütün seed sonuçları
[politika kararlılığı raporunda](docs/policy-stability-experiment.md) bulunur.

## Gerçek connectome pipeline'ı (MaleCNS v1.0)

```powershell
.\.venv\Scripts\python.exe -m experiments.download_connectome                       # doğrulamalı, resume destekli
.\.venv\Scripts\python.exe -m experiments.preprocess_connectome                     # -> data/processed/malecns-v1.0-traced
.\.venv\Scripts\python.exe -m experiments.inspect_connectome data/processed/malecns-v1.0-traced --verify --output data/processed/malecns-v1.0-traced/health.json
.\.venv\Scripts\python.exe -m experiments.train_flylang --config configs/increment.yaml --subgraph configs/subgraph/<ad>.yaml --episodes 3000 --eval-episodes 100 --seed 7
```

Manifest (`configs/datasets/malecns-v1.0.json`) üç dosyayı doğrudan GCS nesne
URL'si, `generation`, boyut ve yayıncı CRC32C'siyle sabitler. İndirici `.part`
üzerinden resume eder, `Content-Length`/`Content-Range`/`x-goog-*` başlıklarını
denetler, yalnızca doğrulanan dosyayı atomik olarak yerine koyar ve makbuzu
(`manifest.json`) bütün dosyalar doğrulanınca yazar. Ön işleme ham veriyi
değiştirmez; `Traced` nöronları seçer ve kenarları ham sinaps sayısıyla
`edges.bin` (memmap) olarak saklar.

Biyolojik varsayımlar kodda değil, `--subgraph` YAML'ında bildirilir
(`configs/subgraph/TEMPLATE.yaml`): nörotransmitter → işaret, sinaps sayısı →
ağırlık ölçeği, giriş ve çıkış popülasyonları, bilinmeyen NT politikası. Koşu
klasörüne `graph_projection.json` yazılır. `--subgraph` verilmezse sentetik
graph ve `--connectome` CSV yolu aynen çalışır; sentetik deneyler regression
baseline'ı olarak korunur. Alt ağ seçim stratejisi henüz kararlaştırılmadı;
`inspect_connectome` raporu bu karar için girdidir.
