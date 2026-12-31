# Canlı 3D Python sineği

İlk çalışan sürüm: gerçek MaleCNS bağlantılarından seçilmiş 10.000 nöronlu LIF ağının eylemleri, ekranda Python koduna dönüşür. Kod ayrı bir Python sürecinde test edilir; başarı/başarısızlık puanı readout öğrenmesine geri verilir. Three.js ile oluşturulan 3D sinek bu olayları canlı gösterir.

## Açma

Proje klasöründe:

```powershell
.\.venv\Scripts\python.exe -m experiments.live_fly
```

Tarayıcı: **http://127.0.0.1:8765**. Sunucu yalnızca bu bilgisayardan erişilecek şekilde bağlanır. Aynı portta zaten açık uygulama varsa yeni sunucu başlatmak yerine adresi açın. Farklı port için `--port 8766` kullanılabilir. Normal açılış son kaydı otomatik yükler ve duraklatılmış başlar. Bağımsız eğitim sunucularına ayrı `--output` klasörleri verin.

- **Başlat / Duraklat:** nöral karar, Python kodu, test ve ödül döngüsü.
- **Tek adım:** bir nöral eylem seçilir; her eylem bir veya birkaç Python satırı oluşturabilir.
- **Görev:** identity, sabit 1/0, artırma (`x+1`), azaltma (`x-1`), iki kat (`2*x`), temel karma eğitim veya aritmetik eğitim. Temel karma mod üçlü, aritmetik mod dörtlü dengeli bloklar kullanır. Görev değiştirmek öğrenilmiş modeli korur; tamamlanmış programdan sonra duraklatılmış halde yapılır.
- **Öğrenme:** açıkken biten programın ödülü readout'u günceller. Kapalıyken yalnızca değerlendirme yapılır. Bölüm ortasında değiştirilemez.
- **Hız:** kararların ekranda görünme aralığıdır; LIF'in fiziksel zaman adımını değiştirmez.
- **Yeni tur · öğrenmeyi koru:** mevcut modele 100 deneme daha tanır; ağırlık, baseline, RNG ve toplam sayaçlar korunur. Ardından Başlat'a basın.
- **Program başına komut:** 8, 16 veya 32 seçilir; sonraki programda uygulanır. Bu Python satırı sayısı değildir.
- **Başlangıç modelinden başla:** yalnızca bu ayrı işlem (veya CLI `--fresh`) araştırma ağırlıklarından yeni bir eğitim dalı açar. Önceki klasörler silinmez.
- 3D sahnede sürükleyerek döndürün, tekerlekle yakınlaştırın. Kod panelindeki indirme düğmesi görünen Python kaynağını indirir.

Her tur 100 bölüm sınırında durur; Yeni tur ile öğrenme korunarak devam edilir. Açılışta eğitim kendiliğinden başlamaz. Three.js dosyaları yereldir; tarayıcının internete erişmesi gerekmez.

## Gerçekte çalışan parçalar

1. `PopulationCore`: 10.000 gerçek nöron ID'si, conservative işaret filtresi sonrası 95.982 ölçülmüş bağlantı; `30 * log1p(synapse_count)` ağırlık büyüklüğü.
2. Gözlem → 464 girdi nöronu → 12 ms LIF → 8 × 16 çıktı nöronu → ölçekli readout.
3. Readout, mevcut sekiz eylemden seçim yapar. Sabit şablon bu seçimi Python ifadesine çevirir. Şablon nöral seçimin yerine çözüm üretmez; LLM çalışma anında kod seçmez.
4. Program bitince `solve(x)` ayrı `python -I -S -B` sürecinde gerçekten derlenir ve beş görev girdisinde çalıştırılır. Test tablosunda bu Python sürecinin sonuçları görünür.
5. Başarı **+1**; geçerli fakat başarısız sonuç **-0,1 - 0,4 × (1 - geçen test oranı)**; geçersiz program **-0,75**; timeout **-1**. Bu Python World ödül şeması önceki FlyLang benchmark ödülünden farklıdır; skorlar doğrudan eş tutulmaz.
6. Öğrenme açıkken readout ağırlıkları güncellenir. İç connectome bağlantıları bu sürümde sabittir. Negatif puan bir öğrenme sinyalidir; biyolojik acı/duygu iddiası değildir.

Eylemler `INPUT`, `CONST_0`, `CONST_1`, `ADD`, `SUB`, `MUL`, `OUTPUT`, `STOP`; Python karşılıkları `stack.append`, `stack.pop`, aritmetik ve `return` ifadeleridir. Bu **sınırlı Python alt kümesidir**; serbest metin Python, import, dosya/ağ erişimi, döngüler ve genel programlama henüz yoktur. Kod kutusu nöral üretimi gösterir, kullanıcı tarafından keyfi Python çalıştırma alanı değildir.

## 3D modelin anlamı

### Canlı beyin (27 Eylül 2026)

Üstteki **Canlı Beyin** paneli çalışan alt ağın ölçümlerini gösterir. Kaynak,
[Google'ın erkek sinek yazısının](https://research.google/blog/a-connectomics-milestone-mapping-the-complete-male-fruit-fly-brain/)
işaret ettiği [MaleCNS v1.0 veri setidir](https://male-cns.janelia.org/download/).
Yerel dosyaların kaynak URL, boyut ve SHA-256 kayıtları
`flybrain/malecns-v1.0/manifest.json` içindedir. Google yazısındaki 166.000'den
fazla nöron ve 125 milyon sinaps, bütün CNS yayınının sayılarıdır. Bizim filtreli
arşivimiz ve 10.000 nöronluk çalışan alt ağımız bu tam haritayla karıştırılmamalı.

- Gerçek `somaLocation` koordinatları bulunan **8.806 hücre gövdesi** çizilir.
  **1.194 nöronun** konumu eksiktir; konum üretilmez. Bunlar simülasyonda kalır,
  toplam aktiviteye dahildir ve ID aramasıyla incelenir.
- **Ateşleme:** son 12 ms'de gerçekten spike üreten nöronlar aydınlanır.
  **Son voltaj:** pencere sonundaki LIF membran potansiyeli, mV olarak gösterilir.
  **Nöron sınıfı:** veri setinin anotasyonuna göre renklendirir; aktivite değildir.
- Nörona tıklayın veya `bodyId` girin; tip, sınıf, uygulamadaki girdi/çıktı rolü,
  spike sayısı ve voltaj görünür. Roller deneyde atanmıştır, biyolojik işlev
  etiketleri değildir. Haritada olmayan konumlar arama sonucunda açıkça belirtilir.
- **Girdi / çıktı / ateşleyenler** filtreleri, **Baş bölgesi / Tüm CNS** odağı ve
  döndürme/yakınlaştırma kontrolleri var. Varsayılan görüntü başa odaklıdır;
  Tüm CNS düğmesi ventral sinir kordonunu da kadraja alır.
- Alttaki grafik her 1 ms'deki gerçek toplam spike sayısını gösterir. Sürgüde
  0, bütün pencereyi; 1–12, seçilen kayıt karesini gösterir. Yeni karar gelince
  görünüm yeniden toplam pencereye döner. Voltaj her zaman pencere sonunundur.
- **Bağlantı örneği**, tutulan grafın gerçek kenarlarından seçilen en fazla
  3.000 soma arası düz çizgiyi açar. Bunlar akson yolları veya sinapsların
  uzamsal konumu değildir. Tam dallanmış morfoloji henüz indirilmedi.
- Duraklatınca son ölçüm sabit kalır; bağlantı kesilirse etiket bunu belirtir.
  Pencereler her nöral eylemden sonra güncellenir, arada yapay spike animasyonu
  üretilmez. Ekran zamanı ve biyolojik simülasyon zamanı farklıdır.

Bu, gerçek bağlantı yapısı üzerinde **hesaplanan LIF aktivitesidir**; biyolojik
sineğin kaydedilmiş aktivitesi veya beyninin birebir fizyolojik emülasyonu değildir.
Paylaşılan FlyWire logolu görselin tam olarak aynı erkek örneğe ait olduğu
doğrulanmadı; veri kökeni görselden değil resmi kaynak ve manifestten doğrulandı.

### Sinek bedeni

`ui/fly.js` gerçek üç boyutlu geometri üretir: baş, bileşik göz görünümü, göğüs, segmentli karın, altı eklemli bacak, iki saydam damarlı kanat, antenler ve küçük klavye. Kamera serbestçe döndürülebilir.

Aktif komut klavye tuşunu ve bacak animasyonunu, aktivite kanat ve ışık yoğunluğunu, ödül/ceza renk tepkisini etkiler. Bunlar **nöral olayların görselleştirmesidir**; gerçek sinek kasları, uçuş fiziği veya anatomik motor kontrolü simüle edilmiyor. Gövdedeki ışıklar anatomik nöron koordinatları değildir. 3D model, EM morfolojisinden çıkarılmış biyolojik mesh değildir.

## Kayıtlar ve başlangıç modeli

Kaynak: `data/runs/readout-dependence/scaled_bias/`, seed 7. Identity Stage 2, sabit görevler Stage 1 endpoint'inden başlar. Sabit 0 görevi önceki modelin özel olarak eğitildiği bir görev değildir; transfer başarısı düşük olabilir.

Karma mod aynı Stage 2 modelini bütün görevlerde kullanır. İnsan arayüzündeki
görev adı nöral ağa verilmez; sabit görev ipucu ve üç girdi/çıktı örneği kullanılır.
Önceki `mixed-python-pilot` deneyi yarıda kalmıştır (seed 7 tamam, seed 11 kısmi).
Üç seed için toplu başarı sonucu veya otomatik model terfisi yoktur.

Her oturum `data/runs/live-python/<tarih-id>/` altında:

- `session.json`: kaynak endpoint/hash, seed, model ve ödül varsayımları.
- `episodes.jsonl`: gerçek eylemler, Python kaynağı, test çıktıları, ödül ve öğrenme metrikleri.
- `latest_endpoint.npz`: o oturumun son tamamlanmış bölümündeki ağırlık ve metadata.
- `live_state.npz`: her komut/kontrol sonrası atomik tam kayıt. Ağırlık/baseline,
  RNG'ler, yarım program/görev, öğrenme izleri, LIF voltaj/refrakter durumu,
  sonuçlar ve sayaçlar dahildir. Pickle kullanılmaz.
- Çıktı klasöründeki `latest-session.json` son tam kaydı gösterir.

Araştırma endpoint'leri değiştirilmez. Normal açılış **tam kayıttan devamdır**;
yarım program korunur, son güncelleme yeniden uygulanmaz. Geri yüklenen durum
yeni dal klasörüne yazılır; kaynak kayıt korunur. Uyuşmayan/bozuk kayıt sessizce
sıfırlanmaz, hata verilir. Nöral komut bitmeden süreç kapanırsa son tamamlanıp
kaydedilmiş komuttan devam edilir. Atomik yazma önceki geçerli dosyayı korur.

Eski sürümde yalnızca `latest_endpoint.npz` varsa uyumlu en son kayıttan
ağırlık/baseline/politika RNG ve sayaçlar aktarılır. Eski biçim yarım programı,
LIF durumunu ve görev sırasını kaydetmiyordu; bu aktarım yeni program/görev sırası
başlatır. Bundan sonraki tam kayıtlar yarım programdan da devam eder.

## Sınırlar ve doğrulama

Yalnızca sabit komut şablonları kabul edilir. Seçilen 8/16/32 komut ve 32 test girdisi, 128 bit girdi / 256 bit sonuç sınırı, 3 saniye süreç zaman aşımı uygulanır. Her aritmetik ara sonuç da 256 bit ile sınırlanır. Şablonlarda döngü/özyineleme yoktur. Süreç `__builtins__` erişimi olmayan tanımlı fonksiyonu çalıştırır. Bu, keyfi saldırgan Python kodunu kabul eden genel amaçlı OS sandbox'ı olarak sunulmaz.

Yerel sunucu Host/Origin ve JSON boyutu kontrolü yapar, yalnızca izinli statik dosyaları sunar. API keyfi dosya yolu veya Python kaynak metni almaz. Yeni girdiler altında nöral durumun sonlu olması ve voltaj sınırları her adımda denetlenir.

Güncel tam suite: **267 passed in 35.43s**. Spike karelerinin gerçek sayımlarla
eşleşmesi, telemetri açılınca dinamiklerin değişmemesi, ID/koordinat hizası,
eksik konumlar, reset temizliği ve HTTP erişim sınırları kapsanır.
[Güncel test kaydı](../data/analysis/arithmetic_tests.json).

28 Eylül aritmetik arayüz kontrolü geçti: dört görevin her birinde iki deneme,
toplam sekiz gerçek Python programı ve sekiz öğrenme güncellemesi. Yeni turda
ağırlık/baseline korundu. Beyin sayımları, voltaj ve kare kontrolleri, duraklatılmış
görüntünün değişmemesi, masaüstü ve mobil görünüm doğrulandı; tarayıcı hatası yok.
[Aritmetik tarayıcı kaydı](../data/analysis/live-ui-arithmetic-verified/verification.json) ·
[Güncel ekran görüntüsü](../data/analysis/live-ui-arithmetic-verified/desktop.png).
Bu kontrol arayüzün çalışmasını ölçer. Ayrı araştırma deneyinde artırma ve iki kat
görevlerinde 0/24, azaltmada 1/24 gizli test başarısı görüldü; güvenilir aritmetik
öğrenimi henüz gösterilmedi. Deney ağırlıkları kullanıcının modeline aktarılmadı.
Güncel kullanıcı dalının 19 öğrenme güncellemesi ve tam durumu korundu:
[Güncel kayıt aktarımı](../data/analysis/arithmetic_live_upgrade.json).

Kalıcı devam doğrulamasında test sunucusu yarım program sırasında gerçekten
kapatılıp yeniden açıldı. Program, bütün model dizileri, nöral durum ve sayaçlar
aynı kaldı. [Süreç yeniden başlatma kaydı](../data/analysis/continuation_restart.json).
Tarayıcıda 16 komut seçimi ve Yeni tur sonrası ağırlık/baseline koruma da geçti:
[Devam arayüzü kontrolü](../data/analysis/live-ui-continuation/verification.json).
Kullanıcının eski kaydındaki 100 öğrenme güncellemesi kayıpsız aktarıldı;
[aktarım kontrolü](../data/analysis/live_continuation_import.json).

Canlı beyin + karma görev Chrome/WebGL doğrulaması geçti: 6 program, 6 readout
güncellemesi, her görevden 2 deneme; son pencerede 298 aktif nöron / 394 spike.
Duraklatılmış görüntü piksel düzeyinde değişmedi; ID araması, voltaj/kare
kontrolleri ve mobil görünüm doğrulandı, tarayıcı hata listesi boş.
[Önceki karma görev tarayıcı kaydı](../data/analysis/live-ui-neural-final/verification.json) ·
[Beyin görüntüsü](../data/analysis/live-ui-neural-final/brain-live.png).
Bu yazılımsal WebGL koşusunda 3 Python süreç zaman aşımı, 2 geçerli başarısızlık
ve 1 başarı vardı. Zaman aşımı nedeni kesinleştirilmedi; 3 saniye sınırı ve
gerçek negatif ödüller korundu. Bu küçük UI koşusu öğrenme benchmark'ı değildir.

İlk Python/oturum/HTTP sürümünün tarihsel sonucu **241 passed in 18.40s** idi.
[Önceki test kaydı](../data/analysis/live_python_tests.json).

Gerçek Chrome/WebGL tarayıcı kontrolünde: 5 program, 5 readout güncellemesi, 4 negatif geri bildirim ve 1 başarılı **+1** ödül. Sonuçlar başarı garantisi veya öğrenme benchmark'ı değil, çalışan uçtan uca akış kanıtıdır. Başlat/duraklat/tek adım ve mobil taşma kontrolü geçti; tarayıcı hata kaydı boş. [Tarayıcı doğrulaması](../data/analysis/live-ui/verification.json).

[Masaüstü görüntüsü](../data/analysis/live-ui/desktop.png) · [3D model](../data/analysis/live-ui/fly-3d.png) · [Mobil görünüm](../data/analysis/live-ui/mobile.png).

İsteğe bağlı tarayıcı doğrulama aracı `experiments/check_live_ui.py` Playwright kullanır. Playwright 1.63.0 yalnızca geliştirme/doğrulama için `.venv` içine kuruldu; uygulamayı açmak için gerekli değildir. Three.js r180'in MIT lisansı ve indirme hash'leri `ui/vendor/` altındadır; başvuru [Three.js resmi belgeleri](https://threejs.org/docs/).

## Komut seçimi ve geniş keşif

Komut Seçimi panelindeki sekiz çubuk, son komut seçilmeden hemen önceki gerçek
olasılıklardır. İzin verilmeyen komutların olasılığı sıfırdır. Ölçüm rastgele sayı
üretmez ve öğrenmeyi değiştirmez. Son 40 tamamlanan program için farklı kod,
en sık programın payı, boş çıktı, başarı ve aritmetik komut sayısı ayrı gösterilir.
Aynı doğru programın tekrarlanması hata değildir.

**Geniş keşif**, duraklatılmış halde programlar arasında açılır. Öğrenilmiş
ağırlıkları/baseline/RNG'yi korur; temperature 2 ve entropy_bonus 0.05 kullanır.
Çıktı üretilmeden STOP seçilemez; bu koşul yalnız oluşturulmuş komutlara bakar,
görevin çözümünü veya gizli testleri kullanmaz. Bütçe aşılırsa gerçek başarısızlık
kaydedilir, tamamlayıcı kod eklenmez. Mod tam kayıtta saklanır. Eski kayıtlar
eski ayarlarla açılır; geçmiş karar olasılıkları sonradan tahmin edilmez.

Üç seed'li karşılaştırmada kontrol/yeni mod: boş çıktı 22/0, çalışır program
86/107, gizli başarı 23/31 (her biri 108 değerlendirme). Modun kendi eğitim
öncesi başarısı 25/108 idi. Boş çıktıyı engellemek sözdizimi desteğidir; bu küçük
deney genel programlama veya aritmetik öğreniminin kanıtı değildir.
[Bütün denemeler ve ölçüm sınırları](../data/analysis/repetition_report.md).
Son tam suite: **273 passed in 31.19s**.

[Keşif arayüzü doğrulaması](../data/analysis/live-ui-exploration-verified/verification.json)
ve [komut olasılığı paneli](../data/analysis/live-ui-exploration-verified/policy.png).
3 Ekim'de ana kullanıcı oturumunda mod etkinleştirildi; 100 güncelleme,
ağırlıklar, baseline, RNG ve nöral durum korundu. Kullanıcının 32 komut tercihi
de korundu; bu bütçe için ayrı öğrenme başarısı ölçülmedi. Yeni tur sınırı 200,
oturum duraklatılmış halde hazır.
[Ana oturum aktarım kontrolü](../data/analysis/exploration_live_upgrade.json).

## Bundan sonrası

3 Ekim örnek ayrımı deneyinde, ikinci örnek kanalında y-x değişimi ve
yumuşak nöral çıkış dönüşümü, ilk karardan önce 36 ms duyusal beklemeyle
birlikte denendi. Tanısal sınıflandırıcı 80 ayrı örnekte %25 → %50 ayrım sağladı;
bu sınıflandırıcı politikaya eklenmedi. Üç seed'li ödülle öğrenme deneyi
768 eğitim / 960 değerlendirme yaptı. Paket eğitimde bir artırma ve bir iki kat
programı buldu; son gizli değerlendirmede yeni görevlerin her biri 0/48 kaldı.
Bu yüzden ana kodlama/model değiştirilmedi; geniş keşif modu ve mevcut
öğrenme korunuyor. Sonraki çalışma seyrek doğru program keşfi ve pekişmesidir.
[Deney raporu ve bütün kontroller](../data/analysis/task_learning_report.md) ·
[Canlı kayıt koruma kontrolü](../data/analysis/task_learning_live_integrity.json).
Son tam suite **312 passed in 57.23s**:
[Test kaydı](../data/analysis/selection_evaluation_tests.json).

Program keşfi deneyinde serbest üretim, görevden bağımsız tek ifade müfredatı
ve yalnız kendi başarılı nöral izlerinden ek öğrenme karşılaştırıldı.
Üç seed, toplam 2304 eğitim ve 1080 değerlendirme; 994 ek öz-pekiştirme adımı.
Hazır çözümler eğitime verilmedi. İfade koşuluna göre artırma 1/36’dan 6/36’ya,
iki kat 3/36’dan 12/36’ya çıktı; azaltma 0/36 kaldı. Girdiyi geri verme 13/36’dan
9/36’ya düştü. Aynı görev/girdi sırasındaki yeni görev başarısı canlı sinyalde
8/54, sıfır sinyalde 3/54, yanlış örnekte 9/54: doğru görev koşullanması henüz
gösterilemedi. Yeni yöntem araştırma katmanında kaldı; canlı modelde açılmadı.
Kaynak kaydın hash’i aynı ve 200 öğrenme güncellemesi korundu.
[Deney raporu](../data/analysis/discovery_report.md) ·
[Kayıt koruma kontrolü](../data/analysis/discovery_live_integrity.json).

Çıkış sinyali ölçümünde aynı 128 çıkış nöronu 8/32/64/128 özellik olarak
incelendi. Daha ayrıntılı çıkışlar tek başına belirgin iyileşme sağlamadı.
12 → 36 ms karar penceresinde mevcut yumuşak sekiz özellik için tanısal görev
ayrımı ilk kararda %46,2 → %53,8, INPUT sonrası %32,5 → %50,4,
INPUT/CONST_1 sonrası %33,8 → %44,2 oldu. Bunlar aynı modelin üç farklı örnek
seed’iyle yapılan tanılardır; sınıflandırıcı yalnız ölçüm içindir, ajanın
politikasına eklenmedi. Doğru Python üretimi veya ödülle öğrenme artışı henüz
ölçülmedi. Uzun pencere daha fazla hesaplama yapar ve ilk sonuçtan sonra seçilen
takip koşuludur. Canlı model 12 ms karar penceresini ve 200 öğrenme güncellemesini
korur. [Çıkış raporu](../data/analysis/output_signal_report.md) ·
[Kaydın korunması](../data/analysis/output_signal_live_integrity.json).

Karar penceresinin ödülle öğrenme karşılaştırması da tamamlandı: üç seçim seed’i,
768 eğitim / 960 değerlendirme. Ortak ifade müfredatı ve aynı model kopyasıyla
12 ms’den 36 ms’ye geçişte identity 11/36 → 17/36; artırma 0/36 → 1/36,
azaltma 4/36 → 2/36, iki kat 2/36 → 3/36. Yeni görevler toplamı iki koşulda
da 6/108 (%5,6). 36 ms’de sıfır kontrolü 3/108, yanlış örnek 7/108:
doğru görev koşullanması geçmedi. Uzun pencere 149.112 tick, kısa pencere
70.536 tick yaptı; bütün koşullarda timeout 0. Bu sınırlı ölçüm daha uzun
simülasyonun tek başına yeni görev öğrenimini iyileştirdiğini göstermedi.
Canlı pencere 12 ms, kullanıcının kaydı 200 güncelleme olarak korundu.
[Öğrenme raporu](../data/analysis/window_learning_report.md) ·
[Kaydın korunması](../data/analysis/window_learning_live_integrity.json).

Nöral geçmiş deneyinde mevcut, önceki ve ilk kararın gerçek nöral özellikleri
birleştirildi; her programda geçmiş sıfırlandı. 24 özellikli aday, aynı boyutta
mevcut sinyali üç kez tekrarlayan kontrolle karşılaştırıldı. Eski ağırlıklar ve
bias taşındı, ek sütunlar sıfırdan başladı; ilk programlar aynıydı.
Tanısal görev ayrımı konum 1’de %32,5 → %55, konum 2’de %33,8 → %50,4 oldu.
768 eğitim / 768 değerlendirmede yeni görev başarıları kontrol 3/72, geçmiş
4/72; identity 13/24 → 7/24. Yanlış örnek 4/72, geçmişi kapatma 3/72,
sıfır sinyal 1/72: doğru görev koşullanması ve önceki beceriyi koruma geçmedi.
Bu aday yalnız araştırma katmanında kaldı; canlı model 8 özellik ve 200
güncellemesini koruyor. Kesintide eksik kalan son 32 kontrol kaydedilmiş
endpoint’ten tamamlandı; eğitim tekrarı yok. Ek 32 kurtarma doğrulaması ana
deney sayısından ayrıdır. [Geçmiş raporu](../data/analysis/history_learning_report.md) ·
[Kaydın korunması](../data/analysis/history_learning_live_integrity.json).

Nöral etkileşim deneyinde 24 geçmiş özelliğine 64 çarpım eklendi: aday
mevcut×ilk karar, eş boyutlu kontrol mevcut×mevcut sinyali kullandı. Eski
ağırlık/bias taşındı, yeni sütunlar sıfırlandı; başlangıç programları aynıydı.
Üç seed ve 768 eğitim / 768 değerlendirmede her iki koşul identity 9/24,
artırma 2/24, azaltma 1/24, iki kat 1/24 üretti. Yeni görev toplamı 4/72.
Context için sıfır 2/72, yanlış örnek 4/72, yalnız çarpımları kapatma 3/72:
geçiş eşiği geçmedi. İç connectome değişmedi, timeout 0. Yeni çarpımlar bu
ölçümde üstünlük sağlamadı; 88 özellikli araştırma readout’u canlı 8 özellikli
modele aktarılmadı. [Etkileşim raporu](../data/analysis/interaction_learning_report.md) ·
[Kaydın korunması](../data/analysis/interaction_learning_live_integrity.json).

Ödül etkisi tanısı 2304 eski kendi-program nöral izi ve 994 öz-pekiştirme
adımını tekrar hesapladı; dokuz son ağırlık kaydının farkı 0, baseline ve
sayaçlar aynı. Yeni nöral simülasyon/eğitim yapılmadı. 329 başarılı programın
kendi iz olasılığı hiçbir gerçek güncellemede azalmadı. 1975 başarısız programın
23’ünde reward negatif olsa da reward−baseline pozitifti; actual iz olasılığı
21 kez arttı. Bu göreli policy-gradient davranışı tek başına uygulama hatası
değildir. Başarılı güncellemelerin başka görevlerin ilk başarılı sabit izlerine
etkisi 442/741 karşılaştırmada negatifti. Bu posthoc panel ölçümü, taze girdilerde
unutma veya genel başarı testi değildir. Görev bazında ödül referansı sonraki
eşlenmiş eğitim adaydır; ana modelin 200 güncellemesi korundu.
[Ödül raporu](../data/analysis/reward_credit_report.md) ·
[Kaydın korunması](../data/analysis/reward_credit_live_integrity.json).

### Görev bazında ödül referansı deneyi

Ortak hareketli ödül ortalamasıyla dört ayrı görev ortalaması, aynı kaynak
model ve üç seed kullanılarak karşılaştırıldı. Görev adı yalnız program
tamamlandıktan sonra reward referansını seçti; komut seçen actor girdisine
eklenmedi. 768 eğitim ve 672 değerlendirmede yeni görev başarısı ortak yöntemde
3/72, ayrı referansta 2/72 oldu. Identity 6/24'ten 4/24'e düştü; yanlış örnek
kontrolü geçmedi. Timeout yoktu. Bu yöntem canlı eğitime eklenmedi.

Critic ortalamaları/sayaçları `critic.json` araştırma dosyalarında tutulur;
`endpoint.npz` tek başına bu araştırma eğitimini sürdürmez. İç connectome sabit,
yalnız readout ödülle eğitildi. Başarı/ceza miktarları değiştirilmedi.
[Deney raporu](../data/analysis/task_critic_report.md) ·
[Canlı kaydın korunması](../data/analysis/task_critic_live_integrity.json).

### Program ödülünün kararlara dağılımı

2304 eski kendi programı ve 994 öz-pekiştirme adımı yeniden hesaplandı;
endpoint ağırlıkları tam eşleşti. Başarılı programların 1159 serbest kararından
155'inin olasılığı toplam güncellemede azaldı. İki operandlı ifadelerde ilk iki
kararın 339/692 gradyan çifti birbirine karşı yöndeydi. Toplam iz olasılığı ve
tek karar olasılığı farklı ölçümlerdir; bu bulgu tek başına uygulama hatası değildir.

Aynı operand/işleç ailesinde tek komut değişikliği, kalan program sabit
tutularak eğitim testlerinde değerlendirildi. 1288 başarısız ifade programının
395'i bu şekilde eğitim testlerini geçebiliyor. Sonraki sinir durumları tekrar
simüle edilmediği için bu yerel müdahale on-policy Q değildir. Kısmi test
başarısı daha yüksek puan verebilir; sonuç genel doğru algoritma anlamına gelmez.
Alternatifler eğitime eklenmedi; ana kayıt korunuyor.
[Karar katkısı raporu](../data/analysis/decision_credit_report.md) ·
[Canlı kaydın korunması](../data/analysis/decision_credit_live_integrity.json).

### Karar konumuna göre readout ayrımı

İlk karar ile sonraki kararlar için ayrı ağırlık blokları, aynı başlangıç
olasılıkları/özellik normları ve tensor boyutundaki ortak kontrolle karşılaştırıldı.
Shared bloklar birbirinin kopyasıdır; ayrı koşul konuma göre farklı davranabilir,
dolayısıyla etkin kapasitenin eşit olduğu iddia edilmez. Görev etiketi kullanılmaz.

Üç seed, 768 eğitim/768 değerlendirmede identity 6/24'ten 12/24'e çıktı; yeni
aritmetik görevleri iki koşulda da 3/72 kaldı. Sıfır sinyal kontrolünde yönlendirilmiş
bias açık kaldı; ayrı koşulun yeni görev başarısı burada 4/72, yanlış örnekte 2/72,
ağırlık bloklarını ters çevirince 3/72 oldu. Geçiş ölçütleri geçmedi, timeout yoktu.

768 güncelleme kendi kaydedilmiş nöral özellik/maske/seçimlerinden yeniden
hesaplandı; altı endpoint ağırlık farkı 0, baseline/sayaçlar eşleşti. Ana modelin
200 güncellemesi korundu. 18 özellikli araştırma endpoint'i canlı 8 özellikli
modelin tam oturum kaydı değildir; otomatik aktarım yapılmadı.
[Deney raporu](../data/analysis/role_learning_report.md) ·
[Canlı kaydın korunması](../data/analysis/role_learning_live_integrity.json).

### Çıktı uzaklığıyla ödül karşılaştırması

Yanlış ama çalışan programlarda eğitim testlerinin `1/(1+|çıktı-hedef|)`
yakınlığına en fazla +0,1 bonus verildi; yanlış ödül negatif, başarı/invalid/
timeout/çıktısız cezalar korundu. Shaped reward sonraki gözlemin önceki-ödül
kanalına da girdi. Gizli değerlendirme eski evaluator ile yapıldı.

Üç seed, 768 eğitim/672 değerlendirmede yeni görevler 3/72'den 1/72'ye düştü.
Identity 6/24'ten 8/24'e çıktı; gizli ortalama çıktı hatası 1578,99'dan 2296,90'a
arttı. Sabit çıktı 45/96'dan 43/96'ya düştü; yeni görevlerde girdiyi olduğu gibi
geri verme 29/72'den 31/72'ye çıktı. Yakınlık bonusu güvenilir öğrenme sağlamadı.
Geçiş ölçütleri geçmedi; timeout yoktu, canlı modele aktarılmadı.

Altı endpoint kendi kayıtlı seçimlerinden yeniden kuruldu; ağırlık farkı 0,
baseline/sayaçlar eşleşti. Ağırlıklar, örnekler ve gerçek worker sonuçları
denetlendi. Eğitimde keşfedilen program sayısı, son politikanın başarısı değildir.
[Deney raporu](../data/analysis/distance_reward_report.md) ·
[Canlı kaydın korunması](../data/analysis/distance_reward_live_integrity.json).

### Keşif ve kararlı komut seçimi

Altı sabit endpoint sıcaklık 2, sıcaklık 0,5 ve izinli en yüksek olasılıkla
seçimde karşılaştırıldı. 576 eski değerlendirme kullanıldı; 1152 yeni bölüm ve
24 restore kontrolü yürütüldü. Her seçim koşulu aynı görev/örnek ve sıfır/yanlış
örnek kontrolleriyle ölçüldü. Greedy RNG tüketmez; kaynak durum kopyada korunur.

İki eğitim yönteminde greedy identity 24/24, yeni görevler 0/72 oldu. Yanlış
örneklerde de bütün yeni görevlere identity programı üretildi (72/72). Sıfır
nöral çıktı identity başarısını original modelde 16/24'e, distance modelde
8/24'e düşürdü. Nöral sinyal eski beceriye katkı sağlıyor; örnekten doğru yeni
işleme geçiş gösterilmedi. Sıcaklık düşürmek tek başına bu sorunu çözmedi.

Ayarlar gizli sonuçlardan önce sabitlendi; bu karşılaştırma bağımsız yeni test
ailesinde doğrulanmış öğrenme kazancı değildir. Yeni eğitim ve canlı ayar
değişikliği yapılmadı; 200 ana güncelleme korundu. Timeout yoktu.
[Deney raporu](../data/analysis/selection_evaluation_report.md) ·
[Canlı kaydın korunması](../data/analysis/selection_evaluation_live_integrity.json).

### Sabit bias / yalnız nöral readout eğitimi

Aynı 200 güncellemeli başlangıç politikasında başlangıç bias sütunu ileri
geçişte korunup eğitim sırasında sabitlendi (`freeze_bias=True`) ve mevcut
eğitilebilir bias koşuluyla 3 seed, 768 eğitim ve 1344 değerlendirme (explore
T=2 ve greedy argmax; live/zero/wrong kontrolleri) üzerinden karşılaştırıldı.

Bias dondurulduğunda `greedy / zero` identity başarısı 16/24'ten 0/24'e düşerek
(live 22/24) eski becerinin nöral ağırlıklara taşındığını gösterdi; ancak yeni
görevler explore'da 1/72, greedy'de 0/72 kaldı ve yanlış örneklerde de 64/72
identity üretildi. İki seçim koşulunda da geçiş eşikleri geçmedi; timeout yoktu.
768 kendi-iz güncellemesi 0.0 farkla yeniden doğrulandı; canlı modele aktarım
yapılmadı ve 200 ana güncelleme korundu.
[Deney raporu](../data/analysis/frozen_bias_report.md) ·
[Canlı kaydın korunması](../data/analysis/frozen_bias_live_integrity.json).

### Merkezlenmiş (sıfır-ortalamalı) nöral readout eğitimi

Sabit bias koşulunda nöral çıktı oranlarından (`[0, 1]`) eğitim ayrımında
etiketsiz ölçülen ortalama $\mu$ çıkarıldı ve $W_\text{init}\mu$ sabit bias'a
katlanarak başlangıç politikası birebir korundu. 3 seed, 768 eğitim ve 1344
değerlendirmede (`explore` T=2 ve `greedy` argmax; `live`/`zero`/`wrong`)
yeni görevde greedy identity davranışı 59/72'den 43/72'ye geriledi, ancak yeni
görev başarısı explore'da 1/72, greedy'de 0/72 kaldı (eğitim içi yeni görev
keşfi 3/288). İki seçim koşulunda da geçiş eşikleri geçmedi; timeout yoktu.
768 kendi-iz güncellemesi 0.0 farkla doğrulandı; canlı modele aktarım yapılmadı
ve 200 ana güncelleme korundu.
[Deney raporu](../data/analysis/centered_readout_report.md) ·
[Canlı kaydın korunması](../data/analysis/centered_readout_live_integrity.json).

### Kendi-keşif öz-pekiştirme + merkezlenmiş sabit bias

3 seed, 192 eğitim/seed (1152 eğitim + 1344 explore/greedy değerlendirme) ile
açık biaslı kendi-keşif öz-pekiştirme (`trainable_replay`, 674 ek adım) ve
merkezlenmiş sabit biaslı öz-pekiştirme (`centered_replay`, 492 ek adım)
karşılaştırıldı. `trainable_replay` global bias'ı `double` alışkanlığına
kaydırdı (greedy `double` live 24/24, zero 24/24, wrong 23/24; `identity`
2/24'e düştü). `centered_replay` bias'ı sabit tuttu (`bias_drift_l2 = 0.0`),
ancak 492 öz-pekiştirme adımına rağmen yeni görevler explore'da 1/72, greedy'de
0/72 kaldı. İki seçim koşulunda da geçiş eşikleri geçmedi; timeout yoktu.
1152 eğitim + bütün öz-pekiştirme adımları 0.0 farkla doğrulandı; canlı modele
aktarım yapılmadı ve 200 ana güncelleme korundu.
[Deney raporu](../data/analysis/centered_replay_report.md) ·
[Canlı kaydın korunması](../data/analysis/centered_replay_live_integrity.json).

### 10.000 nöronluk alt ağda görev sinyali taraması

Salt-okunur tanısal taramada (3 seed, konum başına 240 ayrık heldout örnek,
ağırlık/connectome değişikliği yok) 464 girdi ve 128 çıktı nöronunu dışlayan
9.408 iç ara nöronun spike oranları ve eşik altı membran voltajı incelendi.
128 çıktı nöronundan yalnız 8–9'u ateşlerken, 1.588+ iç ara nöron değişen eşik
altı voltaj taşıdı; iç voltajda heldout görev ayrımı %85,4–%95,0'e ulaştı
(girdi üst sınırı `input_464` %78,8–%85,0, mevcut `smooth_8` %32,5–%46,2).
Bu tanısal ölçüm kod üretim başarısı değildir; görev sinyalinin connectome
içinde oluşup eşik altında sıkıştığını gösterir. Aktör eğitilmedi ve 200 ana
güncelleme korundu.
[Tanısal rapor](../data/analysis/connectome_signal_probe_report.md) ·
[Canlı kaydın korunması](../data/analysis/connectome_signal_probe_live_integrity.json).

### Çıktı nöronu voltajı ve LIF kazanç kalibrasyonu

Salt-okunur taramada `1x, 2x, 4x, 8x` sinaptik kazançlar ve mevcut 128 çıktı
nöronunun eşik altı membran voltajı ölçüldü. Kararlı `1x` (`scale=30.0`)
rejiminde 128 çıktı nöronunun 71'i değişen voltaj taşıdı; hiçbir yeni nöron
veya etiketli seçim eklemeden `output_128_voltage` heldout görev ayrımı
%74,2 / %83,3 / %77,1'e ulaştı (`output_8_voltage` %58,3 / %60,0 / %52,9;
`smooth_8` spike %46,2 / %32,5 / %33,8). Kazancı `2x/4x/8x` artırmak ağı
kararsızlaştırdı (`stable_all=False`) ve çıktı ayrımını düşürdü. Aktör
eğitilmedi ve 200 ana güncelleme korundu.
[Kalibrasyon raporu](../data/analysis/gain_voltage_probe_report.md) ·
[Canlı kaydın korunması](../data/analysis/gain_voltage_probe_live_integrity.json).

### 128 çıktı nöronu voltaj readout + merkezlenmiş sabit bias replay

Kararlı `1x` connectome üzerinde 128 çıktı nöronunun `sigmoid((v+70)/20)`
normalize eşik altı voltajı, 8 kanallı spike readout ile aynı sabit başlangıç
bias'ı ve dengeli kendi-keşif öz-pekiştirme altında (3 seed, 1152 eğitim +
1344 explore/greedy değerlendirme) karşılaştırıldı. Explore yeni görevleri
1/72'den 4/72'ye çıktı, ancak `zero` ve `wrong` kontrolleri de 4/72 verdi ve
greedy tüm kontrollerde 24/24 identity kaldı. Kalibre voltaj sapmasının
ortanca standart sapması yalnız 0,0147 olduğu için voltaj logit katkısı sabit
bias'ı aşamadı. 1152 eğitim + replay adımı 0.0 farkla doğrulandı; canlı modele
aktarım yapılmadı. [Voltaj replay raporu](../data/analysis/voltage_replay_report.md).

### Nöron başına z-skor standartlaştırılmış 128 çıktı voltajı readout

Aktif 98 çıktı nöronunun voltajı eğitim ayrımında etiketsiz ölçülen `(mean_v, std_v)`
ile standartlaştırıldığında (`z_voltage_replay`, 3 seed, 1152 eğitim + 1344
değerlendirme), proje tarihinde ilk kez **hem explore hem greedy seçimde `live`
hem `zero` hem `wrong` kontrollerini geçti**: greedy `live` `identity 21/24` ve
yeni görevler **13/72 (%18,1)** (`artırma 8/24`, `azaltma 3/24`, `iki kat 2/24`)
verirken `zero` **0/72** ve `wrong` **4/72**'ye (`identity` 12/24'e) düştü.
Özellikle `seed=7` greedy'de dört görevi birden (`8/8, 4/8, 2/8, 1/8`) çözdü.
Tam %25/görev geçiş eşiği henüz geçmediği (ve 1 geçici timeout gözlendiği) için
canlı modele aktarım yapılmadı. 1152 eğitim + replay adımı 0.0 farkla doğrulandı.
[Z-voltaj replay raporu](../data/analysis/zvoltage_replay_report.md).

### 384 bölümlük z-voltaj + halka tampon öz-pekiştirme

384 eğitim/seed ve görev başına en fazla 8 kendi başarılı izini tutan halka
tamponla (3 seed, 0 timeout, 1152 eğitim + 1776 replay + 1248 değerlendirme)
her 3 seed dört görevi birden çözdü: greedy `live` `identity 17/24 (%70,8)`,
`artırma 13/24 (%54,2)`, `azaltma 13/24 (%54,2)`, `iki kat 3/24 (%12,5)`
(yeni görevler **%40,3**, 4 görev toplamı **%47,9**). Yanlış örneklerde toplam
başarı **%10,4**'e, sıfır nöral sinyalde yeni görevler **%0,0**'a düştü; yeni
görevde identity kestirmesi **72/72'den 2/72'ye** indi. `iki kat` (%12,5) ve
greedy `identity` (%70,8) eşikleri kıl payı kaçtığı için canlı modele aktarım
yapılmadı. [384 bölümlük z-voltaj raporu](../data/analysis/zvoltage_budget_report.md).

### 384 bölümlük karar-rolü ayrılmış z-voltaj + halka tampon

128 çıktı nöronunun z-skor voltajı 3 bağımsız karar-rolü bloğuna (`pos 0`,
`pos 1`, `pos 2+`; 384 özellik + sabit bias `b'`) ayrıldı (3 seed, 1152 eğitim
+ 1728 replay + 1248 değerlendirme). Explore yeni görev başarısı %18,1'den
%22,2'ye (`wrong` %11,1), greedy `iki kat` %12,5'ten %20,8'e (`seed=7`'de %50)
çıktı; ancak 3× parametre bölünmesi genel greedy başarısını %47,9'dan %34,4'e
düşürdü. Bütün 6 checkpoint 0.0 farkla doğrulandı; canlı modele aktarım
yapılmadı. [Rol-ayrılmış z-voltaj raporu](../data/analysis/zvoltage_role_report.md).

Çalışan 3D/Python döngüsü ve kalıcı oturum geri yükleme tamamlandı. Örneklerden görev öğrenme başarısı, daha karmaşık görev müfredatı ve Python eylem/dil kapsamı geliştirilmelidir. Kaç araştırma denemesi gerekeceği bilinmiyor; genel Python kodlama hedefi henüz tamamlanmadı.

## Uzun programların eğitimi

**Aritmetik eğitimi** seçeneği her dört programda girdiyi geri verme, artırma,
azaltma ve iki katını üretme görevlerini seed'li rastgele sırayla gösterir.
Aynı bloktaki üç girdi örneği aynıdır; hedef çıktılar göreve göre değişir.
Ağa dört görev için de aynı Stage 2 ipucu verilir. İnsan arayüzünde görünen
görev adı nöral gözleme eklenmez. Önceki identity görevi de tekrar edilerek
unutma izlenebilir. Görev başına sayaçlar birikimlidir.

Sabit aritmetik görevler de ayrı ayrı seçilebilir. 16 komut yeterli bir ilk
deneme bütçesidir; örnek doğru çözümler beş komutla ifade edilebilir, ancak
bu çözümler eğitim sırasında ağa verilmez. Gizli testler yalnızca ayrı
araştırma değerlendirmesinde kullanılır; ödül hesaplamasına katılmaz.

Eski kayıtlar açılınca yeni görev sayaçları sıfırdan eklenir, öğrenilmiş
ağırlıklar ve eski sayaçlar korunur. Yeni aritmetik deneylerinin çıktıları
`data/runs/arithmetic-python-pilot/` (ön koşu) ve `data/runs/arithmetic-python-isolated/`
(ayrı çalıştırılmış tekrar) altındadır; kullanıcı modeline otomatik
aktarılmaz. Sonuçları [aritmetik raporundan](../data/analysis/arithmetic_python_report.md)
izleyebilirsiniz.

8/16/32 seçimi izin verilen uzunluğu artırır; başarı garantisi değildir.
İlk sekiz konum eski nöral kodlamayı korur. Sonraki konumlar, sıfırdan
başlayan konum için son konum kanalında `1/(konum-6)` değeriyle temsil edilir.
29 giriş kanalı ve mevcut öğrenilmiş model boyutu değişmez. Uzun görevlerde
bu kodlamanın başarısı henüz benchmark edilmedi. Daha karmaşık görev müfredatı
geliştirilmelidir; uzun kod yazmak tek başına daha başarılı olmak değildir.
