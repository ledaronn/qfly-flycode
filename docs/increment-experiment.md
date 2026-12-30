# Increment: ödül ve keşif deneyi — 20–21 Eylül 2026

Increment öğrenimi artık bazı seed'lerde görülüyor; sonuç henüz tutarlı değil.
Ayar seçiminde kullanılmamış üç seed'de eğitim sonrası tam görev başarısı
ortalama **%35,7** oldu. Tek tek sonuçlar **%98, %2 ve %7**; bu geniş aralık
yalnızca ortalamanın raporlanmasının neden yetersiz olduğunu gösteriyor.

## Değişiklik

Eski ödül, increment için sabit `1` çıktısına `0.32`, her girdide hedefe bir
uzaklıkta kalan identity programına `0.15` veriyordu. Bu, tek testte doğru olan
kısa programa güçlü bir avantaj sağlıyordu.

[Yeni konfigürasyon](../configs/increment.yaml) şu ödülü kullanır:

```text
0.05 * temiz_sonlanma
+ 0.10 * bütün_testlerde_çıktı
+ 0.15 * mean(1 / (1 + abs(output - target)))
+ 0.70 * bütün_testlerin_geçmesi
```

Yakınlık ortalamasında geçersiz/çıktısız testlerin katkısı sıfırdır. Timeout ve
program üretim sınırı cezaları korunur. Eski `per_test_fraction` bileşeni bu
konfigürasyonda sıfırdır. Sabit `1` yaklaşık `0.2061`, identity `0.225`, doğru
increment programı `1.0` alır. Tam başarı metriğinin tanımı değiştirilmedi.

Readout ilk 1.000 güncellemede `0.10`, sonra `0.03` entropy bonusu kullanır.
Güncelleme sayısı checkpoint'te bulunduğu için keşif geçişi yüklemeden sonra
kaldığı yerden sürer. Telemetri etkin katsayıyı kaydeder. Bu, curriculum stage
geçişi değildir; görev bütün koşu boyunca increment'tir.

## Protokol ve ayar seçimi

- Geliştirme seed'leri: `7, 11, 23`. Bunlar pilotlarda da kullanıldı.
- Ek doğrulama seed'leri: `31, 47, 59`. Son ayarlar sabitlendikten sonra çalıştırıldı.
- Her koşulda sıfırdan başlayan readout, 3.000 eğitim episode'u ve öncesi/sonrası 100 değerlendirme episode'u.
- Aynı sentetik graph boyutu, 8 token sınırı, 12 ms simülasyon penceresi ve sözdizimi maskesi.
- Connectome bağlantıları sabit; öğrenen bileşen nöral aktivite üzerindeki geleneksel softmax çıktı katmanı.
- Gizli testler ödüle veya ayar seçimine girmedi. Değerlendirme eğitim ağırlıkları/RNG'sini değiştirmeyen kopyalarda yapıldı.

Pilotlarda yüksek yakınlık ödülü identity çözümüne takılmaya yol açtı; yalnızca
öğrenme hızını düşürmek de yeterli olmadı. Son aday, küçük yakınlık ödülü, ayrı
tam başarı ödülü ve başlangıç keşif dönemi birlikte kullanılarak seçildi.
[Pilot kaydı](../data/runs/increment-pilot/README.md), başarısız denemeleri ve
kullanılan ayarları da listeler. Ek doğrulama sonuçları görüldükten sonra aday
ayarları değiştirilmedi.

## Eşit bütçeli karşılaştırma

Seed `7, 11, 23` için her koşul 3.000 episode çalıştırıldı. Yüzdeler eğitim
sonrası ayrı değerlendirmelerin üç seed üzerindeki ortalamasıdır.

| Koşul | Tam görev başarısı | Gizli test doğruluğu |
| --- | ---: | ---: |
| Eski yöntem (`baseline`) | %0 | %0,07 |
| Yalnız ödül değişikliği (`shaping_only`) | %0 | %0,13 |
| Yalnız keşif değişikliği (`optimizer_only`) | %33,3 | %33,8 |
| Birleşik yöntem (`combined`) | **%57,3** | **%58,5** |
| Frozen kontrol | %0,33 | %1,87 |
| Uniform kontrol | %0,33 | %1,33 |

Birleşik yöntemin seed bazında başarıları `%73, %1, %98`; yalnız keşif
değişikliğinin başarıları `%3, %0, %97` oldu. Bu örneklemde ödül değişikliği
tek başına yeterli değildi; keşif değişikliği de kazanımın önemli bir kısmını
sağladı. Birleşik yöntemin katkısı yalnızca ödül bileşenine atfedilemez.

Seed 7'nin son 100 eğitim episode'unda başarı `%98` iken ayrı değerlendirmede
`%73` oldu. Son eğitim episode'u başarısızdı (`reward ≈ 0.2057`,
`advantage ≈ -0.794`); eğitim penceresi ile son politikanın değerlendirmesi
aynı ölçüm değildir. Bu gözlem tek başına düşüşün nedenini kanıtlamaz, ancak
yalnız eğitim eğrisinin raporlanmamasının önemini gösterir.

Koşunun kesintiye uğrayan son dört koşulu 21 Eylül'de aynı ayarlar ve seed'lerle
baştan çalıştırıldı. Tamamlanmış 14 koşul korunarak toplam 18 koşul birleştirildi.
Yarım uniform kaydı `metrics.interrupted.jsonl` olarak saklandı ve rapora
katılmadı. Her koşulun 3.000 ayrı episode kaydı, checkpoint'i ve kontrol
koşullarının değişmeyen öncesi/sonrası sonuçları doğrulandı.

## Ayar seçiminde kullanılmamış seed'ler

| Seed | Eğitim öncesi başarı | Eğitim sonrası başarı | Gizli test doğruluğu | Greedy program doğru mu? |
| --- | ---: | ---: | ---: | --- |
| 31 | %1 | %98 | %98 | Evet |
| 47 | %0 | %2 | %4,2 | Hayır |
| 59 | %0 | %7 | %7,4 | Evet |
| Ortalama | %0,33 | **%35,7** | **%36,5** | — |

Seed 31, `CONST_1 INPUT ADD OUTPUT STOP` üretti. Seed 47 identity'de kaldı.
Seed 59'un greedy programı `INPUT OUTPUT INPUT CONST_1 ADD OUTPUT STOP` doğru
olsa da örneklemeli politikanın başarı oranı yalnızca %7 idi. Greedy bir doğru
program bulunması, politikanın tekrar tekrar başarılı program ürettiğini göstermez.

Başarı burada bütün eğitim testlerini geçen program oranıdır. Gizli test
doğruluğu, aynı programların ayrı test girdilerindeki ortalama doğruluğudur;
kısmi doğru çıktılar nedeniyle iki metrik farklı olabilir. Üç seed ve seed başına
100 değerlendirme küçük bir ölçümdür; genel program sentezi veya biyolojik
connectome üstünlüğü iddiası taşımaz.

Ek seed grubunda eski yöntem yeniden çalıştırılmadı; bu grup adayın yeni
seed'lerdeki davranışını ölçer, ayrıca eşleştirilmiş bir kontrol karşılaştırması
değildir. Seed duyarlılığı ve başarısızlıklar sürmektedir.

## Dosyalar ve tekrar çalıştırma

- [Eşit bütçeli karşılaştırma](../data/runs/increment-comparison/comparison.json)
- [Ek seed doğrulaması](../data/runs/increment-validation/report.json)
- Her koşulun alt klasöründe `metrics.jsonl`, `summary.json`, `config.yaml` ve `last.npz`.

```powershell
.\.venv\Scripts\python.exe -m experiments.compare_increment --episodes 3000 --eval-episodes 100 --output data/runs/increment-reproduction
.\.venv\Scripts\python.exe -m experiments.benchmark_learning --config configs/increment.yaml --stages 3 --seeds 31 47 59 --episodes 3000 --eval-episodes 100 --conditions original --output data/runs/increment-validation-reproduction
```

Hedef klasörler yeni olmalıdır. Eski 1.000-episode raporuyla farklı bütçelerin
sonuçları karıştırılmadı; eski yöntem bu karşılaştırmada da 3.000 episode çalışır.
Varsayılan `readout.yaml` ve `default.yaml` davranışları korunmuştur.

Kod doğrulaması: `python -m pytest -q` → **86 passed**. Yeni testler yakınlık/tam
başarı ayrımını, gizli testlerin ödüle girmemesini, aşırı büyük tamsayı hedeflerini,
keşif geçişini, bu geçiş boyunca checkpoint devamlılığını ve karşılaştırma
koşullarının eşit tutulmasını kapsar. Raporlama, eksik/tekrarlanan koşulları ve
uyuşmayan eğitim/değerlendirme bütçelerini reddeder.
