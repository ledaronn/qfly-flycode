# Politika güncelleme sınırı — 21 Eylül 2026

Tam eğitim deneyinde iyileşme doğrulanmadı: altı seed'de mevcut yöntem **%76,5**,
baştan sınırlama **%0,3**, ödüle bağlı sınırlama **%71,7** başarı verdi.
Bu nedenle mevcut `increment.yaml` korundu; yeni seçenekler deneysel kaldı.

Bir başarısız episode'un büyük ağırlık güncellemesi, iyi çalışan politikanın
başarısını azaltabiliyor. Aynı episode'un kontrollü tekrarında normal güncelleme
değerlendirme başarısını **%88'den %73'e** düşürdü; değişim sınırı uygulandığında
**%88 korundu**. Bu tek örnek, baştan sona eğitimin daha iyi olacağını göstermez.

## Kontrollü tek güncelleme

Eski increment konfigürasyonu seed 7 ile 2.999 episode çalıştırıldı. Aynı ağ,
readout, hareketli ödül ortalaması ve RNG durumundan iki kopya oluşturuldu.
İki kopya aynı `CONST_1 CONST_1 ADD OUTPUT STOP` programını üretti ve aynı
`0.205714...` ödülü aldı. Fark yalnızca son ağırlık güncellemesinin boyutuydu.

| Ölçüm | Normal güncelleme | Sınırlı güncelleme |
| --- | ---: | ---: |
| Güncelleme öncesi tam başarı | %88 | %88 |
| Güncelleme sonrası tam başarı | %73 | %88 |
| Ağırlık adımının normu | 0,45336 | 0,11334 |
| Adım çarpanı | 1 | 0,25 |
| Ziyaret edilen durumlarda en büyük KL | Ölçülmedi | 0,00376 |

Öncesi/sonrası değerlendirmeleri eğitim durumunu değiştirmeyen kopyalarda, aynı
ayrı RNG seed'iyle ve 100 episode ile yapıldı. Deney bilinen bir düşüş olayını
seçerek inceler; rastgele seçilmiş bütün güncellemeler üzerinde ortalama etki
ölçümü değildir. [Ham kayıt ve checkpoint'ler](../data/runs/policy-update-probe/report.json).

## Uygulama ve sınırları

`max_policy_kl: 0.01`, episode'da seçilen eylemler sırasında nöral özellikleri,
eylem maskelerini ve eski token olasılıklarını kaydeder. Önerilen güncellemeden
sonra her kayıtlı durumda `KL(eski || yeni)` hesaplanır. Herhangi biri sınırı
aşarsa adım yarıya indirilir. En fazla 21 aday denendikten sonra hâlâ uygun
adım yoksa ağırlık güncellemesi atlanır. Mevcut gradyan norm sınırı da korunur.

Sınır hem olumlu hem olumsuz ödüllü güncellemelere uygulanır; iyi programları
öğrenme hızını da azaltabilir. Yalnızca ziyaret edilmiş nöral durumları kapsar.
Gelecekteki program başarıları veya ziyaret edilmemiş durumlar için garanti
vermez. Aynı KL sınırı, her durumda aynı başarı değişimi anlamına gelmez.

Koşullu sürümde `policy_kl_min_baseline: 0.8`, kontrolü yalnızca güncelleme
öncesindeki hareketli ödül ortalaması en az `0.8` iken etkinleştirir. Ortalama
yeniden düşerse kontrol kapanır. Bu ortalama görev başarısının doğrudan ölçümü
değildir; yalnızca eğitim ödüllerinden türetilir. Gizli testler kullanılmaz.

V3 checkpoint'ler, episode ortasında bile bu kayıtlı durumları korur; koşullu
kontrol mevcut ödül ortalamasından yeniden hesaplanır. V1 spike ve V2 sınırsız
readout checkpoint'leri okunabilir. Eski konfigürasyonlarda sınır varsayılan
olarak kapalıdır.

## Tam eğitim protokolü

Üç koşul, aynı 3.000 eğitim ve öncesi/sonrası 100 değerlendirme episode'u ile
karşılaştırılır:

- Eski increment yöntemi: `configs/increment.yaml`.
- Baştan sınırlama: `configs/increment_bounded.yaml`.
- Yüksek ödülde sınırlama: `configs/increment_guarded.yaml`.

Seed'ler `7, 11, 23, 61, 73, 89`; `61, 73, 89` önceki deneylerde kullanılmamıştı.
Koşullu seçenek, baştan sınırlamanın seed 7'deki zayıf ilk sonucu görüldükten sonra
eklendi. Eşik yeni seed sonuçlarıyla ayarlanmadı. Bu altı seed aynı zamanda
örneklem büyüklüğüdür; genel bir seed-bağımsızlık iddiası için yeterli değildir.

Sentetik graph, nöral simülasyon, token bütçesi, maske ve ödül tanımı aynıdır.
Connectome ağırlıkları sabittir; yalnızca çıktı katmanı öğrenir. Aynı seed'in
koşulları aynı başlangıç ağırlıklarına ve RNG durumuna sahiptir. Güncellemeler
farklılaştıktan sonra örneklenen programların aynı kalması beklenmez.

## Tam eğitim sonuçları

| Seed | Mevcut yöntem | Baştan sınırlama | Ödüle bağlı sınırlama |
| --- | ---: | ---: | ---: |
| 7 | %73 | %2 | %85 |
| 11 | %1 | %0 | %1 |
| 23 | %98 | %0 | %88 |
| 61 | %97 | %0 | %87 |
| 73 | %91 | %0 | %83 |
| 89 | %99 | %0 | %86 |
| Ortalama | **%76,5** | **%0,3** | **%71,7** |
| Gizli test doğruluğu ortalaması | %77,1 | %3,9 | %72,3 |

Ödüle bağlı sınırlama seed 7'yi iyileştirdi, fakat dört başarılı seed'de sonucu
düşürdü; başarısız seed 11'i çözmedi. Bu örneklemde ortalamanın düşmesi, seed
duyarlılığının çözüldüğü şeklinde yorumlanamaz. Baştan sınırlama öğrenmeyi ciddi
biçimde yavaşlattı. Tek güncellemedeki korumadan genel bir eğitim kazanımı
çıkarılmaması gerektiği görüldü.

Bu deneyin `%76,5` mevcut yöntem ortalaması, önceki rapordaki `%57,3` ile bir
iyileşme karşılaştırması değildir: seed kümeleri farklıdır. Buradaki üç sütun
aynı altı seed ve aynı bütçeyi kullanır; karşılaştırma bu sütunlar arasındadır.

Ham sonuçlar: [mevcut yöntem](../data/runs/stability-baseline/report.json),
[baştan sınırlama](../data/runs/stability-candidate/report.json),
[ödüle bağlı sınırlama](../data/runs/stability-guarded/report.json).

## Tekrar çalıştırma

```powershell
.\.venv\Scripts\python.exe -m experiments.probe_update --output data/runs/probe-reproduction
.\.venv\Scripts\python.exe -m experiments.benchmark_learning --config configs/increment.yaml --stages 3 --seeds 7 11 23 61 73 89 --episodes 3000 --eval-episodes 100 --conditions original --output data/runs/stability-baseline-reproduction
.\.venv\Scripts\python.exe -m experiments.benchmark_learning --config configs/increment_bounded.yaml --stages 3 --seeds 7 11 23 61 73 89 --episodes 3000 --eval-episodes 100 --conditions original --output data/runs/stability-candidate-reproduction
.\.venv\Scripts\python.exe -m experiments.benchmark_learning --config configs/increment_guarded.yaml --stages 3 --seeds 7 11 23 61 73 89 --episodes 3000 --eval-episodes 100 --conditions original --output data/runs/stability-guarded-reproduction
```

Hedef klasörler yeni olmalıdır. Telemetri `update_scale`, `weight_step_norm`,
`policy_constraint_active` ve sınır uygulandığında `max_policy_kl` alanlarını
taşır. Son alan bütün politikanın KL'si değil, kayıtlı durumlardaki maksimumdur.

Kod doğrulaması: `python -m pytest -q` → **100 passed**. Testler hem olumlu hem
olumsuz ödülde bütün kayıtlı durumların sınırda kalmasını, geniş sınırla eski
güncellemenin korunmasını, eşik geçişlerini, pending episode/checkpoint devamını,
eski checkpoint uyumluluğunu, reddedilen adımın ağırlıkları korumasını ve bozuk
geçmişin atomik reddini kapsar.
