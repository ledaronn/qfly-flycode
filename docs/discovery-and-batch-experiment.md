# Keşif, öğrenmenin yerleşmesi ve 16 programlık güncelleme

## Mevcut yöntemdeki başarısızlıkların ayrımı

21 Eylül 2026'da mevcut kayıtlar incelendi. İncelenen dokuz standart increment
koşulunun hepsinde en az bir doğru program var. Ancak seed 11, 47 ve 59 doğru
programları düzenli üretmeyi öğrenmemiş: en iyi 100 programlık pencerelerinde
başarı sırasıyla yalnızca %1, %2 ve %9.

| Seed | İlk doğru program | Eğitimde toplam doğru / 3000 | En iyi son 100 oranı | Son 100 oranı | Son politika başarısı |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7 | 906 | 594 | %99 | %98 | %73 |
| 11 | 840 | 2 | %1 | %0 | %1 |
| 23 | 472 | 1412 | %100 | %96 | %98 |
| 31 | 196 | 1410 | %100 | %96 | %98 |
| 47 | 901 | 3 | %2 | %0 | %2 |
| 59 | 170 | 18 | %9 | %1 | %7 |
| 61 | 392 | 955 | %98 | %98 | %97 |
| 73 | 887 | 345 | %92 | %90 | %91 |
| 89 | 547 | 1222 | %100 | %99 | %99 |

“En iyi son 100”, eğitim boyunca kayan tam 100 episode'luk pencerelerin en
yüksek başarı oranıdır. Eğitim sırasında politika değişir. Son politika sütunu
ise eğitimden sonra sabit bir kopyadan örneklenen 100 programı ölçer.
Bu iki oran arasındaki fark tek başına unutmayı kanıtlamaz.

Analiz aracı, 100 episode'luk pencerede %80 eşiğini betimleyici bir ölçüt olarak
kullanır. Tek bir şanslı doğru örneği öğrenme olarak sınıflandırmaz. Seed 7
bu eşiğe ulaşmış ve son değerlendirmede altında kalmıştır; bu koşuldaki tek
güncellemenin etkisi ayrıca [kontrollü deneyde](policy-stability-experiment.md)
incelenmiştir. Diğer üç başarısız seed için aynı mekanizma varsayılmaz.

Baştan KL sınırı kullanan altı koşulun hepsi de doğru program keşfetmiş, fakat
hiçbiri %80 pencere eşiğine ulaşmamıştır. Bu da değişimi sınırlamanın, seyrek
başarıları pekiştirmeyi zorlaştırabileceği hipoteziyle uyumludur; tek başına
nedensel mekanizmayı belirlemez.

Kaynaklar: `stability-baseline` içindeki altı koşul ve `increment-validation`
içindeki seed 31, 47, 59. Bunlar aynı konfigürasyon, 3.000 eğitim episode'u ve
100 değerlendirme episode'u kullanır. [Tekrar üretilebilir analiz çıktısı](../data/runs/learning-trajectory-analysis.json)
ayrıca önceki iki KL varyantının kayıtlarını da içerir; varyantlar aynı seed'in
bağımsız tekrarları olarak sayılmamalıdır.

```powershell
.\.venv\Scripts\python.exe -m experiments.analyze_learning data/runs/stability-baseline data/runs/increment-validation data/runs/stability-candidate data/runs/stability-guarded --output data/runs/my-trajectory-analysis.json
```

## Batch deneyi: sabit tutulanlar ve değişenler

`configs/increment_batch.yaml`, standart increment ayarından yalnızca
`training.batch_size: 16` ile ayrılır. Bütün dokuz seed kullanılır; seed'ler
önceden incelenmiş olduğundan bu yeni seed'lerde bağımsız doğrulama değildir.

- Bir batch içinde politika ağırlıkları ve avantaj hesabındaki ödül ortalaması
  sabit tutulur. Her programın kendi ödülü kendi politika gradyanını çarpar.
- Program gradyanları ortalanır; norm sınırı bu ortalamaya bir kez uygulanır.
  Ayrı ayrı kırpılmış güncellemelerin ortalaması kullanılmaz.
- Öğrenme hızı `0.1` olarak kalır; batch boyutuyla çarpılmaz.
- Entropy warmup ilk 1.000 **program** sürer. `readout.updates` işlenen program
  sayısını tutar; fiziksel ağırlık güncellemesi sayısı raporda ayrıca vardır.
- Ödül ortalamasının EMA'sı batch sonunda, ödüllerin özgün sırasıyla program
  başına ilerletilir. Batch içindeki avantajlar bu değişimden etkilenmez.
- Son sekiz program da güncellenir: 3.000 programda **188 ağırlık güncellemesi**.
  Standart yöntemde aynı program bütçesinde 3.000 güncelleme vardır. Hesaplama
  veya güncelleme sayısının eşitlendiği bir deney değildir.
- Graph ağırlıkları sabit; KL sınırlaması kapalıdır. Desteklenmeyen kombinasyonlar
  sessizce değiştirilmez, reddedilir. Öğrenmeyen kontrollerde güncelleme yapılmaz.

Amaç, daha seyrek ve ortalanmış güncellemelerin bu sabit program bütçesinde
yararlı olup olmadığını sınamaktır. Sonuç yalnızca bu ayar için yorumlanmalı;
bütün batch yöntemleri için genellenmemelidir.

`train` çağrısı bitince son kısmi batch uygulanır. Checkpoint çağrılar arasında
kaydedilir; yarım batch gradyanları checkpoint'e yazılmaz. Kesintisiz eğitimle
birebir devam için çağrıları aynı batch sınırlarında bölmek gerekir. Testler
checkpoint devamını, warmup sınırını, son kısmi batch'i ve donmuş kontrolleri
doğrular. Yeni deney eski eğitim yolunu ve eski checkpoint biçimini değiştirmez.

```powershell
.\.venv\Scripts\python.exe -m experiments.benchmark_learning --config configs/increment_batch.yaml --stages 3 --seeds 7 11 23 31 47 59 61 73 89 --episodes 3000 --eval-episodes 100 --conditions original --output data/runs/my-batch16
.\.venv\Scripts\python.exe -m experiments.analyze_learning data/runs/my-batch16 --output data/runs/my-batch16-analysis.json
```

## Sonuç: bu batch ayarı başarısız

| Ölçüm | Mevcut yöntem | Batch 16 |
| --- | ---: | ---: |
| Dokuz seed'de ortalama son politika başarısı | %62,89 | %0,11 |
| En kötü seed | %1 | %0 |
| Eğitimde en az bir doğru program bulan seed | 9 / 9 | 9 / 9 |
| 100 programlık pencerede %80'e ulaşan seed | 6 / 9 | 0 / 9 |
| Program / seed | 3000 | 3000 |
| Ağırlık güncellemesi / seed | 3000 | 188 |

Batch koşulunda seed 23 son değerlendirmedeki 100 programdan birini doğru
üretti; kalan sekiz seed'in her birinde 0/100 başarı görüldü. Sıfır gözlem,
gerçek başarı olasılığının kesinlikle sıfır olduğu anlamına gelmez.

İlk doğru program batch koşullarının tamamında keşfedildi, fakat hiçbiri pencere
eşiğine ulaşmadı. Bu ayar, aynı program bütçesinde seyrek başarıların düzenli
üretime dönüşmesini sağlamadı. Güncelleme sayısı çok daha az olduğundan buradan
yalnızca varyans veya yalnızca adım büyüklüğü hakkında nedensel sonuç çıkarılamaz.
Öğrenme hızını sonuca bakarak yeniden ayarlayan ek tarama yapılmadı.

**Varsayılan `configs/increment.yaml` korunuyor.** Batch seçeneği deneysel olarak
kalıyor. Önceki %76,5 sonucu altı seed'e aitti; burada üç önceki doğrulama seed'i
de dahil edildiği için standart yöntem ortalaması %62,89. Bu iki ortalamanın
farkı bir kod gerilemesi değildir. Aynı seed'leri kullanan tablodaki iki sütun
birbiriyle karşılaştırılmalıdır.

Standart sonuçlar önceki tamamlanmış kayıtlardan yeniden kullanıldı. Dokuz
eşleşmenin konfigürasyonları (yalnız batch boyutu hariç), eğitim/değerlendirme
bütçeleri ve eğitim öncesi değerlendirmeleri eşitlik kontrolünden geçti. Yeni
dokuz checkpoint yeniden yüklendi; her birinde 3.000 episode ve 188 güncelleme
doğrulandı. `pytest -q`: **114 passed**.

[Eşleştirilmiş sonuçlar](../data/runs/increment-batch16/comparison.json),
[batch benchmark raporu](../data/runs/increment-batch16/report.json),
[batch keşif analizi](../data/runs/increment-batch16/trajectory-analysis.json).

Bir sonraki veri çalışması, kaynak bilgisi kayıtlı gerçek bir connectome alt
ağını sisteme bağlamak ve aynı kontrolleri üzerinde çalıştırmaktır. Mevcut
sentetik deneyler için öğrenme sorusu ise yalnızca ilk doğru programı bulmak
değil, bu seyrek başarıları güvenilir üretime dönüştürmektir.
