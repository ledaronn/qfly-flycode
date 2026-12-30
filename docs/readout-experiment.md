# Ödülle öğrenen çıktı katmanı — 20 Eylül 2026

Sabit çıktı ve identity görevlerinde, öğrenen çıktı katmanının eğitim sonrası
başarı oranı frozen ve uniform kontrollerin üzerine çıktı. Increment görevi bu
ayarlarla öğrenilemedi. Tam ölçümler [report.json](../data/runs/readout-benchmark-final/report.json)
içindedir; başarısız koşullar da rapora dahildir.

## Deney düzeni

- Stage 1, 2 ve 3; her görev için bağımsız eğitim.
- Seed'ler: `7`, `11`, `23`.
- Her koşul için 1.000 eğitim episode'u; öncesinde ve sonrasında 100 örneklemeli değerlendirme.
- Koşullar: öğrenen readout (`original`), öğrenme kapalı readout (`frozen`), uniform token seçimi.
- Toplam 27 koşu; her birinin JSONL kaydı, konfigürasyonu ve son checkpoint'i saklandı.
- Konfigürasyon: [readout.yaml](../configs/readout.yaml); 8 token bütçesi, 12 ms simülasyon penceresi.
- Tüm koşullarda aynı sözdizimi maskesi kullanıldı. Maske operand eksikliğini ve stack taşmasını önler; görevin doğru cevabını kullanmaz.

Sentetik LIF graph'ının bağlantı ağırlıkları sabittir. Yalnızca nöral spike
aktivitesinden token olasılığı üreten softmax katmanı öğrenir. Duyusal nöronlar
da readout girdileri arasındadır. Sonuç, biyolojik connectome'a özgü bir üstünlük
veya recurrent bağlantıların öğrendiği anlamına gelmez.

Değerlendirme, agent ve World kopyalarında yapılır. Öncesi/sonrası aynı ayrı
değerlendirme seed'ini kullanır; eğitim RNG'si ve ağırlıkları değişmez. Gizli testler
yalnızca raporlama içindir. Frozen ve uniform koşullarının öncesi/sonrası sonuçları
27 koşunun kontrol denetiminde birebir aynı kaldı.

## Sonuçlar

Yüzdeler üç seed'in ortalamasıdır. Başarı, yeniden örneklenen bir programın bütün
eğitim testlerini geçmesidir; eğitimde bir kere doğru program bulunması değildir.

| Görev | Readout önce | Readout sonra | Frozen sonra | Uniform sonra |
| --- | ---: | ---: | ---: | ---: |
| Sabit çıktı: 1 | %5,0 | **%97,7** | %5,0 | %4,3 |
| Identity: x | %8,0 | **%99,7** | %8,0 | %6,0 |
| Increment: x + 1 | %0,33 | **%0,0** | %0,33 | %0,33 |

Readout'ın eğitim sonrası seed sonuçları:

| Görev | Seed 7 | Seed 11 | Seed 23 | Gizli test doğruluğu ortalaması |
| --- | ---: | ---: | ---: | ---: |
| Sabit çıktı | %100 | %94 | %99 | %97,7 |
| Identity | %100 | %100 | %99 | %99,7 |
| Increment | %0 | %0 | %0 | %0 |

Greedy değerlendirmede sabit çıktı için üç seed de `CONST_1 OUTPUT STOP` üretti.
Identity için seed 7 ve 23 `INPUT OUTPUT STOP`, seed 11 ise
`INPUT OUTPUT INPUT OUTPUT STOP` üretti; üçü de gizli testleri geçti. Üç increment
koşulu da `CONST_1 OUTPUT STOP` çözümüne yakınsadı. Bu program eğitim testlerinden
birini geçerek kısmi ödül alabiliyor; bütün increment görevini çözmüyor.

Bu küçük, sabit görev kümesindeki üç seed sonucu genel program sentezi başarısını
göstermez. Stage 3'teki kısmi ödüllü çözümün baskınlaşması, sonraki curriculum/keşif
deneyinin somut problemidir. Bu koşuda otomatik stage geçişi ve görevler arasında
öğrenilmiş ağırlık aktarımı kullanılmadı.

## Tekrar çalıştırma

```powershell
.\.venv\Scripts\python.exe -m experiments.benchmark_learning --episodes 1000 --eval-episodes 100 --seeds 7 11 23 --stages 1 2 3 --output data/runs/readout-reproduction
```

Hedef klasör yeni olmalıdır. `report.json` tüm seed sonuçlarını ve koşul bazlı
ortalama, standart sapma, minimum ve maksimum değerleri içerir. Ara koşuların
sonuçları ana raporla birleştirilmedi.

Kod doğrulaması: `python -m pytest -q` → **60 passed**. Ek testler seçilen eylemin
ödülle güçlenmesini/cezayla zayıflamasını, sayısal türevle policy ve entropy
gradyanlarını, nöral aktivitenin karara etkisini, maske eşitliğini, değerlendirme
izolasyonunu ve checkpoint'ten aynı kredi/RNG durumuyla devamı kapsar.
