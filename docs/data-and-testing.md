# Veri ve test durumu — 21 Eylül 2026

**Güncelleme (21 Eylül 2026, akşam):** MaleCNS v1.0 ham tabloları indirildi,
doğrulandı ve `data/processed/malecns-v1.0-traced/` arşivine işlendi; ayrıntılar
[connectome pipeline belgesinde](connectome-pipeline.md). Aşağıdaki bölümler
yazıldığı andaki durumu anlatır ve **hâlâ geçerlidir**: bütün mevcut benchmark
raporlarında kaynak `synthetic_demo`; gerçek arşiv üzerinde henüz eğitim yok.
`configs/default.yaml` içindeki `MaleCNS` / `1.0` alanları yalnızca metadata;
gerçek veri yalnızca açık bir `--subgraph` config'iyle simülasyona girer.
`data/runs` altındaki `.npz` dosyaları deney checkpoint'leri; beyin verisi değiller.

## Şu anda ne çalışıyor?

`configs/increment.yaml` ile dünya gözlemi 27 sayıdan oluşur. İşaretli kodlama bunu
54 giriş nöronuna dönüştürür; sekiz çıktı nöronu FlyLang token'larına karşılık
gelir. Varsayılan graph, her girişten her çıktıya bağlantı kurar: **62 nöron,
432 bağlantı**. Bu boyutlar bu konfigürasyona aittir; token bütçesi değişirse
gözlem ve ağ boyutu değişebilir.

Gözlem → LIF simülasyonu → normalize spike sayıları → softmax çıktı katmanı →
program token'ı → sınırlı VM → ödül döngüsü çalışır. Increment deneylerinde
`plasticity.learning_rate: 0.0`: graph ağırlıkları sabittir. Öğrenen softmax
katmanı, ödül tabanlı klasik politika gradyanı kullanır. Bu, biyolojik öğrenmenin
doğrulandığı anlamına gelmez. Çıktı katmanı giriş nöronlarının aktivitelerini de
görür; başarı tek başına bağlantı topolojisinin faydasını kanıtlamaz.

## Nasıl test ediyoruz?

1. **Kod doğruluğu:** CSV satır doğrulama, LIF spike ve sinaptik gecikme, VM
   komutları ve limitleri, ödül hesapları, gradyanlar, RNG tekrarlanabilirliği,
   checkpoint devamı ve değerlendirme sırasında eğitim durumunun korunması.
   Bazı entegrasyon testlerinde doğru programı üreten devre elle kurulur; bunlar
   öğrenme başarısını değil, bileşenlerin birlikte çalışmasını sınar.
2. **Öğrenme:** Ajan sıfırdan token dizileri üretir. Her üretilen program eğitim
   girdilerinde çalıştırılır. Increment için doğru hedef `x + 1`'dir; örneğin
   `INPUT CONST_1 ADD OUTPUT STOP`. Bir programın tam başarılı sayılması için
   bütün eğitim testlerini geçmesi gerekir.
3. **Son politika:** Eğitimin sonunda ağırlıkları değiştirmeyen bir kopyadan 100
   yeni program örneklenir. En iyi programı seçmek yerine, bu 100 programın
   başarı oranı ölçülür. Ayrı RNG kullanılır. Greedy program ayrıca raporlanır.
4. **Ayrılmış girdiler:** Üretilen programlar ödüle katılmayan beş girdide de
   değerlendirilir. Bunlar aynı aritmetik görevin farklı sayılarıdır; yeni
   görevler veya genel programlama yeteneği için bir test değildir.
5. **Kontroller:** Birden çok seed, öğrenmeyen politika ve rastgele token
   politikası karşılaştırılır. Graph etkisini ölçmek için original/shuffled/random
   kontrolleri de mevcuttur; biyolojik topoloji iddiası için bunları gerçek
   veri üzerinde, aynı eşlemeler ve bütçeyle çalıştırmak gerekir.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m experiments.benchmark_learning --config configs/increment.yaml --stages 3 --seeds 7 11 23 --episodes 3000 --eval-episodes 100 --conditions original frozen uniform --output data/runs/my-increment-check
```

Çıktı klasörü yeni olmalıdır. `report.json` son politika ölçümlerini,
`metrics.jsonl` eğitim boyunca her programı, `last.npz` devam edilebilir durumu
tutar. Yeşil testler aritmetiğin öğrenildiğinin veya biyolojik modelin doğru
olduğunun kanıtı değildir; bunlar ayrı deney sorularıdır.

## Gerçek veriye geçmek için eksikler

Resmî kaynaktan belirli bir sürümün verisini edinmek, kaynak/sürüm/lisans ve dosya
özetini kaydetmek, bağlantıları `src,dst,weight,sign` formatına dönüştürmek ve
girdi/çıktı nöron eşlemelerini açıkça tanımlamak gerekiyor. Ağırlık ölçeği ve
uyarıcı/baskılayıcı işaretlerin nasıl belirlendiği belgelenmeli. CSV yükleyicisinin
bir dosyayı kabul etmesi, dosyanın biyolojik kaynağını doğrulamaz.

Önce küçük ve kaynak bilgisi korunmuş bir alt ağla boyut, kimlik, bağlantı ve
aktivite kontrolleri yapılmalı; ardından aynı aritmetik ve baseline protokolü
uygulanmalı. Gerçek connectome yüklemek de kendi başına bütün sinek beynini veya
biyolojik dinamiklerini emüle etmek anlamına gelmez.
