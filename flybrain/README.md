# MaleCNS v1.0 — kaynak veri

Kullanıcının istediği ham veri konumu: `flybrain/malecns-v1.0/`.
Dosyalar yeniden indirilmeden, doğrulanmış mevcut konumlarından taşındı.
`data/raw/malecns-v1.0` Windows junction'ı aynı klasöre yönelir; eski pipeline
komutları çalışmaya devam eder. Bu ikinci bir veri kopyası değildir.

- [Kullanıcının paylaştığı Google duyurusunun aslı](https://blog.google/innovation-and-ai/technology/research/male-fruit-fly-brain-map/)
- [Resmî MaleCNS indirme sayfası](https://male-cns.janelia.org/download/)
- Sürüm: MaleCNS v1.0; dosya nesillerini sabitleyen manifest ve yayıncı CRC32C
  doğrulamasına ek SHA-256 değerleri `malecns-v1.0/manifest.json` içinde.
- Kaynak/atıf: FlyEM (HHMI Janelia), University of Cambridge, MRC Laboratory of
  Molecular Biology, Google Research. Lisans: CC-BY 4.0.

Üç dosya nöron açıklamalarını, nörotransmitter tahminlerini ve bağlantıların
sinaps sayılarını içerir. Ham EM görüntüleri veya bütün 3B nöron morfolojileri
bu indirmeye dahil değildir. Bağlantı sayıları tek başına elektriksel nöron
dinamiklerini veya öğrenme kurallarını belirlemez.
