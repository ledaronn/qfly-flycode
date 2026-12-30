# Connectome ağırlık kalibrasyonu

Eğitim yapılmadı. 162 graph/policy/model/scale kombinasyonu, her biri üç girdi seviyesi.
Ön elemeden geçen: 6. 120 pencere stabilite testi: True.
Pilot eğitim kapısı: **True**.

İncelenen aday: `{'candidate': 'random_connected', 'policy': 'conservative', 'transform': 'log', 'scale': 30.0}`.
Ham sinaps sayıları korunur; efektif ağırlık scale × linear/sqrt/log1p dönüşümüdür.
İşaret politikaları biyolojik gerçek değil, modelleme varsayımlarıdır.

| Girdi | Ateşleyen oranı | Ortalama Hz | Medyan Hz | Sessiz oranı | Saturated oranı | Girdi dışı ateşleme | Aktif çıktı | V min | Uyaran sonrası |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| low | 0.0074 | 0.324 | 0.000 | 0.9926 | 0.0000 | 0.0034 | 0 | -88.38 | 0.000 |
| medium | 0.0317 | 2.112 | 0.000 | 0.9683 | 0.0003 | 0.0250 | 4 | -130.36 | 3.800 |
| high | 0.0381 | 3.266 | 0.000 | 0.9619 | 0.0010 | 0.0317 | 6 | -136.59 | 16.800 |

Tekrarlanabilirlik: True; farklı girdi popülasyonlarının çıktı farkı (L2): 5.8926.
Tüm tarama ölçümleri, spike zaman serileri, değişkenlik ve kontrol koşulları JSON dosyasındadır.
Rastgele/sabit aktivite kontrolleri gerçek spike oranlarıyla eşleştirilmiş değildir; ilk mimari kontrollerdir.