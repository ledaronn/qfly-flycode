# 10.000 nöronluk MaleCNS alt ağında görev sinyali taraması

Salt-okunur tanısal tarama: ağırlık/connectome güncellenmedi. 3 seed (`1701, 1702, 1703`), her seedde 20 eğitim + 20 ayrık heldout blok (`240` heldout örnek/konum), `relative_v2`, 36 ms yerleşme + 12 ms karar penceresi. Bütün nöron seçimi ve ölçekleme yalnız eğitim ayrımında yapıldı.

## Aktif nöron sayıları (konum 0, seed 1701)

- Girdi nöronları (464): **132** ateşledi
- Çıktı nöronları (128): **8** ateşledi
- İç ara nöronlar (9.408, girdi/çıktı hariç): **215** ateşledi, **215** değişen spike oranlı, **1588** değişen membran voltajlı

## Heldout görev ayrımı doğruluğu (3 seed toplamı, /240)

| Temsil | Konum 0 | Konum 1 | Konum 2 |
|---|---:|---:|---:|
| `zero` | 60/240 (25.0%) | 60/240 (25.0%) | 60/240 (25.0%) |
| `smooth_8` | 111/240 (46.2%) | 78/240 (32.5%) | 81/240 (33.8%) |
| `output_128` | 86/240 (35.8%) | 83/240 (34.6%) | 77/240 (32.1%) |
| `input_464` | 190/240 (79.2%) | 189/240 (78.8%) | 204/240 (85.0%) |
| `internal_spike_var_8` | 62/240 (25.8%) | 69/240 (28.7%) | 73/240 (30.4%) |
| `internal_spike_f_8` | 107/240 (44.6%) | 142/240 (59.2%) | 133/240 (55.4%) |
| `internal_voltage_var_8` | 100/240 (41.7%) | 105/240 (43.8%) | 93/240 (38.8%) |
| `internal_voltage_f_8` | 205/240 (85.4%) | 222/240 (92.5%) | 217/240 (90.4%) |
| `internal_spike_var_32` | 68/240 (28.3%) | 63/240 (26.2%) | 82/240 (34.2%) |
| `internal_spike_f_32` | 138/240 (57.5%) | 160/240 (66.7%) | 135/240 (56.2%) |
| `internal_voltage_var_32` | 90/240 (37.5%) | 90/240 (37.5%) | 94/240 (39.2%) |
| `internal_voltage_f_32` | 209/240 (87.1%) | 224/240 (93.3%) | 212/240 (88.3%) |
| `internal_spike_var_64` | 85/240 (35.4%) | 89/240 (37.1%) | 86/240 (35.8%) |
| `internal_spike_f_64` | 129/240 (53.8%) | 145/240 (60.4%) | 126/240 (52.5%) |
| `internal_voltage_var_64` | 100/240 (41.7%) | 85/240 (35.4%) | 104/240 (43.3%) |
| `internal_voltage_f_64` | 195/240 (81.2%) | 225/240 (93.8%) | 220/240 (91.7%) |
| `internal_spike_var_128` | 105/240 (43.8%) | 116/240 (48.3%) | 94/240 (39.2%) |
| `internal_spike_f_128` | 143/240 (59.6%) | 158/240 (65.8%) | 126/240 (52.5%) |
| `internal_voltage_var_128` | 125/240 (52.1%) | 128/240 (53.3%) | 129/240 (53.8%) |
| `internal_voltage_f_128` | 205/240 (85.4%) | 219/240 (91.2%) | 228/240 (95.0%) |

## Yorumlama ve denetim

- `internal_*` özellikleri 464 girdi ve 128 çıktı nöronunun tamamını dışlar; duyusal kestirme yoktur.
- `*_var_*` seçimi tamamen **etiketsizdir** (yalnız eğitim ayrımındaki varyansa göre seçilir). `*_f_*` seçimi yalnız eğitim etiketli tanısal üst sınırdır, aktör eğitiminde kullanılmaz.
- `input_464` girdi kodlamasının üst sınır kontrolüdür; `zero` şans düzeyi (%25) kontrolüdür.
- Bu tanısal doğruluk kod üretim başarısı değildir; aktör eğitilmedi ve ana canlı model (200 bölüm / 200 güncelleme) değiştirilmedi.

Ham kayıt: `data/runs/connectome-signal-probe/report.json`; özet: `data/analysis/connectome_signal_probe_summary.json`.
