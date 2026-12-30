# Çıktı voltajı ve LIF sinaptik kazanç kalibrasyon taraması

Salt-okunur tanısal tarama: ağırlık/connectome güncellenmedi. 3 seed (`1701, 1702, 1703`), konum başına 240 ayrık heldout örnek, `relative_v2`, 36 ms yerleşme + 12 ms karar penceresi, temel sinaptik kazanç `scale=30.0`.

## Kararlılık ve aktif nöron sayıları (konum 0, seed 1701)

| Kazanç | Kararlı | Ort. spike/pencere | Aktif çıktı (/128) | Değişen çıktı voltajı (/128) | Aktif iç (/9408) | Değişen iç voltajı (/9408) |
|---|---:|---:|---:|---:|---:|---:|
| `1x` | True | 259.9 | 8 | 71 | 215 | 1588 |
| `2x` | False | 1603.6 | 69 | 124 | 1342 | 3788 |
| `4x` | False | 7274.7 | 88 | 125 | 3337 | 6054 |
| `8x` | False | 15310.9 | 98 | 94 | 5081 | 5915 |

## Heldout görev ayrımı doğruluğu — Konum 0 / Konum 1 / Konum 2 (3 seed toplamı, /240)

| Kazanç | `smooth_8` | `output_128_spike` | `output_8_voltage` | `output_128_voltage` | `internal_spike_var_128` | `internal_spike_f_128` | `internal_voltage_var_128` | `internal_voltage_f_128` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 46.2% / 32.5% / 33.8% | 35.8% / 34.6% / 32.1% | 58.3% / 60.0% / 52.9% | 74.2% / 83.3% / 77.1% | 43.8% / 48.3% / 39.2% | 59.6% / 65.8% / 52.5% | 52.1% / 53.3% / 53.8% | 85.4% / 91.2% / 95.0% |
| `2x` | 32.9% / 30.4% / 23.3% | 42.5% / 32.5% / 33.8% | 32.1% / 30.0% / 28.7% | 51.2% / 50.8% / 57.9% | 31.2% / 33.3% / 35.0% | 76.2% / 74.2% / 67.5% | 56.7% / 51.7% / 60.0% | 94.6% / 93.3% / 97.9% |
| `4x` | 27.9% / 31.7% / 30.4% | 26.7% / 32.9% / 30.4% | 28.7% / 27.5% / 32.5% | 40.0% / 31.2% / 35.0% | 34.6% / 30.0% / 25.0% | 82.5% / 82.5% / 72.9% | 43.3% / 44.2% / 42.9% | 97.1% / 96.2% / 98.8% |
| `8x` | 31.2% / 32.9% / 27.1% | 34.6% / 27.1% / 32.5% | 30.4% / 29.6% / 29.6% | 39.6% / 35.4% / 37.5% | 52.5% / 51.2% / 40.0% | 71.7% / 65.4% / 62.5% | 53.3% / 50.0% / 45.8% | 78.8% / 81.2% / 84.2% |

## Yorumlama ve denetim

- `output_8_voltage` ve `output_128_voltage` mevcut 128 çıktı nöronunun kendi eşik altı membran potansiyelini ölçer; yeni nöron veya duyusal kestirme eklenmez.
- `*_var_*` seçimi tamamen etiketsizdir; `*_f_*` seçimi yalnız eğitim etiketli tanısal üst sınırdır.
- Bu tanısal kalibrasyon kod üretim başarısı değildir; aktör eğitilmedi ve ana canlı model (200 bölüm / 200 güncelleme) değiştirilmedi.

Ham kayıt: `data/runs/gain-voltage-probe/report.json`; özet: `data/analysis/gain_voltage_probe_summary.json`.
