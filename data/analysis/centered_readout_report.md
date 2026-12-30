# Merkezlenmiş (sıfır-ortalamalı) nöral readout eğitimi karşılaştırması

Üç seed, aynı 200 güncellemeli başlangıç politikası (`include_bias=True`, `freeze_bias=True`), 128 eğitim/seed; toplam 768 eğitim ve 1344 değerlendirme (explore T=2 ve greedy argmax; live/zero/wrong kontrolleri). Merkez vektörü $\mu$ yalnız eğitim ayrımında 32 etiketsiz ön bölümde (122 karar adımı) ölçüldü ve $W_\text{init}\mu$ sabit bias'a katlanarak başlangıç politikası birebir korundu.

## Eğitim öncesi ve eğitim içi

| Yöntem / aşama | identity | artırma | azaltma | iki kat |
|---|---:|---:|---:|---:|
| uncentered / before-explore | 4/12 | 0/12 | 0/12 | 0/12 |
| uncentered / before-greedy | 6/12 | 0/12 | 0/12 | 0/12 |
| uncentered / training | 36/96 | 2/96 | 1/96 | 1/96 |
| centered / before-explore | 4/12 | 0/12 | 0/12 | 0/12 |
| centered / before-greedy | 6/12 | 0/12 | 0/12 | 0/12 |
| centered / training | 34/96 | 1/96 | 1/96 | 1/96 |

## Eğitim sonrası (heldout gizli testler)

| Yöntem / seçim / kontrol | identity | artırma | azaltma | iki kat | sabit çıktı | yeni görevde identity |
|---|---:|---:|---:|---:|---:|---:|
| uncentered / explore / live | 7/24 | 0/24 | 0/24 | 1/24 | 55/96 | 25/72 |
| uncentered / explore / zero | 5/24 | 1/24 | 0/24 | 0/24 | 60/96 | 18/72 |
| uncentered / explore / wrong | 9/24 | 0/24 | 0/24 | 1/24 | 52/96 | 26/72 |
| uncentered / greedy / live | 22/24 | 0/24 | 0/24 | 0/24 | 15/96 | 59/72 |
| uncentered / greedy / zero | 0/24 | 0/24 | 0/24 | 0/24 | 96/96 | 0/72 |
| uncentered / greedy / wrong | 22/24 | 0/24 | 0/24 | 0/24 | 10/96 | 64/72 |
| centered / explore / live | 8/24 | 0/24 | 0/24 | 1/24 | 56/96 | 24/72 |
| centered / explore / zero | 8/24 | 2/24 | 1/24 | 1/24 | 54/96 | 22/72 |
| centered / explore / wrong | 7/24 | 0/24 | 0/24 | 1/24 | 57/96 | 24/72 |
| centered / greedy / live | 18/24 | 0/24 | 0/24 | 0/24 | 35/96 | 43/72 |
| centered / greedy / zero | 24/24 | 0/24 | 0/24 | 0/24 | 0/96 | 72/72 |
| centered / greedy / wrong | 16/24 | 0/24 | 0/24 | 0/24 | 38/96 | 42/72 |

## Geçiş eşikleri

- explore: geçmedi, uncentered=1.4%, centered=1.4%, `{'new_task_threshold': False, 'beats_uncentered': False, 'learning_gain': True, 'interventions_below_live': False, 'identity_retained': True, 'constants_not_increased': False, 'no_timeouts': True}`.
- greedy: geçmedi, uncentered=0.0%, centered=0.0%, `{'new_task_threshold': False, 'beats_uncentered': False, 'learning_gain': False, 'interventions_below_live': False, 'identity_retained': False, 'constants_not_increased': False, 'no_timeouts': True}`.

## Kalibrasyon, ağırlık değişimi ve denetim

- Kalibre merkez `mu`: `[0.0861, 0.3314, 0.2828, 0.1311, 0.0, 0.2473, 0.4383, 0.4549]`; std: `[0.1887, 0.1882, 0.269, 0.2199, 0.0, 0.2572, 0.1098, 0.0936]`.
- Endpoint ağırlık farkları (L2): `[{'seed': 7, 'variant': 'uncentered', 'bias_drift_l2': 0.0, 'neural_drift_l2': 0.3203935667155084}, {'seed': 7, 'variant': 'centered', 'bias_drift_l2': 0.0, 'neural_drift_l2': 0.17033517950143937}, {'seed': 11, 'variant': 'uncentered', 'bias_drift_l2': 0.0, 'neural_drift_l2': 0.41331193953704237}, {'seed': 11, 'variant': 'centered', 'bias_drift_l2': 0.0, 'neural_drift_l2': 0.22333047808848028}, {'seed': 23, 'variant': 'uncentered', 'bias_drift_l2': 0.0, 'neural_drift_l2': 0.4516113785588333}, {'seed': 23, 'variant': 'centered', 'bias_drift_l2': 0.0, 'neural_drift_l2': 0.3227668981657391}]`.
- Timeout: `{'uncentered': 0, 'centered': 0}`.
- İki koşulda da başlangıç politikası ve başlangıç `before` programları birebir aynı, bias sütunu eğitim boyunca bit-düzeyinde sabit (`bias_drift_l2 = 0.0`).
- `centered` koşulunda `zero` kontrolü merkezlenmiş nöral katkıyı sıfırlar (`a = mu`, yani `W @ 0 + b'`), böylece öğrenilen sapmaların etkisi doğrudan ölçülür.
- Kod/kaynak SHA-256 hashleri, eşlenmiş görev/örnek/kontroller, worker sonuçları, değişmeyen connectome ve 768 kendi-iz güncellemesinin yeniden hesabı doğrulandı. Otomatik aktarım yok; ana canlı model (200 bölüm / 200 güncelleme) korunur.

Ham kayıtlar `data/runs/centered-readout-study/`; özet `data/analysis/centered_readout_summary.json`.
