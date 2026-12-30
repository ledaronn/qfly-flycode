# Nöron başına z-skor standartlaştırılmış 128 çıktı voltajı readout karşılaştırması

Üç seed (`7, 11, 23`), kararlı `1x` MaleCNS connectome, 192 eğitim/seed (toplam 1152 eğitim ve 1344 explore/greedy değerlendirme). İki koşulda da başlangıç politikası birebir aynı (`b'` sabit bias, sıfır başlangıçlı 128 voltaj ağırlığı) ve dengeli kendi-keşif öz-pekiştirme uygulanır. Özellik L2 standart sapması: `raw_voltage`=0.276 → `z_voltage`=1.944 (98 aktif nöron).

## Eğitim öncesi ve eğitim içi

| Yöntem / aşama | identity | artırma | azaltma | iki kat | ek replay adımı |
|---|---:|---:|---:|---:|---:|
| raw_voltage_replay / before-explore | 4/12 | 0/12 | 1/12 | 0/12 | 0 |
| raw_voltage_replay / before-greedy | 12/12 | 0/12 | 0/12 | 0/12 | 0 |
| raw_voltage_replay / training | 49/144 | 7/144 | 1/144 | 3/144 | 578 |
| z_voltage_replay / before-explore | 4/12 | 0/12 | 1/12 | 0/12 | 0 |
| z_voltage_replay / before-greedy | 12/12 | 0/12 | 0/12 | 0/12 | 0 |
| z_voltage_replay / training | 73/144 | 17/144 | 3/144 | 8/144 | 632 |

## Eğitim sonrası (heldout gizli testler)

| Yöntem / seçim / kontrol | identity | artırma | azaltma | iki kat | sabit çıktı | yeni görevde identity |
|---|---:|---:|---:|---:|---:|---:|
| raw_voltage_replay / explore / live | 10/24 | 2/24 | 1/24 | 1/24 | 52/96 | 22/72 |
| raw_voltage_replay / explore / zero | 8/24 | 2/24 | 1/24 | 1/24 | 54/96 | 22/72 |
| raw_voltage_replay / explore / wrong | 10/24 | 2/24 | 1/24 | 1/24 | 52/96 | 22/72 |
| raw_voltage_replay / greedy / live | 24/24 | 0/24 | 0/24 | 0/24 | 0/96 | 72/72 |
| raw_voltage_replay / greedy / zero | 24/24 | 0/24 | 0/24 | 0/24 | 0/96 | 72/72 |
| raw_voltage_replay / greedy / wrong | 24/24 | 0/24 | 0/24 | 0/24 | 0/96 | 72/72 |
| z_voltage_replay / explore / live | 11/24 | 7/24 | 3/24 | 1/24 | 31/96 | 25/72 |
| z_voltage_replay / explore / zero | 8/24 | 2/24 | 1/24 | 1/24 | 54/96 | 22/72 |
| z_voltage_replay / explore / wrong | 7/24 | 7/24 | 2/24 | 1/24 | 32/96 | 28/72 |
| z_voltage_replay / greedy / live | 21/24 | 8/24 | 3/24 | 2/24 | 3/96 | 43/72 |
| z_voltage_replay / greedy / zero | 24/24 | 0/24 | 0/24 | 0/24 | 0/96 | 72/72 |
| z_voltage_replay / greedy / wrong | 12/24 | 3/24 | 1/24 | 0/24 | 1/96 | 51/72 |

## Geçiş eşikleri

- explore: geçmedi, raw_voltage_replay=5.6%, z_voltage_replay=15.3%, `{'new_task_threshold': False, 'beats_raw': True, 'learning_gain': True, 'interventions_below_live': True, 'identity_retained': True, 'constants_not_increased': True, 'no_timeouts': False}`.
- greedy: geçmedi, raw_voltage_replay=0.0%, z_voltage_replay=18.1%, `{'new_task_threshold': False, 'beats_raw': True, 'learning_gain': True, 'interventions_below_live': True, 'identity_retained': False, 'constants_not_increased': False, 'no_timeouts': False}`.

## Ağırlık değişimi ve denetim

- Endpoint ağırlık farkları (L2): `[{'seed': 7, 'variant': 'raw_voltage_replay', 'bias_drift_l2': 0.0, 'neural_drift_l2': 0.9223526996409053}, {'seed': 7, 'variant': 'z_voltage_replay', 'bias_drift_l2': 0.0, 'neural_drift_l2': 4.906160272617481}, {'seed': 11, 'variant': 'raw_voltage_replay', 'bias_drift_l2': 0.0, 'neural_drift_l2': 0.7980978114904983}, {'seed': 11, 'variant': 'z_voltage_replay', 'bias_drift_l2': 0.0, 'neural_drift_l2': 2.9372823435923086}, {'seed': 23, 'variant': 'raw_voltage_replay', 'bias_drift_l2': 0.0, 'neural_drift_l2': 0.9194426847636756}, {'seed': 23, 'variant': 'z_voltage_replay', 'bias_drift_l2': 0.0, 'neural_drift_l2': 5.213647121404425}]`.
- Timeout: `{'raw_voltage_replay': 0, 'z_voltage_replay': 1}`.
- İki koşulda da başlangıç `before` programları birebir aynı ve bias sütunu eğitim ile öz-pekiştirme boyunca bit-düzeyinde sabit kaldı (`bias_drift_l2 = 0.0`).
- Kod/kaynak SHA-256 hashleri, 1152 eğitim güncellemesi ile bütün öz-pekiştirme adımlarının yeniden hesabı, değişmeyen connectome ve gizli worker sonuçları doğrulandı.
- Görev adları yalnız replay bankasını dengelemek için kullanıldı; actor gözlemine veya readout girdisine verilmedi. Otomatik canlı model aktarımı yapılmadı.

Ham kayıtlar `data/runs/zvoltage-replay-study/`; özet `data/analysis/zvoltage_replay_summary.json`.
