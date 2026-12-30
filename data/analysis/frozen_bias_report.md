# Sabit bias / yalnız nöral readout eğitimi karşılaştırması

Üç seed, aynı 200 güncellemeli başlangıç politikası (`include_bias=True`, başlangıç bias sütunu korunur), 128 eğitim/seed; toplam 768 eğitim ve 1344 değerlendirme (explore T=2 ve greedy argmax; live/zero/wrong kontrolleri).

## Eğitim öncesi ve eğitim içi

| Yöntem / aşama | identity | artırma | azaltma | iki kat |
|---|---:|---:|---:|---:|
| trainable_bias / before-explore | 4/12 | 0/12 | 0/12 | 0/12 |
| trainable_bias / before-greedy | 6/12 | 0/12 | 0/12 | 0/12 |
| trainable_bias / training | 42/96 | 4/96 | 1/96 | 3/96 |
| frozen_bias / before-explore | 4/12 | 0/12 | 0/12 | 0/12 |
| frozen_bias / before-greedy | 6/12 | 0/12 | 0/12 | 0/12 |
| frozen_bias / training | 36/96 | 2/96 | 1/96 | 1/96 |

## Eğitim sonrası (heldout gizli testler)

| Yöntem / seçim / kontrol | identity | artırma | azaltma | iki kat | sabit çıktı | yeni görevde identity |
|---|---:|---:|---:|---:|---:|---:|
| trainable_bias / explore / live | 6/24 | 0/24 | 2/24 | 1/24 | 45/96 | 29/72 |
| trainable_bias / explore / zero | 7/24 | 2/24 | 0/24 | 0/24 | 50/96 | 25/72 |
| trainable_bias / explore / wrong | 9/24 | 1/24 | 0/24 | 1/24 | 45/96 | 30/72 |
| trainable_bias / greedy / live | 24/24 | 0/24 | 0/24 | 0/24 | 0/96 | 72/72 |
| trainable_bias / greedy / zero | 16/24 | 0/24 | 0/24 | 0/24 | 32/96 | 48/72 |
| trainable_bias / greedy / wrong | 24/24 | 0/24 | 0/24 | 0/24 | 0/96 | 72/72 |
| frozen_bias / explore / live | 7/24 | 0/24 | 0/24 | 1/24 | 55/96 | 25/72 |
| frozen_bias / explore / zero | 5/24 | 1/24 | 0/24 | 0/24 | 60/96 | 18/72 |
| frozen_bias / explore / wrong | 9/24 | 0/24 | 0/24 | 1/24 | 52/96 | 26/72 |
| frozen_bias / greedy / live | 22/24 | 0/24 | 0/24 | 0/24 | 15/96 | 59/72 |
| frozen_bias / greedy / zero | 0/24 | 0/24 | 0/24 | 0/24 | 96/96 | 0/72 |
| frozen_bias / greedy / wrong | 22/24 | 0/24 | 0/24 | 0/24 | 10/96 | 64/72 |

## Geçiş eşikleri

- explore: geçmedi, trainable=4.2%, frozen=1.4%, `{'new_task_threshold': False, 'beats_trainable': False, 'learning_gain': True, 'interventions_below_live': False, 'identity_retained': True, 'constants_not_increased': False, 'no_timeouts': True}`.
- greedy: geçmedi, trainable=0.0%, frozen=0.0%, `{'new_task_threshold': False, 'beats_trainable': False, 'learning_gain': False, 'interventions_below_live': False, 'identity_retained': False, 'constants_not_increased': False, 'no_timeouts': True}`.

## Ağırlık değişimi ve denetim

- Endpoint ağırlık farkları (L2): `[{'seed': 7, 'variant': 'trainable_bias', 'bias_drift_l2': 0.6910148356855795, 'neural_drift_l2': 0.4482730006764702}, {'seed': 7, 'variant': 'frozen_bias', 'bias_drift_l2': 0.0, 'neural_drift_l2': 0.3203935667155084}, {'seed': 11, 'variant': 'trainable_bias', 'bias_drift_l2': 0.5989610527152119, 'neural_drift_l2': 0.38176462125924654}, {'seed': 11, 'variant': 'frozen_bias', 'bias_drift_l2': 0.0, 'neural_drift_l2': 0.41331193953704237}, {'seed': 23, 'variant': 'trainable_bias', 'bias_drift_l2': 0.8241267817589517, 'neural_drift_l2': 0.5481954108870432}, {'seed': 23, 'variant': 'frozen_bias', 'bias_drift_l2': 0.0, 'neural_drift_l2': 0.4516113785588333}]`.
- Timeout: `{'trainable_bias': 0, 'frozen_bias': 0}`.
- `frozen_bias` koşulunda başlangıç bias sütunu ileri geçişte korunur ve eğitim boyunca bit-düzeyinde sabit kalır (`gradient[:, -1] = 0` norm kırpma ve KL kontrolünden önce uygulanır).
- Kod/kaynak SHA-256 hashleri, başlangıç programlarının eşleşmesi, eşlenmiş görev/örnek/kontroller, worker sonuçları, değişmeyen connectome ve 768 kendi-iz güncellemesinin yeniden hesabı doğrulandı.
- Görev etiketi actor girdisine eklenmedi; gizli testlerle ayar seçimi veya otomatik canlı model terfisi yapılmadı. Ana canlı model (200 bölüm / 200 güncelleme) korunur.

Ham kayıtlar `data/runs/frozen-bias-study/`; özet `data/analysis/frozen_bias_summary.json`.
