# 384 bölümlük z-voltaj + görev başına halka tampon öz-pekiştirme deneyi

Üç seed (`7, 11, 23`), kararlı `1x` MaleCNS connectome, 384 eğitim/seed (toplam 1152 eğitim, 1776 öz-pekiştirme adımı ve 1248 değerlendirme). Görev başına en fazla 8 kendi başarılı eğitim izi halka tamponda tutulur ve her 4 bölümde round-robin pekiştirilir; bias sütunu sabit (`freeze_bias=True`).

## Eğitim öncesi ve eğitim içi

| Aşama | identity | artırma | azaltma | iki kat |
|---|---:|---:|---:|---:|
| before-explore | 4/12 | 0/12 | 1/12 | 0/12 |
| before-greedy | 12/12 | 0/12 | 0/12 | 0/12 |
| training (0..384) | 160/288 | 43/288 | 22/288 | 20/288 |

## Ara (192) ve son (384) heldout gizli test sonuçları

| Aşama / seçim / kontrol | identity | artırma | azaltma | iki kat | yeni görevler | sabit çıktı | yeni görevde identity |
|---|---:|---:|---:|---:|---:|---:|---:|
| mid192 / explore / live | 12/24 | 7/24 | 2/24 | 1/24 | 13.9% | 29/96 | 27/72 |
| mid192 / explore / zero | 8/24 | 2/24 | 1/24 | 1/24 | 5.6% | 54/96 | 22/72 |
| mid192 / explore / wrong | 12/24 | 6/24 | 1/24 | 1/24 | 11.1% | 33/96 | 24/72 |
| mid192 / greedy / live | 22/24 | 8/24 | 1/24 | 1/24 | 13.9% | 5/96 | 43/72 |
| mid192 / greedy / zero | 24/24 | 0/24 | 0/24 | 0/24 | 0.0% | 0/96 | 72/72 |
| mid192 / greedy / wrong | 15/24 | 2/24 | 0/24 | 4/24 | 8.3% | 2/96 | 50/72 |
| after384 / explore / live | 16/24 | 6/24 | 5/24 | 2/24 | 18.1% | 18/96 | 24/72 |
| after384 / explore / zero | 8/24 | 2/24 | 1/24 | 1/24 | 5.6% | 54/96 | 22/72 |
| after384 / explore / wrong | 8/24 | 8/24 | 3/24 | 1/24 | 16.7% | 22/96 | 23/72 |
| after384 / greedy / live | 17/24 | 13/24 | 13/24 | 3/24 | 40.3% | 6/96 | 2/72 |
| after384 / greedy / zero | 24/24 | 0/24 | 0/24 | 0/24 | 0.0% | 0/96 | 72/72 |
| after384 / greedy / wrong | 3/24 | 2/24 | 5/24 | 0/24 | 9.7% | 3/96 | 26/72 |

## Geçiş eşikleri

- mid192/explore: geçmedi, new_tasks=13.9%, `{'new_task_threshold': False, 'learning_gain': True, 'interventions_below_live': True, 'identity_retained': True, 'no_timeouts': True}`.
- mid192/greedy: geçmedi, new_tasks=13.9%, `{'new_task_threshold': False, 'learning_gain': True, 'interventions_below_live': True, 'identity_retained': True, 'no_timeouts': True}`.
- after384/explore: geçmedi, new_tasks=18.1%, `{'new_task_threshold': False, 'learning_gain': True, 'interventions_below_live': True, 'identity_retained': True, 'no_timeouts': True}`.
- after384/greedy: geçmedi, new_tasks=40.3%, `{'new_task_threshold': False, 'learning_gain': True, 'interventions_below_live': True, 'identity_retained': False, 'no_timeouts': True}`.

## Denetim

- Endpoint ağırlık farkları (L2): `[{'seed': 7, 'bias_drift_l2': 0.0, 'neural_drift_l2': 7.805157651228215}, {'seed': 11, 'bias_drift_l2': 0.0, 'neural_drift_l2': 6.8075963574767355}, {'seed': 23, 'bias_drift_l2': 0.0, 'neural_drift_l2': 7.754646334909799}]`.
- Timeout: `0`.
- Bütün 1152 eğitim + halka-tampon replay adımları hem 192 hem 384 checkpoint'lerinde 0.0 farkla yeniden doğrulandı; bias sütunu bit-düzeyinde sabit (`bias_drift_l2 = 0.0`), connectome değişmedi.
- Otomatik canlı model aktarımı yapılmadı.

Ham kayıtlar `data/runs/zvoltage-budget-study/`; özet `data/analysis/zvoltage_budget_summary.json`.
