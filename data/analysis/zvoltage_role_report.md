# 384 bölümlük karar-rolü ayrılmış z-voltaj + halka tampon öz-pekiştirme deneyi

Üç seed (`7, 11, 23`), kararlı `1x` MaleCNS connectome, 384 eğitim/seed (toplam 1152 eğitim, 1728 öz-pekiştirme adımı ve 1248 değerlendirme). 128 çıktı nöronunun z-skor standartlaştırılmış voltajı karar konumuna göre 3 ayrı ağırlık bloğuna (`pos 0`: 1. operand, `pos 1`: 2. operand / OUTPUT, `pos 2+`: işleç; toplam 384 özellik + sabit bias `b'`) yönlendirilir.

## Eğitim öncesi ve eğitim içi

| Aşama | identity | artırma | azaltma | iki kat |
|---|---:|---:|---:|---:|
| before-explore | 4/12 | 0/12 | 1/12 | 0/12 |
| before-greedy | 12/12 | 0/12 | 0/12 | 0/12 |
| training (0..384) | 180/288 | 36/288 | 22/288 | 24/288 |

## Ara (192) ve son (384) heldout gizli test sonuçları

| Aşama / seçim / kontrol | identity | artırma | azaltma | iki kat | yeni görevler | sabit çıktı | yeni görevde identity |
|---|---:|---:|---:|---:|---:|---:|---:|
| mid192 / explore / live | 15/24 | 5/24 | 1/24 | 1/24 | 9.7% | 34/96 | 28/72 |
| mid192 / explore / zero | 8/24 | 2/24 | 1/24 | 1/24 | 5.6% | 54/96 | 22/72 |
| mid192 / explore / wrong | 10/24 | 2/24 | 0/24 | 0/24 | 2.8% | 27/96 | 43/72 |
| mid192 / greedy / live | 23/24 | 2/24 | 0/24 | 4/24 | 8.3% | 2/96 | 54/72 |
| mid192 / greedy / zero | 24/24 | 0/24 | 0/24 | 0/24 | 0.0% | 0/96 | 72/72 |
| mid192 / greedy / wrong | 20/24 | 0/24 | 0/24 | 4/24 | 5.6% | 2/96 | 60/72 |
| after384 / explore / live | 13/24 | 6/24 | 7/24 | 3/24 | 22.2% | 21/96 | 21/72 |
| after384 / explore / zero | 8/24 | 2/24 | 1/24 | 1/24 | 5.6% | 54/96 | 22/72 |
| after384 / explore / wrong | 11/24 | 1/24 | 5/24 | 2/24 | 11.1% | 17/96 | 32/72 |
| after384 / greedy / live | 12/24 | 8/24 | 8/24 | 5/24 | 29.2% | 2/96 | 22/72 |
| after384 / greedy / zero | 24/24 | 0/24 | 0/24 | 0/24 | 0.0% | 0/96 | 72/72 |
| after384 / greedy / wrong | 11/24 | 3/24 | 4/24 | 1/24 | 11.1% | 2/96 | 28/72 |

## Geçiş eşikleri

- mid192/explore: geçmedi, new_tasks=9.7%, `{'new_task_threshold': False, 'learning_gain': True, 'interventions_below_live': True, 'identity_retained': True, 'no_timeouts': False}`.
- mid192/greedy: geçmedi, new_tasks=8.3%, `{'new_task_threshold': False, 'learning_gain': True, 'interventions_below_live': True, 'identity_retained': True, 'no_timeouts': False}`.
- after384/explore: geçmedi, new_tasks=22.2%, `{'new_task_threshold': False, 'learning_gain': True, 'interventions_below_live': True, 'identity_retained': True, 'no_timeouts': False}`.
- after384/greedy: geçmedi, new_tasks=29.2%, `{'new_task_threshold': False, 'learning_gain': True, 'interventions_below_live': True, 'identity_retained': False, 'no_timeouts': False}`.

## Denetim

- Endpoint ağırlık farkları (L2): `[{'seed': 7, 'bias_drift_l2': 0.0, 'neural_drift_l2': 7.614594848881852, 'role_l2_norms': [4.5481678754773744, 5.026449050529985, 3.468578041722556]}, {'seed': 11, 'bias_drift_l2': 0.0, 'neural_drift_l2': 7.801729959992025, 'role_l2_norms': [4.595788895304209, 5.24451345151006, 3.498684532130001]}, {'seed': 23, 'bias_drift_l2': 0.0, 'neural_drift_l2': 7.947157377233293, 'role_l2_norms': [4.672995970853058, 5.1760100371271776, 3.8117370227316782]}]`.
- Timeout: `1`.
- Bütün 1152 eğitim + halka-tampon replay adımları hem 192 hem 384 checkpoint'lerinde 0.0 farkla yeniden doğrulandı; bias sütunu bit-düzeyinde sabit (`bias_drift_l2 = 0.0`), connectome değişmedi.
- Otomatik canlı model aktarımı yapılmadı.

Ham kayıtlar `data/runs/zvoltage-role-study/`; özet `data/analysis/zvoltage_role_summary.json`.
