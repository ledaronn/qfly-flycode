# Kendi-keşif öz-pekiştirme + merkezlenmiş sabit bias readout karşılaştırması

Üç seed, aynı 200 güncellemeli başlangıç politikası, 192 eğitim/seed (toplam 1152 eğitim ve 1344 explore/greedy değerlendirme). İki koşulda da ajan yalnızca kendi ürettiği başarılı eğitim izlerinden dengeli öz-pekiştirme (her 4 bölümde 2 geçiş, lr=0,2, max_step=0,1) uygular. `centered_replay` hem ödül gradyanında hem öz-pekiştirmede bias sütununu sabit tutar ve merkezlenmiş nöral sapmaları (`a - mu`) eğitir.

## Eğitim öncesi ve eğitim içi

| Yöntem / aşama | identity | artırma | azaltma | iki kat | ek replay adımı |
|---|---:|---:|---:|---:|---:|
| trainable_replay / before-explore | 4/12 | 0/12 | 0/12 | 0/12 | 0 |
| trainable_replay / before-greedy | 6/12 | 0/12 | 0/12 | 0/12 | 0 |
| trainable_replay / training | 73/144 | 17/144 | 1/144 | 22/144 | 674 |
| centered_replay / before-explore | 4/12 | 0/12 | 0/12 | 0/12 | 0 |
| centered_replay / before-greedy | 6/12 | 0/12 | 0/12 | 0/12 | 0 |
| centered_replay / training | 46/144 | 9/144 | 1/144 | 2/144 | 492 |

## Eğitim sonrası (heldout gizli testler)

| Yöntem / seçim / kontrol | identity | artırma | azaltma | iki kat | sabit çıktı | yeni görevde identity |
|---|---:|---:|---:|---:|---:|---:|
| trainable_replay / explore / live | 8/24 | 4/24 | 0/24 | 4/24 | 18/96 | 20/72 |
| trainable_replay / explore / zero | 10/24 | 4/24 | 0/24 | 1/24 | 36/96 | 18/72 |
| trainable_replay / explore / wrong | 5/24 | 3/24 | 0/24 | 3/24 | 21/96 | 20/72 |
| trainable_replay / greedy / live | 2/24 | 0/24 | 0/24 | 24/24 | 0/96 | 3/72 |
| trainable_replay / greedy / zero | 0/24 | 0/24 | 0/24 | 24/24 | 0/96 | 0/72 |
| trainable_replay / greedy / wrong | 0/24 | 0/24 | 0/24 | 23/24 | 0/96 | 4/72 |
| centered_replay / explore / live | 8/24 | 0/24 | 0/24 | 1/24 | 54/96 | 24/72 |
| centered_replay / explore / zero | 8/24 | 2/24 | 1/24 | 1/24 | 54/96 | 22/72 |
| centered_replay / explore / wrong | 9/24 | 0/24 | 0/24 | 1/24 | 53/96 | 25/72 |
| centered_replay / greedy / live | 18/24 | 0/24 | 0/24 | 0/24 | 20/96 | 58/72 |
| centered_replay / greedy / zero | 24/24 | 0/24 | 0/24 | 0/24 | 0/96 | 72/72 |
| centered_replay / greedy / wrong | 22/24 | 0/24 | 0/24 | 0/24 | 14/96 | 60/72 |

## Geçiş eşikleri

- explore: geçmedi, trainable_replay=11.1%, centered_replay=1.4%, `{'new_task_threshold': False, 'beats_trainable': False, 'learning_gain': True, 'interventions_below_live': False, 'identity_retained': True, 'constants_not_increased': False, 'no_timeouts': True}`.
- greedy: geçmedi, trainable_replay=33.3%, centered_replay=0.0%, `{'new_task_threshold': False, 'beats_trainable': False, 'learning_gain': False, 'interventions_below_live': False, 'identity_retained': True, 'constants_not_increased': False, 'no_timeouts': True}`.

## Ağırlık değişimi ve denetim

- Endpoint ağırlık farkları (L2): `[{'seed': 7, 'variant': 'trainable_replay', 'bias_drift_l2': 2.2377145354876107, 'neural_drift_l2': 2.0793926660380913}, {'seed': 7, 'variant': 'centered_replay', 'bias_drift_l2': 0.0, 'neural_drift_l2': 0.8304274879905222}, {'seed': 11, 'variant': 'trainable_replay', 'bias_drift_l2': 2.3736294843304617, 'neural_drift_l2': 2.1286702257067187}, {'seed': 11, 'variant': 'centered_replay', 'bias_drift_l2': 0.0, 'neural_drift_l2': 1.4094923336273948}, {'seed': 23, 'variant': 'trainable_replay', 'bias_drift_l2': 2.8894229673850242, 'neural_drift_l2': 2.494608491283548}, {'seed': 23, 'variant': 'centered_replay', 'bias_drift_l2': 0.0, 'neural_drift_l2': 2.239515932328391}]`.
- Timeout: `{'trainable_replay': 0, 'centered_replay': 0}`.
- `centered_replay` koşulunda bias sütunu hem politika gradyanında hem bütün öz-pekiştirme adımlarında bit-düzeyinde sabit kaldı (`bias_drift_l2 = 0.0`).
- Kod/kaynak SHA-256 hashleri, başlangıç `before` programlarının eşleşmesi, 1152 eğitim güncellemesi ile bütün öz-pekiştirme adımlarının yeniden hesabı, değişmeyen connectome ve gizli worker sonuçları doğrulandı.
- Görev adları yalnız replay bankasını dengelemek için kullanıldı; actor gözlemine veya readout girdisine verilmedi. Otomatik aktarım yok; ana canlı model (200 bölüm / 200 güncelleme) korunur.

Ham kayıtlar `data/runs/centered-replay-study/`; özet `data/analysis/centered_replay_summary.json`.
