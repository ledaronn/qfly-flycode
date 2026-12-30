# 128 çıktı nöronu eşik altı voltaj readout + merkezlenmiş sabit bias replay karşılaştırması

Üç seed (`7, 11, 23`), kararlı `1x` MaleCNS connectome, 192 eğitim/seed (toplam 1152 eğitim ve 1344 explore/greedy değerlendirme). İki koşulda da bias sütunu aynı ortalama-katlanmış başlangıç bias'ında (`b'`) sabit tutulur (`freeze_bias=True`) ve dengeli kendi-keşif öz-pekiştirme uygulanır. `spike_centered_replay` mevcut 8 spike havuzunu, `voltage_centered_replay` mevcut 128 çıktı nöronunun normalize eşik altı membran voltajını okur.

## Eğitim öncesi ve eğitim içi

| Yöntem / aşama | identity | artırma | azaltma | iki kat | ek replay adımı |
|---|---:|---:|---:|---:|---:|
| spike_centered_replay / before-explore | 4/12 | 0/12 | 0/12 | 0/12 | 0 |
| spike_centered_replay / before-greedy | 6/12 | 0/12 | 0/12 | 0/12 | 0 |
| spike_centered_replay / training | 46/144 | 9/144 | 1/144 | 2/144 | 492 |
| voltage_centered_replay / before-explore | 4/12 | 0/12 | 1/12 | 0/12 | 0 |
| voltage_centered_replay / before-greedy | 12/12 | 0/12 | 0/12 | 0/12 | 0 |
| voltage_centered_replay / training | 49/144 | 7/144 | 1/144 | 3/144 | 578 |

## Eğitim sonrası (heldout gizli testler)

| Yöntem / seçim / kontrol | identity | artırma | azaltma | iki kat | sabit çıktı | yeni görevde identity |
|---|---:|---:|---:|---:|---:|---:|
| spike_centered_replay / explore / live | 8/24 | 0/24 | 0/24 | 1/24 | 54/96 | 24/72 |
| spike_centered_replay / explore / zero | 8/24 | 2/24 | 1/24 | 1/24 | 54/96 | 22/72 |
| spike_centered_replay / explore / wrong | 9/24 | 0/24 | 0/24 | 1/24 | 53/96 | 25/72 |
| spike_centered_replay / greedy / live | 18/24 | 0/24 | 0/24 | 0/24 | 20/96 | 58/72 |
| spike_centered_replay / greedy / zero | 24/24 | 0/24 | 0/24 | 0/24 | 0/96 | 72/72 |
| spike_centered_replay / greedy / wrong | 22/24 | 0/24 | 0/24 | 0/24 | 14/96 | 60/72 |
| voltage_centered_replay / explore / live | 10/24 | 2/24 | 1/24 | 1/24 | 52/96 | 22/72 |
| voltage_centered_replay / explore / zero | 8/24 | 2/24 | 1/24 | 1/24 | 54/96 | 22/72 |
| voltage_centered_replay / explore / wrong | 10/24 | 2/24 | 1/24 | 1/24 | 52/96 | 22/72 |
| voltage_centered_replay / greedy / live | 24/24 | 0/24 | 0/24 | 0/24 | 0/96 | 72/72 |
| voltage_centered_replay / greedy / zero | 24/24 | 0/24 | 0/24 | 0/24 | 0/96 | 72/72 |
| voltage_centered_replay / greedy / wrong | 24/24 | 0/24 | 0/24 | 0/24 | 0/96 | 72/72 |

## Geçiş eşikleri

- explore: geçmedi, spike_centered_replay=1.4%, voltage_centered_replay=5.6%, `{'new_task_threshold': False, 'beats_spike': True, 'learning_gain': True, 'interventions_below_live': False, 'identity_retained': True, 'constants_not_increased': True, 'no_timeouts': True}`.
- greedy: geçmedi, spike_centered_replay=0.0%, voltage_centered_replay=0.0%, `{'new_task_threshold': False, 'beats_spike': False, 'learning_gain': False, 'interventions_below_live': False, 'identity_retained': True, 'constants_not_increased': True, 'no_timeouts': True}`.

## Ağırlık değişimi ve denetim

- Endpoint ağırlık farkları (L2): `[{'seed': 7, 'variant': 'spike_centered_replay', 'bias_drift_l2': 0.0, 'neural_drift_l2': 0.8304274879905222}, {'seed': 7, 'variant': 'voltage_centered_replay', 'bias_drift_l2': 0.0, 'neural_drift_l2': 0.9223526996409053}, {'seed': 11, 'variant': 'spike_centered_replay', 'bias_drift_l2': 0.0, 'neural_drift_l2': 1.4094923336273948}, {'seed': 11, 'variant': 'voltage_centered_replay', 'bias_drift_l2': 0.0, 'neural_drift_l2': 0.7980978114904983}, {'seed': 23, 'variant': 'spike_centered_replay', 'bias_drift_l2': 0.0, 'neural_drift_l2': 2.239515932328391}, {'seed': 23, 'variant': 'voltage_centered_replay', 'bias_drift_l2': 0.0, 'neural_drift_l2': 0.9194426847636756}]`.
- Timeout: `{'spike_centered_replay': 0, 'voltage_centered_replay': 0}`.
- İki koşulda da bias sütunu eğitim ve öz-pekiştirme boyunca bit-düzeyinde sabit kaldı (`bias_drift_l2 = 0.0`).
- Kod/kaynak SHA-256 hashleri, 1152 eğitim güncellemesi ile bütün öz-pekiştirme adımlarının yeniden hesabı, değişmeyen connectome ve gizli worker sonuçları doğrulandı.
- Görev adları yalnız replay bankasını dengelemek için kullanıldı; actor gözlemine veya readout girdisine verilmedi. Otomatik canlı model aktarımı yapılmadı.

Ham kayıtlar `data/runs/voltage-replay-study/`; özet `data/analysis/voltage_replay_summary.json`.
