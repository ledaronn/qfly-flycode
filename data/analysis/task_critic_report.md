# Görev bazında ödül referansı karşılaştırması

Üç seed, aynı 200 güncellemeli kaynak model, aynı örnekler ve başlangıç politikası. Global tek hareketli ortalama; per_task dört ayrı ortalama. Her ikisinde oran %5, başlangıç referansı aynı. 128 eğitim/seed; toplam 768 eğitim ve 672 değerlendirme.

| Yöntem / aşama | identity | artırma | azaltma | iki kat |
|---|---:|---:|---:|---:|
| global / before | 4/12 | 0/12 | 0/12 | 0/12 |
| global / training | 42/96 | 4/96 | 1/96 | 3/96 |
| global / after | 6/24 | 0/24 | 2/24 | 1/24 |
| global / after_zero | 7/24 | 2/24 | 0/24 | 0/24 |
| global / after_wrong | 9/24 | 1/24 | 0/24 | 1/24 |
| per_task / before | 4/12 | 0/12 | 0/12 | 0/12 |
| per_task / training | 40/96 | 4/96 | 1/96 | 2/96 |
| per_task / after | 4/24 | 0/24 | 1/24 | 1/24 |
| per_task / after_zero | 6/24 | 1/24 | 0/24 | 0/24 |
| per_task / after_wrong | 8/24 | 2/24 | 1/24 | 1/24 |

Yeni görevler: global 4.2%, per_task 2.8%.
Önceden belirlenen geçiş eşiği: geçmedi. `{'new_task_threshold': False, 'beats_global': False, 'learning_gain': True, 'interventions_below_live': False, 'identity_retained': False, 'no_timeouts': True}`.
Negatif puan fakat pozitif göreli advantage alan başarısız programlar: `{'global': 0, 'per_task': 0}`. Timeout: `{'global': 0, 'per_task': 0}`.

Görev adı yalnız program tamamlandıktan sonra eğitim ödülünün referansını seçmek için kullanıldı. Actor özellikleri, maske ve dağılımında görev etiketi yok. Gizli testler eğitimde kullanılmadı; ödül/ceza miktarı aynı, yalnız referans değişti. İç connectome sabit, readout ödülle güncellendi.
Ayrı referanslar, görevler arası ortak actor ağırlıklarını ayırmaz ve negatif puanın göreli olarak pekişmesini tamamen engellemez. Üç seed ve küçük görev ailesi genel Python kodlama becerisini kanıtlamaz. İfade müfredatı OUTPUT/STOP için sözdizimi desteğidir.
Kaynak/kod hashleri, ilk programların eşitliği, görev/örnek eşleşmeleri, tüm reward/advantage hesapları, critic sayaçları, endpoint baseline/ağırlıkları ve sabit connectome denetlendi. Gizli sonuçlar tekrar yürütüldü.
Critic durumu ayrı `critic.json` dosyasındadır; endpoint tek başına bu araştırma eğitimini sürdürmek için yeterli değildir. Canlı UI oturumuna aktarım veya otomatik terfi yapılmadı.

Ham kayıtlar `data/runs/task-critic-study/`; özet `data/analysis/task_critic_summary.json`.
