# Örneklerden görev ayrımı ve aritmetik öğrenme

Mevcut kullanıcı kaydının kopyası; üç seed (7,11,23). Her koşul 128 aritmetik eğitim programı. Önce 32, sonra 64 ayrı değerlendirme; son model için ayrıca 32 sıfır-sinyal ve 32 yanlış-örnek kontrolü. Program bütçesi 16. Çözümler veya görev etiketleri nöral gözleme verilmedi.

## Tanısal sinyal ayrımı

Aynı x değerleri, başlangıç LIF durumu ve ortak Stage 2 ipucu; nearest-centroid sınıflandırıcısı eğitim girdilerinde kuruldu, ayrı girdilerde ölçüldü. Görev etiketi yalnız bu tanı aracının hedefidir. Bu sınıflandırıcı kod üreten ajana eklenmedi.

| Kodlama | İlk karar öncesi ek süre | Kırpılmış çıkış /80 | Yumuşak çıkış /80 |
|---|---:|---:|---:|
| absolute_v1 | 0 ms | 20 (25.0%) | 20 (25.0%) |
| absolute_v1 | 36 ms | 22 (27.5%) | 24 (30.0%) |
| relative_v2 | 0 ms | 29 (36.2%) | 29 (36.2%) |
| relative_v2 | 36 ms | 35 (43.8%) | 40 (50.0%) |

Göreli kodlama ikinci örnek kanalında y-x değişimini temsil eder. Yumuşak dönüşüm z/(1+z), yalnız çıkış popülasyonlarının nöral hızlarına uygulanır; ham gözlem readout katmanına verilmez. 36 ms duyusal bekleme gerçek simülasyon adımlarıdır, bölüm başına bir kez eklenir. Şans düzeyi %25. Bu tanısal sonuçlar doğru program üretimi değildir.

## Eğitimden sonra bütün gizli testleri geçen programlar

| Görev | Mevcut sinyal /48 | Deneysel paket /48 | Paket sıfır-sinyal /24 | Paket yanlış-örnek /24 |
|---|---:|---:|---:|---:|
| identity | 14 | 22 | 3 | 12 |
| increment | 0 | 0 | 1 | 0 |
| decrement | 0 | 0 | 0 | 0 |
| double | 0 | 0 | 1 | 0 |

Güvenilir yeni görevler + kontroller + identity koruma koşulu: geçmedi. Deney ağırlıkları veya gözlem biçimi ana kullanıcı oturumuna otomatik aktarılmadı.
Timeout (eğitim ve tüm değerlendirmeler): kontrol 0, paket 0.

## Yorum ve sonraki adım

Sinyal ayrımı iyileşse bile, seyrek başarılı programları keşfetmek ve ödülle pekiştirmek ayrı sorundur. Bu bütçede güvenilir aritmetik öğrenimi gösterilmediyse daha iyi kodlama tek başına çözüm olarak sunulmaz. Sonraki deney, doğru program keşfi ile keşfedilen programın pekişmesini ayrı ölçmelidir; rastgele eğitim süresini artırmak başarı garantisi değildir.
Eğitim karşılaştırması üç değişikliği birlikte dener: göreli örnekler, yumuşak nöral özellikler ve duyusal bekleme. Tanı tablosu sinyal etkilerini ayırır; başarı farkının tek bir değişiklikten kaynaklandığı iddia edilmez.
Görev adları ve doğru önekler yalnız tanı/denetim araçlarında kullanılır. Öğrenme sırasında çözümler enjekte edilmez. Gizli testler ödüle girmez. Eğitim/girdi sıraları eşlenmiştir, değerlendirme parent ağırlıkları ve RNG üzerinde değişiklik yapmaz.
Deneysel endpoint dosyaları, birlikte kaydedilen protokoldeki kodlama/özellik adaptörleriyle yeniden kurulmalıdır; canlı model yerine yüklenmez. İç connectome plastisitesi açılmadı.

## Doğru program keşfi

| Koşul | Eğitimde identity | Eğitimde artırma | Eğitimde azaltma | Eğitimde iki kat |
|---|---:|---:|---:|---:|
| control | 32 | 0 | 0 | 0 |
| relative_smooth_warm | 34 | 1 | 0 | 1 |

Yeni görevlerde bulunan doğru programlar, eğitim tamamlandıktan sonra ayrı girdilerde yeniden kontrol edildi. Bu sonuçlar ödüle veya eğitime geri verilmedi. Tek bir doğru programın ardından sınırlı değerlendirmede başarı görülmemesi, tek başına unutmayı kanıtlamaz; güvenilir üretime dönüşmediğini gösterir.

## Kayıtlar

Toplam 768 eğitim / 960 değerlendirme. Başarısız koşullar da saklandı. Kaynak hash, sayımlar, simülasyon adımları, örnek sırası ve kayıtlı gizli başarılar yeniden denetlendi.
Kaynak SHA-256: `69f08a50ba0e20dffe354adf5b613f4b2cb651c3a7b97e2f8b972eadca4e9ff4`.
Ham kayıtlar: `data/runs/task-signal-study/`, `data/runs/task-learning-study/`.
