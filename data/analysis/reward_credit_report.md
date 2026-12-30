# Ödül, ceza ve komut seçimine etkisi

Önceki dokuz discovery koşusundan 2304 kendi üretilmiş programın nöral izleri ve 994 öz-pekiştirme adımı yeniden hesaplandı. Son ağırlık/baseline/sayaçlar orijinal endpoint ile eşleşti; ağırlık farkı bütün koşullarda 0. Yeni eğitim veya ana model değişimi yok.

Başarılı program: 329; başarısız: 1975. Başarılı programın kendi kayıtlı izini zayıflatan gerçek güncelleme: 0.
Negatif puan fakat pozitif advantage: 23/1975 başarısız program. Başarısız iz olasılığı gerçek adımla 21 kez, entropy kapalı karşı-olguda 23 kez arttı.

## Başarılı güncellemenin başka doğru izlere etkisi

| Güncellenen görev | Ölçülen doğru iz | Karşılaştırma | Olasılığı azalan | Ortalama log-olasılık değişimi |
|---|---|---:|---:|---:|
| identity | increment | 246 | 180 | -0.004545 |
| identity | decrement | 111 | 73 | 0.017817 |
| identity | double | 190 | 81 | 0.006601 |
| increment | identity | 34 | 31 | -0.011805 |
| increment | decrement | 15 | 1 | 0.024996 |
| increment | double | 32 | 7 | 0.041946 |
| decrement | identity | 4 | 3 | -0.027269 |
| decrement | increment | 4 | 1 | 0.023576 |
| decrement | double | 2 | 1 | -0.011119 |
| double | identity | 45 | 35 | -0.009164 |
| double | increment | 45 | 17 | 0.022613 |
| double | decrement | 13 | 12 | -0.030541 |

Diğer görevlerdeki doğru izler: 442/741 karşılaştırmada azalma, 299 artma.
Bias sütununun ağırlık adımı kare normundaki medyan payı: 51.5%. Bu olasılık etkisinin payı değildir.

## Yorumlama

- Güncelleme mutlak puanı değil advantage = reward − baseline değerini kullanır. Ortalama puanı aşan negatif puan pekişebilir; bu normal göreli policy-gradient davranışıdır, tek başına uygulama hatası değildir. Bu koşuda 23/1975 başarısız programda görülmesi, bütün düşük başarının bununla açıklanamayacağını gösterir.
- Başarılı programların kayıtlı kendi izleri güçlendi; ödül yönünde genel bir terslik bulunmadı. Görevler arası ortak ağırlıklar ve bias, başka görevlerdeki doğru izleri zayıflatabilir. Burada dondurulmuş izlerde etkileşim gözlendi.
- Başarılı iz paneli her koşunun ilk eğitim başarısından sonradan seçildi; bazı ölçüm anlarında henüz keşfedilmemiş izler de yalnız dış tanı için puanlandı. Panel politika eğitimine verilmedi. Eksik görev izleri karşılaştırmada yoktur; görev başına paydalar farklıdır.
- Dondurulmuş iz olasılığı taze girdilerde doğru program üretimi veya kalıcı unutma ölçümü değildir. Sonuçlar genelleme testi yerine geçmez; yeni ödül yöntemiyle eğitim ayrıca sınanmalıdır.
- Entropy kapalı/yalnız entropy/bias/nöral ağırlık müdahaleleri ayrı kopyalarda ölçüldü. Softmax ve norm/KL sınırları nedeniyle olasılık etkileri toplamsal değildir. Bias adım normu bir ölçüm, biyolojik yorum değildir.
- Asıl sinir ağı bu çalışmada tekrar simüle edilmedi: kendi kaydedilmiş nöral özelliklerinden readout gradyanı yeniden kuruldu. İç connectome değişmedi, hazır çözümler yeni eğitime verilmedi.

## Sonraki sınanabilir adım

Ortak ödül referansının görevler arasında oluşturduğu etkileşimi ölçen, görev bazında ödül istatistiği kullanan bir critic karşılaştırması. Görev adı actor girdisine eklenmeden, eşlenmiş eğitim ve yanlış örnek/unutma kontrolleriyle sınanmalıdır. Tanıdan sonra otomatik actor düzeltmesi yapılmadı.
Ham kayıtlar `data/runs/reward-credit-study/`; özet `data/analysis/reward_credit_summary.json`.
