# Stage 1–2 genelleme ve aktivite kontrolleri

Eğitim yapılmadı. Ölçekli + bias açık original modelin seed 7/11/23 ve Stage 1/2 endpoint'leri kullanıldı. Toplam 2.400 kaynak-bankası bölümü ve 9.600 değerlendirme bölümü tamamlandı; 96 koşu.

| Aşama / panel | Canlı | Sıfır | Kanal permütasyonu | Aynı konumdan replay |
| --- | ---: | ---: | ---: | ---: |
| Stage 1 / referans | %34,00 | %13,00 | %23,67 | %36,67 |
| Stage 1 / yeni sayılar | %36,33 | %13,00 | %23,33 | %30,33 |
| Stage 1 / uzak sayılar | %31,67 | %13,00 | %23,00 | %37,00 |
| Stage 1 / sabit 0 aktarımı | %14,00 | %9,67 | %8,33 | %13,67 |
| Stage 2 / referans | %49,33 | %12,67 | %30,67 | %56,67 |
| Stage 2 / yeni sayılar | %56,33 | %12,67 | %33,33 | %55,00 |
| Stage 2 / uzak sayılar | %53,00 | %12,67 | %33,33 | %54,00 |
| Stage 2 / aynı etiketle karışık görevler | %24,67 | %7,33 | %19,00 | %25,33 |

Her değer üç seed'in 100'er bölümdeki başarı ortalamasıdır. Yeni/uzak sayılar aynı fonksiyonun genellemesini; sabit 0 ve karışık görevler daha önce bu biçimde eğitilmemiş görevlere aktarımı ölçer. Karışık panelde identity/constant_one/constant_zero aynı Stage 2 ipucunu kullanır; görev örneklerden ayırt edilmelidir. Önceki bölüm geri bildirimi nedensel biçimde korunur.

Kanal permütasyonu her karardaki sekiz aktivite değerinin çoklu kümesini tam korur fakat hangi kanalda olduğu değişir. Replay, ayrı bir değerlendirme bankasından aynı token konumundaki bütün vektörü alır; kaynak bankada kanallar arası ortak değişim korunur. Davranış geri beslemesi nedeniyle kullanılan vektörlerin kapalı döngü marjinalleri kaynak bankayla tamamen aynı varsayılmaz; ham aktivite dizileri, indeksler ve fark metrikleri kayıtlıdır.

Bilinen fonksiyonlar yeni sayılarda çalışabiliyor. Ancak konum eşlenmiş replay çoğu panelde canlı sinyale yakın veya daha yüksek; karışık görevlerde canlı üstünlüğü yok. Bu, önceki kazanımın bir kısmının program konumu/genel komut dizisiyle açıklanabileceğini gösterir. Örneklerden genel görev anlamı çıkarıldığı sonucu desteklenmiyor. Bu küçük pilotta istatistiksel anlamlılık iddiası yapılmadı.

Sayısal özet: [summary.json](../runs/generalization-controls/summary.json). Protokol, görev listeleri, programlar, aktivite dizileri, kod/endpoint hash'leri ve tüm koşular [deney klasöründe](../runs/generalization-controls/). Kaynak ağırlıklar değerlendirme içinde değiştirilmedi; nöral sonluluk ve voltaj sınırları adım bazında denetlendi.

Kullanıcının sonraki açık yönlendirmesiyle çalışma canlı 3D Python arayüzüne taşındı. Bu sonuçlar korunur; burada yeni eğitim veya increment başlatılmadı. Sonraki Python öğrenme deneyinin karma görevler ve örneklerden görev ayrımı üzerine kurulması gerekir.
