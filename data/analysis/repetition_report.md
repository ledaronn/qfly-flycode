# Tekrara sıkışma: ölçüm ve düzeltme

100 güncellemeli kullanıcı kaydının kopyası; üç seed (7, 11, 23). Her koşulda seed başına 96 karma görev eğitimi, önce/sonra 36 ayrı değerlendirme. Bütçe 16 komut. Kullanıcı ağırlıkları değiştirilmedi.

| Koşul | Sonra boş çıktı /108 | Sonra çalışır /108 | Sonra gizli başarı /108 | Farklı program toplamı* | Aritmetik komut | Timeout |
|---|---:|---:|---:|---:|---:|---:|
| Mevcut ayarlar | 22 | 86 | 23 | 33 | 0 | 0 |
| Geniş keşif | 23 | 82 | 33 | 68 | 17 | 0 |
| Keşif + boş çıktıya daha fazla ceza | 25 | 76 | 26 | 72 | 25 | 0 |
| Keşif + çıktı gerektiren bitirme | 0 | 107 | 31 | 56 | 22 | 0 |

*Her seed içindeki farklı program sayılarının toplamı; seedler arasında tekilleştirilmiş sayı değildir.

## Ne düzeldi, ne çözülmedi?

- Seçilen mod, çıktı üretmeden STOP seçimini sözdizimiyle kapatır. Boş çıktının sıfırlanması öğrenilmiş beceri değildir. Program komut sınırına ulaşırsa başarısız olabilir.
- Daha geniş keşif (temperature 2, entropy 0.05), seçilen komutların çeşitliliğini artırır. Aynı doğru kodun tekrarlanmasına ceza verilmez; ödül formülü seçilen modda değişmedi.
- Birincil takip deneyi koşulu sağlandı: her seed daha az boş çıktı; toplam gizli başarı ve çalışır program sayısı kontrolün altında değil, ek timeout yok. Bu küçük takip çalışması güçlü istatistiksel/genel üstünlük iddiası değildir.
- Seçilen modun kendi eğitim öncesi gizli başarısı 25/108, sonrası 31/108. Rastgelelik ve sözdizimi değişimini tamamen öğrenmeye atfetmek doğru değildir.
- Aritmetik komut kullanmak doğru aritmetik çözmek anlamına gelmez. Bu karşılaştırmanın görevleri identity, constant_one, constant_zero; x+1/x-1/2*x başarısı burada ölçülmedi.
- İlk tanıda aynı örnek girdileriyle dört aritmetik görevin ilk 12 ms çıkışları 24/24 grupta aynıydı. Basit görev sınıflandırıcısı %25 düzeyindeydi. Ek 36 ms bekleme ayrışma sağladı, sınıflandırmayı iyileştirmedi; uygulamaya eklenmedi.
- Sonraki iş, örneklerden görev ayrımını güçlendirmek ve yeni görev başarısını ayrı testlerde göstermek. İç connectome plastisitesi bu değişiklikte açılmadı.

## Denetim

Kaynak kopyası hash eşitliği, görev/örnek sırası eşleşmesi, geçerli maskeler ve olasılık toplamları, kaydedilen gizli başarılar yeniden denetlendi. Gizli testler eğitim ödülüne girmez. İlk başarısız keşif/ceza denemeleri de tabloda tutuldu. Toplam 1152 eğitim ve 864 değerlendirme; deney ağırlıkları ana modele aktarılmadı.

Kaynak SHA-256: `3099a771422c544b7e830dcac5be348d480c10e3cc6c46be2e1d378b5f5314d3`.
Ham kayıtlar: `data/runs/repetition-diagnosis`, `data/runs/repetition-study`, `data/runs/productive-exploration`.
