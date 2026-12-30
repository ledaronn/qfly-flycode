# Python aritmetik pilotu

Kullanıcının 19 güncellemeli kaydının kopyasıyla üç seed (7, 11, 23),
seed başına 80 eğitim programı; her ölçümde görev başına 8 değerlendirme.
Program bütçesi 16 komut. Dört görevde aynı Stage 2 ipucu kullanıldı.
Ödül formülü değiştirilmedi; çözümler nöral modele verilmedi.

| Görev | Önce: gizli testlerin tümü | Sonra: gizli testlerin tümü | Sonra: sıfır sinyal |
|---|---:|---:|---:|
| Girdiyi geri ver | 1/24 (%4.2) | 5/24 (%20.8) | 5/24 (%20.8) |
| Bir artır | 0/24 (%0.0) | 0/24 (%0.0) | 0/24 (%0.0) |
| Bir azalt | 0/24 (%0.0) | 1/24 (%4.2) | 0/24 (%0.0) |
| İki katını ver | 0/24 (%0.0) | 0/24 (%0.0) | 0/24 (%0.0) |

Toplam 240 eğitim / 288 değerlendirme.
Eğitim timeout: 0; timeout görülen değerlendirme: 0.

## Yorum ve sınırlar

Bu küçük keşif deneyi güvenilir aritmetik öğrenimini veya genellemeyi kanıtlamaz.
Yeni görevler uygulamada kullanılabilir; aday ağırlıklar kullanıcı modeline aktarılmadı.
Sıfır-sinyal kontrolü, eğitilmiş readout aynı kalırken nöral özellikleri sıfırlar;
rastgele veya karıştırılmış connectome karşılaştırması değildir.
Sonraki araştırma odağı görevleri ayırt eden nöral sinyali ve ödül geri bildirimini ölçmektir.

## Doğrulama

- Eğitim blokları dengeli, her seed tam 80 readout güncellemesi yaptı.
- Önce/sonra/kontrol aynı örnek ve görev sırasıyla değerlendirildi; değerlendirme öğrenmez.
- Başarı, eğitimden ayrı beş gizli girdinin tamamının doğru olmasıdır.
- Kaynak kopyası hash eşitliği, sonlu ağırlıklar ve kayıtlı gizli başarılar tekrar denetlendi.
- Kullanıcı kaydı korunur; önceki görevlerin sayaçları yeni görevlerle sıfırlanmaz.

## Ön koşu

İlk koşu `data/runs/arithmetic-python-pilot/` altında korunuyor. Bir başlangıç
ölçümünde üç değerlendirme programında timeout görüldü; aynı sırada tarayıcı
kontrolü de çalışıyordu. Bu yüzden aynı kaynak/seed/bütçeyle tarayıcı ve pytest
koşuları olmadan tekrar yapıldı. Üstteki tablo yalnızca bu ayrı tekrarı gösterir.
İki koşunun toplam maliyeti 480 eğitim / 576 değerlendirmedir.

Kaynak SHA-256: `1ba6a74c8c4a16bdcff2970bf099f708bc2f8d0a0ba4b43e21eaaa4a302c83ae`.
Ham rapor: `data/runs/arithmetic-python-isolated/report.json`.
