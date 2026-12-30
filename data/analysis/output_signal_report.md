# Çıkış ayrıntısı ve karar penceresi

Aynı MaleCNS alt ağı ve kullanıcı kaydının kopyası. Üç örnek seed’i; her konum/koşulda 240 heldout değerlendirmesi. Bunlar bağımsız beyin/eğitim tekrarları değildir. Sınıflandırıcı yalnız tanı içindir; politika bu görev etiketleriyle eğitilmedi.

| Pencere | Konum | yumuşak 8 | ham 8 | ham 32 | ham 64 | ham 128 | sıfır |
|---|---|---:|---:|---:|---:|---:|---:|
| 12 ms | 0 | 111/240 (46.2%) | 107/240 (44.6%) | 88/240 (36.7%) | 86/240 (35.8%) | 86/240 (35.8%) | 60/240 (25.0%) |
| 12 ms | 1 | 78/240 (32.5%) | 81/240 (33.8%) | 88/240 (36.7%) | 87/240 (36.2%) | 83/240 (34.6%) | 60/240 (25.0%) |
| 12 ms | 2 | 81/240 (33.8%) | 80/240 (33.3%) | 77/240 (32.1%) | 77/240 (32.1%) | 77/240 (32.1%) | 60/240 (25.0%) |
| 36 ms | 0 | 129/240 (53.8%) | 129/240 (53.8%) | 115/240 (47.9%) | 115/240 (47.9%) | 119/240 (49.6%) | 60/240 (25.0%) |
| 36 ms | 1 | 121/240 (50.4%) | 124/240 (51.7%) | 138/240 (57.5%) | 139/240 (57.9%) | 140/240 (58.3%) | 60/240 (25.0%) |
| 36 ms | 2 | 106/240 (44.2%) | 106/240 (44.2%) | 129/240 (53.8%) | 119/240 (49.6%) | 120/240 (50.0%) | 60/240 (25.0%) |

Konum 0 boş program; 1 INPUT sonrası; 2 INPUT/CONST_1 sonrası. Sabit önekler ölçüm içindir, doğru program gösterimi değildir. Bütün görevlerde stage ipucu ve geri bildirim aynıdır; yalnız verilen (x,y) örnekleri değişir.

## Yorumlama sınırları

- Grup sayısı sabit nöron sırasıyla belirlenir; hedef/etiketle nöron seçilmedi. Yeni özellikler yalnız ölçülen çıkış spike oranlarıdır. 128 nöron bu alt ağın seçilen çıkış hücreleridir, bütün beyin değildir.
- Ham 8/32/64/128 aynı sinyal dönüşümünü kullanır. Yumuşak 8 ayrıca eski kalibrasyon ölçeği ve doygunluk dönüşümünü kullanır; bu iki etki karıştırılmamalıdır.
- Sınıflandırıcı eğitim girdilerinde standartlaştırılmış ridge (alpha=1). Daha ayrıntılı özelliklerin bu sabit tanıda zayıf olması, nöronlarda hiç görev bilgisi bulunmadığını kanıtlamaz; sonlu veri ve sınıflandırıcıya bağlıdır.
- 36 ms koşulu, 12 ms sonucu görüldükten sonra eklenen takip ölçümüdür. Daha fazla simülasyon işi yapar; hesaplama bütçeleri eşit değildir. Heldout sonuçlarına göre alpha veya nöron sırası ayarlanmadı.
- Görev sınıflandırma doğruluğu Python üretim başarısı değildir. Ödülle öğrenim, önceki beceriyi koruma ve yanlış örnek kontrolü ayrı bir eğitim deneyinde sınanmalıdır. Yeni özellikler veya pencere canlı oturuma geçirilmedi.

## Denetim

Toplam 2880 karar penceresi ölçümü. Eşlenmiş görev/girdiler, süreler, grup ortalamalarının aynı popülasyon oranına dönmesi, sonlu özellikler, yeniden hesaplanan tanı sonuçları ve kaynak hash’leri geçti. Readout ağırlıkları ve güncelleme sayıları değişmedi.
Ham kayıtlar `data/runs/output-signal-study/` ve `data/runs/output-signal-long-study/`.
