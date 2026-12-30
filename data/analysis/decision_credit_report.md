# Program ödülünün tek tek kararlara etkisi

Önceki dokuz discovery koşusunun 2304 kendi programı ve 994 öz-pekiştirme adımı yeniden hesaplandı. Son endpoint ağırlık/baseline/sayaçları eşleşti. Yeni eğitim yok.

Serbest seçimler: 9524; zorunlu seçimler: 2228 (sıfır gradyan).
Başarılı programlardaki 1159 seçimin 155 tanesinin olasılığı toplam güncellemede azaldı.
Negatif advantage alan 8258 seçimin 990 tanesinin olasılığı arttı.
Program içi seçim çiftleri: 16151/27822 negatif gradyan iç çarpımı. İki operandlı ifade koşullarında ilk iki karar: 339/692.

## Yerel program değişiklikleri

İfade koşullarında 1536 program incelendi; 1288 başarısız. Başarısız programların 395 tanesi tek operand/işleç değişikliğiyle eğitim testlerini geçebiliyor.
Toplam yerel karşılaştırma: 2920; bütün alternatiflerin aynı puanı aldığı: 1105.
Başarısız programlarda yerel ağırlıklı alternatif ortalamasından iyi seçim: 400. Bunlardan negatif bölüm advantage alan: 395; gerçek olasılığı azalan: 387.

## Ölçümün anlamı ve sınırları

- Her kararın policy-gradient/entropy katkısı aynı toplam ödülle güncellenir. Ağırlık bileşenleri toplam gerçek adımı yeniden kurar; ilk derece log-olasılık etkileri türev ölçümüdür, sonlu softmax olasılık etkilerinin toplamı değildir.
- Aynı readout ağırlıklarını kullanan farklı kararlar birbirini güçlendirebilir veya azaltabilir. Başarılı programın toplam iz olasılığının artması her seçim olasılığının artmasını gerektirmez. Bu policy-gradient uygulamasında tek başına işaret hatası değildir.
- Yerel karşılaştırma yalnız operand/işleç ailesi içindedir ve kalan program sabittir. Değişen seçimden sonraki sinir aktivitesi yeniden üretilmedi; bu on-policy Q veya tarafsız karar advantage tahmini değildir. Yapısal alternatifler ve OUTPUT/STOP kapsam dışıdır.
- Alternatif puanlar yalnız eğitim testlerindendir. Kısmi test başarısı daha iyi puan alabilir; yerel avantaj doğru genel algoritma veya biyolojik nedensellik anlamına gelmez. Özellikle aynı puanlı alternatifler anlamlı kredi ayrımı sağlamaz.
- Görev etiketi, hedefler ve alternatif çözümler dış tanı içindir; actor girdisine veya eğitime verilmedi. İç connectome tekrar simüle edilmedi, önceden kaydedilmiş kendi nöral özellikleri kullanıldı. Ana model değiştirilmedi.

## Sonraki sınanabilir adım

İlk/ikinci operand kararları arasındaki ortak readout etkileşimini azaltan, görevden bağımsız karar konumuna göre readout ayrımı; eş parametreli kontrol, aynı eğitim bütçesi ve yanlış örnek/önceki beceri kontrolleriyle ayrı deney. Yerel alternatif puanları doğrudan eğitime taşınmamalıdır.
Ham kayıtlar `data/runs/decision-credit-study/`; kod/girdi SHA-256 kayıtları `provenance.json`.
