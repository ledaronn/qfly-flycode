# QFly / FlyCode — Proje Durum Raporu

**Tarih:** 31 Aralık 2026
**Sürüm:** 0.1.0 (`pyproject.toml`)
**Test durumu:** tam suite `pytest -q --basetemp data/tmp/pytest-zvoltage-role-20261231` → **328 passed** (64,38 s)

## Güncel ek: gerçek-connectome pilotu

### 31 Aralık: 384 bölümlük karar-rolü ayrılmış (`pos 0` / `pos 1` / `pos 2+`) z-voltaj + halka tampon

- **Doğrulama:** tam suite **328 passed in 64.38s**;
  `data/analysis/zvoltage_role_tests.json`. Yeni birim test
  (`tests/test_zvoltage_role.py`) dahil. Sabit 200 güncellemeli kaynak kopyası
  üzerinde çalıştırıldı; canlı oturuma dokunulmadı.
- **Tasarım:** 3 seed (`7, 11, 23`), 384 eğitim/seed (**1152 eğitim, 1728
  halka-tampon replay adımı, 1248 değerlendirme**; 192 ara ve 384 son
  checkpoint). 128 çıktı nöronunun z-skor standartlaştırılmış voltajı karar
  konumuna göre 3 ayrı ağırlık bloğuna (`3×128 = 384` özellik + sabit bias `b'`)
  yönlendirildi; etkin olmayan rol blokları merkez değerde (`0` sapma) tutularak
  hem ileri geçişte hem gradyanda tam izole edildi.
- **Sonuç (384 bölüm, heldout gizli testler — ortak 128 z-voltaj ile karşılaştırma):**
  - **Explore (T=2, live):** yeni görevler **%18,1 → %22,2** (`16/72`: `6/24`
    artırma, `7/24` azaltma, `3/24` iki kat; `identity` `13/24`); `wrong`
    **%11,1**, `zero` **%5,6** (explore'da bile 2× nedensel fark).
  - **Greedy (argmax, live):** `iki kat` **3/24 (%12,5) → 5/24 (%20,8)**
    (`seed=7`'de **4/8 = %50**!); ancak 3× daha fazla parametreyi aynı 384
    bölümde bölmek `identity` (**17/24 → 12/24**) ile `artırma`/`azaltma`
    (**13/24 → 8/24**) başarısını düşürdü (yeni görevler **%29,2**, `wrong`
    **%11,1**, `zero` **%0,0**).
- **Teşhis:** Saf rol ayrımı `iki kat` (`2*x`) ve `explore` ayrımını artırdı,
  fakat paylaşılan 128 nöronluk temsili 3 bağımsız bloğa bölmek veri verimliliğini
  azalttı. Tüm 1152 eğitim + 1728 replay adımı 6/6 checkpoint'te **0.0** farkla
  doğrulandı; bias sabit (`bias_drift_l2 = 0.0`); 1 geçici worker timeout
  gözlendi. Canlı modele aktarım yapılmadı. Rapor:
  `data/analysis/zvoltage_role_report.md`, özet:
  `data/analysis/zvoltage_role_summary.json`.
- **Sıradaki aday:** Paylaşılan 128-nöron tabanını koruyup üzerine küçük bir
  rol-artığı (**shared + role residual** readout) veya paylaşılan 128-nöron
  z-voltajda hafif L2 düzenlileştirme + 512 bölüm sınaması.

### 29 Aralık (5): 384 bölümlük z-voltaj + görev başına 8 izlik halka tampon öz-pekiştirme

- **Doğrulama:** tam suite **327 passed in 80.45s**;
  `data/analysis/zvoltage_budget_tests.json`. Yeni birim test
  (`tests/test_zvoltage_budget.py`) dahil. Sabit 200 güncellemeli kaynak
  kopyası (`69f08a50ba0e20dffe354adf5b613f4b2cb651c3a7b97e2f8b972eadca4e9ff4`)
  üzerinde çalıştırıldı; canlı oturum dizinine dokunulmadı.
- **Tasarım:** 3 seed (`7, 11, 23`), kararlı `1x` MaleCNS connectome, 384
  eğitim/seed (**1152 eğitim, 1776 öz-pekiştirme adımı, 1248 değerlendirme**;
  192 ara ve 384 son checkpoint). Görev başına en fazla **8 kendi başarılı
  eğitim izi** halka tamponda (FIFO) tutulup her 4 bölümde round-robin
  pekiştirildi; bias sütunu bit-düzeyinde sabit (`freeze_bias=True`,
  `bias_drift_l2 = 0.0`).
- **Sonuç (384 bölüm, greedy argmax, heldout gizli testler — 0 timeout!):**
  - **`live`:** `identity` **17/24 (%70,8)**, `artırma` **13/24 (%54,2)**,
    `azaltma` **13/24 (%54,2)**, `iki kat` **3/24 (%12,5)** → yeni görevler
    **29/72 (%40,3)**, 4 görev toplamı **46/96 (%47,9)**; sabit çıktı **6/96**,
    yeni görevde `identity` davranışı **72/72'den 2/72'ye** indi!
  - **`zero`:** `identity` 24/24, yeni görevler **0/72 (%0,0)**, yeni görevde
    `identity` 72/72.
  - **`wrong`:** `identity` **3/24 (%12,5)**, `artırma` **2/24**, `azaltma`
    **5/24**, `iki kat` **0/24** → yeni görevler **7/72 (%9,7)**, 4 görev
    toplamı **10/96 (%10,4)** (yanlış örnek verildiğinde **4,6× düşüş**!).
  - **Her 3 seed'de 4 görev birden çözüldü:** `seed=7` (`5/8, 7/8, 6/8, 1/8`),
    `seed=11` (`7/8, 2/8, 4/8, 1/8`), `seed=23` (`5/8, 4/8, 3/8, 1/8`).
  - **Explore (T=2, 384):** `live` `identity 16/24`, yeni görevler **13/72
    (%18,1)** (`zero` %5,6, `wrong` %16,7); sabit çıktı 54/96 → 18/96.
- **Geçiş eşiği ve kalan darboğaz:** `learning_gain`, `interventions_below_live`,
  `no_timeouts` (`0` timeout!) tüm aşama/seçimlerde **geçti**. Yalnızca `iki kat`
  (`%12,5 < %25`) ve greedy `identity` (`%70,8 < %75`) nedeniyle tam geçiş
  eşiği kıl payı kaçtı. 1152 eğitim + 1776 replay adımı 6/6 checkpoint'te
  (192 ve 384) **0.0** farkla doğrulandı. Otomatik canlı model aktarımı
  yapılmadı. Rapor: `data/analysis/zvoltage_budget_report.md`, özet:
  `data/analysis/zvoltage_budget_summary.json`.
- **Sıradaki aday:** `iki kat` (`INPUT, INPUT, ADD`) 2. konumda `CONST_1`
  yerine `INPUT` seçmeyi gerektirdiği ve tek ortak readout tüm konumlarda
  çakıştığı için, **z-voltaj + halka tampon** üzerine **karar konumuna göre
  ayrı readout ağırlıkları** (`role_readout`: ilk karar / 2. operand / işleç)
  ekleyip `iki kat` (`>= %25`) ve `identity` (`>= %75`) eşiklerini birlikte
  geçip geçemediğini sınamak.

### 29 Aralık (4): nöron başına z-skor standartlaştırılmış 128 çıktı voltajı readout (ilk kontrollü görev ayrımı!)

- **Doğrulama:** tam suite **326 passed in 74.10s**;
  `data/analysis/zvoltage_replay_tests.json`. Yeni birim test
  (`tests/test_zvoltage_replay.py`) dahil. Sabit 200 güncellemeli kaynak
  kopyası (`69f08a50ba0e20dffe354adf5b613f4b2cb651c3a7b97e2f8b972eadca4e9ff4`)
  üzerinde çalıştırıldı; canlı oturum dizinine dokunulmadı.
- **Tasarım:** 3 seed (`7, 11, 23`), kararlı `1x` connectome, 192 eğitim/seed
  (**1152 eğitim + 1344 explore/greedy değerlendirme**). `raw_voltage_replay`
  (`sigmoid((v+70)/20)`, L2 std `0,276`) ile `z_voltage_replay` (aktif 98 çıktı
  nöronu için eğitim-kalibreli `(mean_v, std_v)` ile `sigmoid(clip((v-mean_v)/std_v, -6, 6))`,
  L2 std `1,944`) aynı başlangıç politikası (`b'` sabit bias, sıfır başlangıçlı
  128 ağırlık) ve aynı dengeli kendi-keşif öz-pekiştirme altında karşılaştırıldı.
- **Kritik dönüm noktası (proje tarihinde ilk kez `live > zero` VE `live > wrong`!):**
  - **Greedy (argmax) — `z_voltage_replay`:**
    - **`live`:** `identity` **21/24 (%87,5)**, `artırma` **8/24 (%33,3)**,
      `azaltma` **3/24 (%12,5)**, `iki kat` **2/24 (%8,3)** → yeni görevler
      **13/72 (%18,1)** (`raw_voltage_replay`: **0/72**).
    - **`zero`:** `identity` 24/24, yeni görevler **0/72 (%0,0)**.
    - **`wrong`:** `identity` **12/24**'e, yeni görevler **4/72 (%5,6)**'ya
      düştü (`artırma` 8→3, `azaltma` 3→1, `iki kat` 2→0).
    - Seed bazında: `seed=7` greedy `identity=8/8, artırma=4/8 (%50),
      azaltma=2/8 (%25), iki kat=1/8`; `seed=23` greedy `identity=5/8,
      artırma=4/8 (%50), azaltma=1/8, iki kat=1/8`; `seed=11` (yalnız 120
      replay adımıyla keşif geç kaldığı için) `identity=8/8`, yeni görevler 0/24.
  - **Explore (T=2) — `z_voltage_replay`:**
    - **`live`:** `identity` 11/24, `artırma` 7/24, `azaltma` 3/24, `iki kat`
      1/24 → yeni görevler **11/72 (%15,3)** (`raw`: **4/72 (%5,6)**);
      `zero` **4/72**, `wrong` **10/72**; sabit çıktı 52/96 → **31/96**.
    - `beats_raw=True`, `learning_gain=True`, `interventions_below_live=True`,
      `identity_retained=True`, `constants_not_increased=True`.
- **Geçiş eşiği durumu:** Henüz tam geçiş eşiği geçmedi (`new_task_threshold`
  azaltma ve iki kat için <%25; ayrıca `z_voltage_replay`'de 1 adet geçici
  worker timeout gözlendi). 1152 eğitim + bütün öz-pekiştirme adımları 6/6
  endpointte **0.0** farkla doğrulandı; bias sütunu bit-düzeyinde sabit kaldı
  (`bias_drift_l2 = 0.0`). Otomatik canlı model aktarımı yapılmadı. Rapor:
  `data/analysis/zvoltage_replay_report.md`, özet:
  `data/analysis/zvoltage_replay_summary.json`.
- **Sıradaki aday:** `z_voltage_replay` mekanizmasında (a) eğitim bütçesini
  artırarak (`320–384` bölüm/seed) `seed=11` gibi geç keşif yapan seed'lerin de
  4 görevin tamamını keşfedip pekiştirmesini sağlamak ve (b) tekil geçici
  timeout olmadan tüm 3 yeni görevde `>= %25` heldout + `live > zero/wrong` +
  `identity` koruma geçiş eşiğini sınamak.

### 29 Aralık (3): 128 çıktı nöronu eşik altı voltaj readout + merkezlenmiş sabit bias replay

- **Doğrulama:** tam suite **325 passed in 75.68s**;
  `data/analysis/voltage_replay_tests.json`. İki yeni birim test
  (`tests/test_voltage_replay.py`) dahil. Deney sabit 200 güncellemeli kaynak
  kopyası (`69f08a50ba0e20dffe354adf5b613f4b2cb651c3a7b97e2f8b972eadca4e9ff4`)
  üzerinde çalıştırıldı; canlı oturum dizinine dokunulmadı.
- **Tasarım:** 3 seed (`7, 11, 23`), kararlı `1x` connectome, 192 eğitim/seed
  (**1152 eğitim + 1344 explore/greedy değerlendirme**). `spike_centered_replay`
  (8 spike kanalı, 492 replay adımı) ile `voltage_centered_replay` (mevcut 128
  çıktı nöronunun `sigmoid((v - (-70))/20)` normalize eşik altı voltajı,
  sıfır başlangıçlı nöral ağırlıklar, aynı sabit ortalama-katlanmış başlangıç
  bias'ı `b'`, 578 replay adımı) karşılaştırıldı.
- **Sonuç:**
  - **Explore (T=2, live):** `voltage_centered_replay` yeni görevlerde
    `spike_centered_replay`'i geçti (**4/72 (%5,6)** vs **1/72 (%1,4)**;
    `2/24` artırma, `1/24` azaltma, `1/24` iki kat; `identity` 10/24 vs 8/24;
    sabit çıktı 52/96 vs 54/96). Ancak `explore / zero` ve `explore / wrong` da
    **4/72** verdi (live ile aynı).
  - **Greedy (argmax):** `voltage_centered_replay` `live`, `zero` ve `wrong`
    koşullarının tamamında birebir **24/24 identity, 0/72 yeni görev** üretti.
- **Ölçek teşhisi (neden voltaj sinyali bias'ı aşamadı?):** Kalibre 128 voltaj
  özelliğinde 98 nöron sıfır-dışı varyansa sahip olsa da `sigmoid((v+70)/20)`
  dönüşümünün standart sapması çok küçük kaldı (**ortanca 0,0147, ortalama
  0,0216, maks 0,0705**, toplam L2 std `0,276`). Bu nedenle 1.024 voltaj
  ağırlığının toplam L2 kayması (`0,80–0,92`) logit uzayında sabit başlangıç
  bias'ına (`~1,5–2,0`) kıyasla **~50–100× küçük** kaldı; oysa tanısal
  `ridge_probe` %74–83 başarısını **nöron başına z-skor standartlaştırma**
  (`(v - mean) / std`) ile elde etmişti.
- İki seçim koşulunda da geçiş eşikleri geçmedi; timeout 0. 1152 eğitim +
  bütün öz-pekiştirme adımları 6/6 endpointte **0.0** farkla doğrulandı.
  Otomatik canlı model aktarımı yapılmadı. Rapor:
  `data/analysis/voltage_replay_report.md`, özet:
  `data/analysis/voltage_replay_summary.json`.
- **Sıradaki aday:** mevcut 128 çıktı nöronu voltajını eğitim ayrımında
  etiketsiz ölçülen `(mean_v, std_v)` ile **nöron başına standartlaştırarak**
  (`sigmoid((v - mean_v) / std_v)`, aktif nöronlar için birim varyanslı ölçek)
  voltaj sapmalarının sabit başlangıç bias'ıyla aynı büyüklükte logit üretebildiği
  koşulu aynı 3 seed ve `live`/`zero`/`wrong` kontrollerinde sınamak.

### 29 Aralık (2): çıktı nöronu voltajı ve LIF kazanç kalibrasyon taraması

- **Doğrulama:** tam suite **323 passed in 79.91s**;
  `data/analysis/gain_voltage_probe_tests.json`. Yeni birim test
  (`tests/test_gain_voltage_probe.py`) dahil. Ana checkpoint/latest hashleri
  tam suite sonrasında tekrar doğrulandı
  (`data/analysis/gain_voltage_probe_live_integrity.json`);
  `verified_after_full_suite=true`, mevcut **200 bölüm / 200 güncelleme**
  korunuyor.
- **Tasarım:** Salt-okunur kalibrasyon taraması
  (`experiments/gain_voltage_probe.py`, 3 seed `1701, 1702, 1703`, konum başına
  240 ayrık heldout örnek, `scale=30.0` için `1x, 2x, 4x, 8x`). Mevcut 128
  çıktı nöronunun kendi eşik altı membran voltajı (`output_8_voltage` ve
  `output_128_voltage`) ile yüksek sinaptik kazancın kararlılığı ve sinyal
  iletimi ölçüldü.
- **Kritik bulgu:**
  - **Mevcut kararlı `1x` (`scale=30.0`) rejiminde:** 128 çıktı nöronundan
    yalnız 8'i ateşlerken **71'i değişen eşik altı membran voltajı taşıyor**.
    Hiç yeni nöron, etiketli seçim veya duyusal kestirme eklemeden mevcut
    çıktı nöronlarının eşik altı voltajında heldout görev ayrımı:
    - `smooth_8` (mevcut spike): **%46,2 / %32,5 / %33,8**
    - `output_8_voltage` (8 havuz voltajı): **%58,3 / %60,0 / %52,9**
    - `output_128_voltage` (128 çıktı nöronu voltajı): **%74,2 / %83,3 / %77,1**
  - **Yüksek kazanç (`2x, 4x, 8x`) elendi:** `2x`'ten itibaren ağ kararsız
    (`stable_all=False`, pencere başına ortalama spike 259,9 → 1603,6 →
    7274,7 → 15310,9) ve `output_128_voltage` ayrımı bozuluyor (%74,2 → %51,2 →
    %40,0 → %39,6).
- Bu tanısal tarama kod üretim başarısı değildir; aktör eğitilmedi ve ana canlı
  model değiştirilmedi. Rapor: `data/analysis/gain_voltage_probe_report.md`,
  özet: `data/analysis/gain_voltage_probe_summary.json`.
- **Sıradaki aday (gerçek öğrenme deneyi):** Kararlı `1x` connectome'u hiç
  değiştirmeden, **mevcut 128 çıktı nöronunun normalize eşik altı voltajını**
  (merkezlenmiş, `include_bias=True`, sabit başlangıç bias'ı + kendi-keşif
  öz-pekiştirme ve/veya ödüllü eğitimle) okuyan 128-özellikli readout'u mevcut
  8-kanallı spike readout ile eşlenmiş eğitim bütçesi, `explore`/`greedy` ve
  `live`/`zero`/`wrong` kontrollerinde karşılaştırmak.

### 29 Aralık: 10.000 nöronluk MaleCNS alt ağında görev sinyali taraması

- **Doğrulama:** tam suite **322 passed in 108.73s**;
  `data/analysis/connectome_signal_probe_tests.json`. Üç yeni birim test
  (`tests/test_connectome_signal_probe.py`) dahil. Ana checkpoint/latest
  hashleri tam suite sonrasında tekrar doğrulandı
  (`data/analysis/connectome_signal_probe_live_integrity.json`);
  `verified_after_full_suite=true`, mevcut **200 bölüm / 200 güncelleme**
  korunuyor.
- **Tasarım:** Salt-okunur tanısal tarama (`experiments/connectome_signal_probe.py`,
  ağırlık/connectome güncellenmedi; 3 seed `1701, 1702, 1703`, konum başına 240
  ayrık heldout örnek, `relative_v2`, 36 ms yerleşme + 12 ms karar penceresi).
  464 girdi ve 128 çıktı nöronunun tamamını dışlayan **9.408 iç ara nöron**
  üzerinde spike oranları ve **eşik altı membran voltajı** (`engine.voltage`)
  tarandı; bütün seçim ve ölçekleme yalnız eğitim ayrımında yapıldı.
- **Kritik bulgu (eşik altı tıkanma ve ölü çıktı havuzu):**
  - 128 çıktı nöronundan yalnız **8–9 tanesi** ateşliyor (119–120'si tamamen
    sessiz). `smooth_8` heldout ayrımı %46,2 / %32,5 / %33,8; `output_128`
    %35,8 / %34,6 / %32,1.
  - 9.408 iç ara nörondan yalnız **215–222'si** eşiği (`-50 mV`) geçip spike
    üretiyor (tanısal üst sınır `internal_spike_f_128` %59,6 / %65,8 / %52,5).
  - Buna karşılık **1.588–1.646 iç ara nöron** değişen **eşik altı membran
    voltajı** taşıyor ve bu voltajda görev ayrımı çok güçlü:
    - `internal_voltage_f_8` (yalnız 8 iç nöron): **%85,4 / %92,5 / %90,4**
    - `internal_voltage_f_32`: **%87,1 / %93,3 / %88,3**
    - `internal_voltage_f_128`: **%85,4 / %91,2 / %95,0**
    - (Karşılaştırma: girdi üst sınırı `input_464` %79,2 / %78,8 / %85,0; şans
      `zero` %25,0; etiketsiz `internal_voltage_var_128` %52,1 / %53,3 / %53,8.)
- **Yorum:** Gerçek MaleCNS connectome'u, 3 girdi/çıktı örneğini sinapslar
  üzerinden doğrusal olmayan biçimde birleştirip iç ara nöronlarda **%85–95**
  doğrusal ayrılabilir görev temsili üretiyor; ancak bu sinyal mevcut LIF
  kazancında **eşik altında (`< -50 mV`) sıkıştığı** ve 128 çıktı nöronundan
  yalnız 8'i ateşlediği için spike tabanlı 8 kanallı readout'a ulaşamıyor.
  Bu tanısal ölçüm kod üretim başarısı değildir; aktör eğitilmedi ve ana canlı
  model değiştirilmedi. Rapor: `data/analysis/connectome_signal_probe_report.md`,
  özet: `data/analysis/connectome_signal_probe_summary.json`.
- **Sıradaki aday:**
  1. Mevcut 128 çıktı nöronunun kendi **eşik altı voltajını** ve farklı sinaptik
     kazanç (`scale`) / eşik ayarlarında iç sinyalin çıktı nöronlarına spike
     olarak geçip geçmediğini ölçen hızlı kalibrasyon taraması;
  2. Ardından etiketsiz seçilmiş aktif/yüksek-voltajlı okuma tabakası (veya
     eşik altı voltaj + spike readout) ile gerçek ödüllü eğitim + `live`/`zero`/
     `wrong` kontrolleri.

### 28 Aralık (3): kendi-keşif öz-pekiştirme + merkezlenmiş sabit bias

- **Doğrulama:** tam suite **319 passed in 61.15s**;
  `data/analysis/centered_replay_tests.json`. Yeni `test_centered_replay.py`
  dahil. Ana checkpoint/latest hashleri tam suite sonrasında tekrar doğrulandı
  (`data/analysis/centered_replay_live_integrity.json`);
  `verified_after_full_suite=true`, mevcut **200 bölüm / 200 güncelleme**
  korunuyor.
- **Tasarım:** `flycore/self_imitation.py` içindeki `reinforce_success` fonksiyonu
  `readout.freeze_bias` bayrağına uyacak şekilde güncellendi. 3 seed, 192
  eğitim/seed (**1152 eğitim + 1344 explore/greedy değerlendirme**) ile
  `trainable_replay` (açık bias + kendi-keşif öz-pekiştirme, 674 ek adım) ve
  `centered_replay` (sabit bias + merkezlenmiş nöral sapmalar + kendi-keşif
  öz-pekiştirme, 492 ek adım) karşılaştırıldı.
- **Sonuç:**
  - **`trainable_replay / greedy`:** `live` `identity=2/24`, `double=24/24`;
    `zero` `identity=0/24`, `double=24/24`; `wrong` `identity=0/24`,
    `double=23/24`. Öz-pekiştirme global bias'ı (`bias_drift_l2` 2,24–2,89)
    `identity` alışkanlığından global `double` alışkanlığına çevirdi; örneklere
    bakmadan her göreve `2*x` üretti.
  - **`centered_replay / greedy`:** 492 öz-pekiştirme adımına ve büyük nöral
    ağırlık değişimine (`neural_drift_l2` 0,83–2,24) rağmen, bias yolu kapatılınca
    (`bias_drift_l2 = 0.0`) yeni görevler **0/72** (`explore` **1/72**) kaldı;
    `live` `identity=18/24`, `wrong` `identity=22/24`.
- **Kesin teşhis:** Ödül şekillendirme, baseline, karar penceresi, kısa geçmiş,
  etkileşim terimleri, rol ayrımı, greedy seçim, bias dondurma, merkezleme ve
  öz-pekiştirme sistematik olarak elendi. Darboğaz readout öğrenme kuralında
  değil, **readout öncesi 8 kanallı nöral temsildedir** (4. kanal tamamen ölü:
  `mean=0, std=0`; 6. ve 7. kanallar neredeyse sabit). Mevcut 8 havuzlu sabit
  projeksiyon 4 aritmetik görevi doğrusal olarak ayıracak sinyali taşımıyor.
- İki seçim koşulunda da geçiş eşikleri geçmedi; timeout 0. 1152 eğitim + bütün
  öz-pekiştirme adımları 6/6 endpointte **0.0** farkla doğrulandı. Ana canlı
  modele aktarım yapılmadı. Rapor: `data/analysis/centered_replay_report.md`,
  özet: `data/analysis/centered_replay_summary.json`.
- **Sıradaki aday (readout öncesi nöral temsil teşhisi):** 10.000 nöronluk
  MaleCNS alt ağının **içinde** görev örneklerini ayıran sinyalin nerede
  yaşadığını ölçen tanısal bir tarama (mevcut 8 çıktı havuzu vs 128 bireysel
  çıktı nöronu vs ağ içindeki en yüksek varyanslı aktif nöron alt kümeleri
  üzerinde heldout doğrusal ayrılabilirlik) ve buna göre ölü/sabit havuzları
  değiştiren daha zengin okuma tabakası veya yerel giriş-ara plastisite tasarımı.

### 28 Aralık (2): merkezlenmiş (sıfır-ortalamalı) nöral readout eğitimi

- **Doğrulama:** tam suite **318 passed in 63.76s**;
  `data/analysis/centered_readout_tests.json`. Üç yeni merkezleme birim testi
  (`tests/test_centered_readout.py`) dahil. Ana checkpoint/latest hashleri tam
  suite sonrasında tekrar doğrulandı
  (`data/analysis/centered_readout_live_integrity.json`);
  `verified_after_full_suite=true`, mevcut **200 bölüm / 200 güncelleme**
  korunuyor.
- **Tasarım:** `flycore/readout.py` içine `activity_center` ve başlangıç
  politikasını birebir koruyan `center_around(mu)` eklendi ($W_\text{init}\mu$
  sabit bias sütununa katlanır). Merkez vektörü $\mu$ yalnız eğitim ayrımında
  32 etiketsiz ön bölümde (122 karar adımı) ölçüldü:
  `[0.0861, 0.3314, 0.2828, 0.1311, 0.0, 0.2473, 0.4383, 0.4549]`.
  İki koşulda da `freeze_bias=True` sabit tutuldu; 3 seed, **768 eğitim +
  1344 değerlendirme** (`explore` T=2 ve `greedy` argmax; `live`/`zero`/`wrong`).
- **Sonuç:**
  - **Explore (T=2, live):** yeni görevler iki koşulda da **1/72 (%1,4)**;
    `identity` `uncentered` 7/24 → `centered` 8/24; sabit çıktı 55/96 → 56/96.
  - **Greedy (argmax, live):** yeni görevler iki koşulda da **0/72**; `identity`
    22/24 → 18/24; yeni görevde identity davranışı **59/72 → 43/72**, sabit çıktı
    15/96 → 35/96.
  - **Sıfır / yanlış örnek kontrolleri:** `centered / greedy / zero` (`a = mu`,
    yalnız sabit $b'$) 24/24 identity ve 72/72 yeni görevde identity üretti;
    merkezleme örtük ortalama-bias kestirmesini gerçekten zayıflattı
    (`neural_drift_l2` 0,32–0,45 → 0,17–0,32), fakat `centered / greedy / wrong`
    hâlâ 16/24 identity ve 42/72 yeni görevde identity verdi.
- **Darboğaz tanısı:** Eğitim içi keşif `centered` koşulunda `identity` 34/96,
  yeni görevler toplam **3/288 (%1,0)** (`1/96` artırma, `1/96` azaltma, `1/96`
  iki kat). Açık bias dondurma + nöral merkezleme sonrası bile 128 bölümlük
  dengeli bütçede 5 komutluk aritmetik programlar neredeyse hiç keşfedilmediği
  için policy-gradient readout'a pozitif sinyal ulaşmıyor.
- İki seçim koşulunda da geçiş eşikleri geçmedi; timeout 0. 768 kendi-iz
  güncellemesi 6/6 endpointte **0.0** farkla doğrulandı. Ana canlı modele aktarım
  yapılmadı. Rapor: `data/analysis/centered_readout_report.md`, özet:
  `data/analysis/centered_readout_summary.json`.
- **Sıradaki aday:** yeni görevlerdeki **keşif / ödül darboğazını** doğrudan
  hedeflemek (ör. daha uzun keşif bütçesi veya kontrollü kendi-keşif/ödül
  dengesiyle `x+1`/`x-1`/`2*x` için yeterli pozitif örnek üretilip üretilemediğini,
  aynı anda `identity` koruması ve `wrong`-örnek kontrolünü ölçmek).

### 28 Aralık: sabit bias / yalnız nöral readout eğitimi

- **Doğrulama:** tam suite **315 passed in 59.21s**;
  `data/analysis/frozen_bias_tests.json`. Üç yeni `freeze_bias` birim testi
  (`tests/test_frozen_bias.py`) dahil. Ana checkpoint/latest hashleri tam suite
  sonrasında tekrar doğrulandı (`data/analysis/frozen_bias_live_integrity.json`);
  `verified_after_full_suite=true`, mevcut **200 bölüm / 200 güncelleme**
  korunuyor.
- **Sonuç:** üç seed, aynı 200 güncellemeli başlangıç politikası (`include_bias=True`,
  başlangıç bias sütunu ileri geçişte korunur), **768 eğitim + 1344 değerlendirme**
  (`explore` T=2 ve `greedy` argmax; `live`/`zero`/`wrong` kontrolleri).
  `frozen_bias` koşulunda bias sütunu eğitim boyunca bit-düzeyinde sabit kaldı
  (`bias_drift_l2 = 0.0`), yalnız nöral ağırlıklar güncellendi (`neural_drift_l2`
  0,32–0,45). `trainable_bias` koşulunda bias 0,60–0,82 L2 kaydı.
- **Explore (T=2, live):** yeni görevler `trainable_bias` **3/72 (%4,2)**,
  `frozen_bias` **1/72 (%1,4)**; `identity` 6/24 → 7/24; sabit çıktı 45/96 → 55/96.
- **Greedy (argmax, live):** yeni görevler iki koşulda da **0/72**; `identity`
  `trainable_bias` 24/24, `frozen_bias` 22/24; yeni görevde identity davranışı
  72/72 → 59/72, sabit çıktı 0/96 → 15/96.
- **Kritik bulgu (sıfır ve yanlış örnek kontrolleri):** `frozen_bias` koşulunda
  nöral aktivite sıfırlandığında (`greedy / zero`) `identity` **22/24'ten 0/24'e**
  düştü (96/96 sabit çıktı), oysa `trainable_bias / greedy / zero` hâlâ 16/24
  `identity` üretti. Yani bias'ı dondurmak `identity` davranışını gerçekten nöral
  ağırlıklara taşıdı. Fakat `frozen_bias / greedy / wrong` hâlâ **22/24** `identity`
  ve **64/72** yeni görevde `identity` verdi: nöral çıktı vektörü pozitif ortalamalı
  olduğu (`[0, 1]`) ve eğitimde neredeyse yalnız `identity` (+1) ödül ürettiği
  (`36/96` vs yeni görevler `4/288`) için nöral ağırlıklar kendi ortalama aktivitesi
  üzerinden yine göreve kör bir `identity` alışkanlığı (örtük bias) oluşturdu.
- İki seçim yöntemi için de geçiş eşikleri başarısız; timeout 0. Ana canlı modele
  aktarım yapılmadı. `data/analysis/frozen_bias_summary.json` ve
  `data/analysis/frozen_bias_report.md` üretildi; kod/kaynak hashleri, başlangıç
  programlarının eşleşmesi, 768 kendi-iz güncellemesinin yeniden hesabı (6/6
  endpoint farkı **0.0**), değişmeyen connectome ve gizli worker sonuçları
  doğrulandı.
- **Sıradaki aday:** nöral çıktı özelliklerini görevler arası ortak ortalamadan
  arındırmak (**merkezlenmiş / sıfır-ortalamalı nöral readout özellikleri** veya
  örtük ortalama-bias baskılaması) ve/veya yeni aritmetik görevlerin eğitim içi
  keşif darboğazını (4–8/288 vs identity 36–42/96) aşan kontrollü bir koşulu
  (`live`/`zero`/`wrong` ve `identity` koruma kontrolleriyle) sınamak.

### 6 Ekim: keşif ve kararlı komut seçimi değerlendirmesi

- **Doğrulama:** tam suite **312 passed in 57.23s**;
  `data/analysis/selection_evaluation_tests.json`. Yeni seçim ve restore/
  kaynak korunması testleri dahil. Ana checkpoint/latest hashleri tam suite
  sonrasında tekrar doğrulandı; `verified_after_full_suite=true`. README ve
  canlı laboratuvar belgesinin güncel test sayısı/bağlantıları güncellendi.
- **Sonuç:** 1728 karşılaştırma bölümü (576 eski + 1152 yeni), ayrıca 24 restore
  kontrolü tamamlandı; **0 yeni eğitim**. Original identity explore 6/24,
  cool 21/24, greedy 24/24; distance 8/24 → 21/24 → 24/24. Yeni görevler
  explore original 3/72, distance 1/72; cool/greedy iki modelde de **0/72**.
- Greedy normal ve yanlış örneklerde bütün yeni görevlere identity programı
  verdi (**72/72**). Nöral çıktı sıfırlandığında identity original 16/24,
  distance 8/24'e düştü; nöral sinyal eski beceriyi destekliyor, fakat görev
  örneklerini değiştirerek doğru yeni işleme geçiş gösterilmedi. Daha kararlı
  seçim hem eski beceriyi görünür kılıyor hem yanlış alışkanlığı güçlendiriyor.
  Bu yeni öğrenme/genel Python başarısı değildir.
- Cool/greedy için bütün geçiş eşikleri başarısız; timeout bütün koşullarda 0.
  Ana canlı ayar/model değiştirilmedi. `data/analysis/selection_evaluation_summary.json`
  ve `selection_evaluation_report.md` üretildi; kod/girdi hashleri, aynı görev/
  örnekler, eski explore dosyalarıyla tam eşleşme, 24 restore programı ve gizli
  yürütme sonuçları doğrulandı. Tam suite deney sonrası geçti.
- README ve canlı laboratuvar belgesine seçim yöntemi karşılaştırması eklendi.
  Sıradaki aday: aynı başlangıç politikasında bias öğrenmesini sabitleyip yalnız
  nöral readout ağırlıklarını eğiten koşulu mevcut yöntemle karşılaştırmak.
  Amaç genel identity eğilimi yerine görev örneklerine duyarlı seçimin gelişip
  gelişmediğini ölçmek; gizli test/sıfır/yanlış örnek/eski beceri kontrolleri,
  aynı eğitim bütçesi ve iki seçim yöntemiyle değerlendirme gerekli.
- `data/analysis/selection_evaluation_live_integrity.json`: ana latest ve
  SHA-256 `69f08a50ba0e20dffe354adf5b613f4b2cb651c3a7b97e2f8b972eadca4e9ff4`
  doğrulandı; mevcut **200 bölüm / 200 güncelleme** korunuyor.
- İki yeni test geçti (`pytest-selection-smoke-20261006`, 2 passed in 5.71s).
  Değerlendirme `data/runs/selection-evaluation-study/` altında başladı;
  ağır tam suite bitişte çalıştırıldı ve geçti.
- `experiments/summarize_selection_evaluation.py`: eski explore dosyalarıyla
  tam eşleşme, ilk dört restore programı, kaynak/kod/endpoint hashleri, sabit
  güncelleme sayacı, eşlenmiş örnek/kontroller ve gizli sonuçların tekrar
  yürütülmesini denetler. Sabit çıktı ve yeni görevde identity davranışı
  kaydedilir; her eğitim/seçim koşulunun eşiği ayrı raporlanır. Gizli test
  sonuçlarıyla ayar seçimi, tekrar eğitim veya başarı genellemesi yapılmaz.
- `experiments/selection_evaluation_study.py`: son original/distance eğitim
  kayıtlarının altı 8 özellikli endpoint'ini kaynak model kopyasına yükler;
  nöron IDs/CSR/topoloji/ağırlıklar/scale/condition/bias/sayaç/RNG doğrulanır.
  Program/simülasyon resetlenir; bu tam canlı oturum geri yükleme değildir.
- Önceden sabit seçim koşulları: explore sıcaklık 2 (eski ölçümler), cool
  sıcaklık 0,5 (örnekleme), greedy en yüksek izinli olasılık (sabit tie-break).
  Aynı 32 dengeli görev örneğinde live/sıfır/yanlış örnek kontrolleri. Gizli
  testlerle ayar seçimi/eğitim yapılmaz; görev etiketi actor girdisine eklenmez.
- 576 eski explore değerlendirmesi tekrar kullanılacak; her endpoint'in ilk
  dört normal programı yeniden yürütülerek restore doğrulanacak (24 ek kontrol).
  Yeni cool/greedy değerlendirmeleri 1152; toplam karşılaştırma 1728 bölüm,
  ayrıca 24 restore kontrolü. Yeni eğitim ve otomatik model aktarımı yok.
- Her değerlendirme ayrı kopyada; ağırlıklar/baseline/update/connectome sabit,
  greedy RNG'yi kullanmaz. Kaynak/kod/endpoint/önceki ölçüm SHA-256 kayıtları.
- `tests/test_selection_evaluation.py`: izinli argmax, tie-break, sıcaklık
  etkisi, greedy'nin RNG/eligibility kullanmaması. `tests/test_python_world.py`:
  graph-matching endpoint yükleme, tekrarlanabilir greedy, kaynak modelin
  ağırlık/RNG/voltaj/baseline/sayaçlarının korunması ve farklı graph reddi.

### 5 Ekim: çıktı uzaklığıyla sınırlı ödül şekillendirme

- **6 Ekim doğrulaması:** tam suite **310 passed in 55.97s**;
  `data/analysis/distance_reward_tests.json`. Üç reward testi ve gerçek
  öğrenme/feedback entegrasyon testi dahil. Ana checkpoint/latest hashleri
  tam suite sonrasında tekrar doğrulandı; `verified_after_full_suite=true`.
  README ve canlı laboratuvar belgesinin test sayısı/bağlantıları güncellendi.
- **6 Ekim sonucu:** üç seed, **768 eğitim + 672 değerlendirme** tamamlandı.
  Yeni görevler original **3/72 (%4,2)**, distance **1/72 (%1,4)**; identity
  6/24'ten 8/24'e çıktı. Gizli ortalama mutlak hata 1578,99 → 2296,90; ortalama
  yakınlık 0,2196 → 0,2162. Sabit çıktı 45/96 → 43/96; yeni görevlerde identity
  davranışı 29/72 → 31/72. Hata/yakınlık ölçümü de iyileşmedi; geçiş eşiği
  başarısız. Yanlış örnek yeni görev başarısı 2/72 ile normalden yüksek;
  timeout iki koşulda 0. Ana modele aktarım yapılmadı.
- `data/analysis/distance_reward_summary.json` ve `distance_reward_report.md`
  üretildi. Gerçek worker sonuçları, bonus aralığı (0..0,05), yanlış ödüllerin
  negatif kalması, aynı başlangıç programları/eşlenmiş örnekler/kontroller,
  kaynak/kod hashleri ve değişmeyen connectome doğrulandı. Kendi izlerinden
  yeniden hesaplanan altı endpoint ağırlık farkı **0**, baseline/sayaçlar eşleşti.
- Tam suite deney sonrası geçti; README/canlı laboratuvar belgesine sonuç
  ve rapor bağlantısı eklendi. Eğitimde keşfedilen yeni doğru programlar
  original 8/288, distance 11/288; bunların son testte kalıcı kullanımı
  gösterilmedi. Eğitimde keşif sayısı son politika başarısı yerine geçmez.
- Sıradaki aday: kayıtlı endpoint'lerde ağırlıkları değiştirmeden, geniş keşif
  sıcaklığı ile greedy/düşük sıcaklıkta değerlendirmeyi karşılaştırmak.
  Girdiler/kontroller eşlenmeli, RNG/ağırlıklar korunmalı; görevi örnekten
  öğrenme ile keşif gürültüsü ayrılmalı. Bu bir değerlendirme adımıdır,
  eğitim veya canlı model terfisi değildir.
- `data/analysis/distance_reward_live_integrity.json`: kaynak/latest aynı;
  SHA-256 `69f08a50ba0e20dffe354adf5b613f4b2cb651c3a7b97e2f8b972eadca4e9ff4`;
  ana model **200 bölüm / 200 güncelleme** olarak korunuyor.
- `tests/test_python_world.py`: şekillendirilmiş ödülün gerçek eğitim
  advantage'ına ve sonraki gözlemin önceki-ödül kanalına ulaşması; ayrı gizli
  değerlendirmenin world.evaluation/geri bildirimini değiştirmemesi için test.
- Üç yeni test geçti (`pytest-distance-reward-smoke-20261005`, 3 passed in
  1.73s). Eğitim `data/runs/distance-reward-study/` altında tamamlandı; tam suite
  eğitim bitince çalıştırıldı ve geçti.
- `experiments/summarize_distance_reward.py`: bonus/ceza formülleri ve worker
  sonuçlarını doğrular, 768 kendi-iz güncellemesini yeniden kurar; aynı gizli
  girdilerde hata/yakınlık, sabit çıktı ve yeni görevde identity davranışını
  dış ölçüm olarak kaydeder. Bunlar actor eğitimi veya başarı yerine geçen
  ölçümler değildir. Kaynak/kod hashleri ve kontrol eşleşmeleri denetlenir.
- `worlds/distance_reward.py`: yalnız çalışan yanlış programlarda eğitim
  testlerinin ortalama `1/(1+|çıktı-hedef|)` yakınlığı kadar, en fazla +0,1
  bonus. Yanlış program negatif kalır; tam başarı 1, geçersiz/timeout/çıktısız
  cezalar korunur. Gizli değerlendirme daima eski ödülle yapılır. Yeni
  evaluator ayrı araştırma sınıfıdır; canlı PythonEvaluator değiştirilmedi.
- `experiments/distance_reward_study.py`: üç seed, original/distance, aynı
  kaynak ve sekiz nöral özellik, 128 eğitim/seed; 16 önce/32 sonra/32 sıfır/32
  yanlış örnek. Toplam 768 eğitim/672 değerlendirme. Role ayrımı kullanılmaz,
  global baseline ve aynı exploration/ifade müfredatı korunur. Shaped reward
  mevcut önceki-ödül nöral geri bildirimine de girer; bu yalnız gradyan değil
  bütün ödül pipeline müdahalesidir. Kendi trace ve gerçek worker çıktıları kayıtlı.
- Geçiş eşiği önceden: her yeni görev >=%25, original ve kendi öncesini geçme,
  normalin sıfır/yanlış kontrolü geçmesi, identity korunması, sabit çıktı
  oranının artmaması, timeout olmaması. Otomatik model aktarımı yok.
- `tests/test_distance_reward.py`: yakın/uzak puan ayrımı, tam başarı/gizli
  evaluator aynı kalması, invalid/çıktısız/timeout cezaları, kısmi yanlış
  çıktının negatif kalması (1/5/32 test), bonus sınırı ve kaynak korunması.

### 5 Ekim: karar konumuna göre readout ayrımı

- **Doğrulama:** tam suite **306 passed in 55.64s**;
  `data/analysis/role_learning_tests.json`. İki birim testi ve entegrasyon testi
  dahil. Ana checkpoint/latest hashleri tam suite sonrasında tekrar doğrulandı;
  `role_learning_live_integrity.json` içinde `verified_after_full_suite=true`.
  README ve canlı laboratuvar belgesinde güncel tam test sayısı/bağlantıları.
- **Sonuç:** üç seed, **768 eğitim + 768 değerlendirme** tamamlandı. Identity
  shared **6/24 (%25)**, roles **12/24 (%50)**; yeni görevler iki koşulda da
  **3/72 (%4,2)** (artırma 0/24, azaltma 2/24, iki kat 1/24). Roles sıfır
  sinyalde yeni görev 4/72, yanlış örnekte 2/72, swap'ta 3/72. Kontrollerin
  tamamını geçme/yeni görev eşiği başarısız; eski beceri korundu, yeni görev
  gelişimi gösterilmedi. Timeout iki koşulda da 0. Ana modele aktarım yok.
- `data/analysis/role_learning_summary.json` ve `role_learning_report.md`
  üretildi. Altı endpoint'in kendi kaydedilmiş seçimlerinden yeniden kurulan
  ağırlık farkı **0**, baseline/sayaçlar eşleşti. Shared blok eşitliği, aynı
  başlangıç programları ve örnekler, yönlendirme/bias/özellik normu kapsamı,
  sonlu 8×19 ağırlıklar, değişmeyen connectome ve gizli yürütme sonuçları denetlendi.
- Tam suite deney sonrasında geçti. README ve canlı laboratuvar belgesine
  yeni karşılaştırma sonucu ve rapor bağlantısı eklendi.
- Sıradaki aday: çalışan ama yanlış sonuç veren programlarda düz negatif
  puanın oluşturduğu ayrım kaybını azaltmak için yalnız eğitim testlerindeki
  çıktı-hedef uzaklığını kullanan sınırlı reward shaping karşılaştırması.
  Başarı/validlik/timeout ayrımı korunmalı; sabit çıktıya kaçış, sıfır/yanlış
  örnek ve eski beceri kontrolleriyle sınanmalı. Karar ayrımı tek başına yeni
  aritmetik öğrenimini çözmedi; varsayılan canlı yöntem yapılmadı.
- `data/analysis/role_learning_live_integrity.json`: deney sürerken kaynak ve
  latest SHA-256 `69f08a50ba0e20dffe354adf5b613f4b2cb651c3a7b97e2f8b972eadca4e9ff4`
  doğrulandı; ana model **200 bölüm / 200 güncelleme** olarak korunuyor.
- İki birim testi ve gerçek Python worker ile kısa entegrasyon testi geçti
  (`pytest-role-router-smoke-20261005`, 1 passed in 5.85s). Eğitim
  `data/runs/role-learning-study/` altında tamamlandı; ağır tam suite sonrasında.
- `experiments/summarize_role_learning.py`: her kayıtlı 18 özellik/maske/seçim
  üzerinden 768 güncellemeyi tekrar kurup endpoint ile karşılaştıran denetçi.
  Özellik normları, pozisyon/maske kapsamı, shared blok eşitliği, son kapalı bias,
  kaynak/kod hashleri, eşlenmiş kontroller ve gizli testlerin tekrar yürütülmesi
  ayrıca denetlenir. Bu yeniden hesaplama ayrı eğitim değildir.
- `flycore/role_readout.py`: ilk karar ve sonraki kararlar için ayrı dokuzluk
  özellik blokları (sekiz nöral ölçüm + bias). Görev etiketi kullanılmaz;
  karar konumu reset/decode ile izlenir. Eski ağırlık/baseline/sayaçlar kopyalanır,
  başlangıç komut olasılıkları korunur. Ortak kontrol iki blokta √2 ölçeklemeyle
  aynı olasılığı ve özellik normunu sağlar; iki koşulda 8×19 tensor. Kontrol
  blokları redundant/tied, ayrı koşulda konum bilgisi eklenir; etkin kapasite
  eşitliği iddia edilmez. Norm kırpma dinamiği karar ayrımıyla değişebilir.
- Sıfır sinyal kontrolünde yalnız nöral kanallar kapanır, konuma yönlendirilen
  bias korunur. Ayrı koşulda başlıkları değiştirme kontrolü de ölçülür; nöral
  dinamikler değişmez. 18 özellikte son global bias kapalıdır, bloğa bağlı bias
  açıktır. Bunlar araştırma endpoint'idir, canlı oturum checkpoint'i değildir.
- `experiments/role_learning_study.py`: üç seed, shared/roles, 128 eğitim,
  16 önce/32 sonra/32 sıfır/32 yanlış örnek; roles için 32 ek swap kontrolü.
  Toplam 768 eğitim/768 değerlendirme, aynı kaynak/örnekler, global baseline,
  12 ms karar/36 ms bekleme, öz-pekiştirme yok. Her kendi kararının özellik,
  pozisyon, maske ve seçimi kaydedilir; gizli testler eğitimde kullanılmaz.
- Geçiş eşiği önceden: her yeni görev >=%25, shared ve kendi öncesini geçme,
  normalin sıfır/yanlış/swap kontrollerini geçmesi, identity koruması, timeout
  olmaması. Otomatik aktarım yok; ana modelin kaydı korunur.
- `tests/test_role_readout.py` ve `tests/test_python_world.py`: ilk dağılım ve
  özellik normu eşitliği, bias/sayaç korunması, zıt karar gradyanlarının ayrımı,
  reset/trace pozisyonları ve değerlendirmede kaynak politika/RNG korunması.

### 5 Ekim: program içindeki kararlara ödül dağılımı

- **Doğrulama:** tam suite **303 passed in 73.99s**;
  `data/analysis/decision_credit_tests.json`. Dört yeni test koşulu geçti.
  README ve canlı laboratuvar belgesi rapor/güncel test bağlantılarıyla güncellendi.
- `data/analysis/decision_credit_live_integrity.json`: latest yolu, ana kaydın
  SHA-256 değeri ve **200 bölüm / 200 güncellemesi** değişmedi; tam suite
  sonrasında tekrar doğrulandı. Yeni eğitim veya ağırlık aktarımı yapılmadı.
- **Sonuç:** 2304 program ve 994 öz-pekiştirme adımı yeniden hesaplandı;
  dokuz endpoint ağırlık farkı **0**, baseline/sayaçlar eşleşti. Serbest seçim
  9524, zorunlu sıfır gradyanlı seçim 2228. Başarılı programların 1159 serbest
  seçiminin **155** tanesinde gerçek olasılık azaldı; negatif advantage alan
  8258 seçimin 990'ında olasılık arttı. Bu tek başına gradyan işaret hatası
  değildir: ortak readout'ta farklı kararlar birbirini etkiler.
- İki operandlı ifadelerin ilk iki kararı arasında **339/692** negatif gradyan
  iç çarpımı bulundu. İfade koşullarında 1536 programın 1288'i başarısız;
  **395** tanesi tek operand/işleç değişikliğiyle eğitim testlerini geçiyor.
  2920 yerel karşılaştırmanın 1105'inde tüm alternatifler aynı puanı aldı.
  Başarısız programlardaki 400 yerel olarak daha iyi puanlı seçimin 395'i
  negatif bölüm advantage aldı, 387'sinin gerçek olasılığı azaldı. Yerel puan,
  kısmi eğitim testi başarısı olabilir; doğru genel algoritma kanıtı değildir.
- `experiments/summarize_decision_credit.py`: kaynak/girdi hashleri, tekil dokuz
  koşu, toplam 994 replay, gradyan simetrisi, adım/toplam olasılık etkileri,
  zorunlu karar sıfırları ve yerel müdahale kapsamının denetimi. Raporlar
  `data/analysis/decision_credit_summary.json` ve `decision_credit_report.md`;
  ham kayıtlar `data/runs/decision-credit-study/`, provenance kod/girdi hashleri.
- Teste KL geri çekmesi koşulu da eklendi; norm kırpma ve KL ölçeğiyle adım
  ayrıştırması birlikte sınanıyor. Tam suite deney sonrası geçti.
- Sıradaki aday: görevden bağımsız karar konumuna göre readout ayrımı ile
  operand kararları arasındaki etkileşimi ölçmek; eş parametreli kontrol ve
  gizli test/sıfır sinyal/yanlış örnek/eski beceri ölçümleri gerekli. Yerel
  alternatif puanları doğrudan actor eğitimine aktarılmaz.
- `flycore/decision_credit.py`: her kayıtlı seçimin policy-gradient ve entropy
  katkısını hesaplayan tanı katmanı. Toplam bileşenler norm kırpma/KL ölçeği
  dahil gerçek ağırlık adımını yeniden kurar. Karar gradyanları arasındaki
  çarpımlar, kendi/diğer kararların ilk derece log-olasılık etkisi ve gerçek
  sonlu adım etkisi ayrılır; ilk derece tahmini gerçek olasılık değildir.
- `experiments/decision_credit_study.py`: eski discovery kayıtlarındaki 2304
  kendi programını ve öz-pekiştirme adımlarını sırayla yeniden hesaplar,
  endpoint eşleşmesi arar. İfade koşullarında aynı stack/grammar biçimini
  koruyan tek operand/işleç değişikliklerini eğitim testlerinde değerlendirir.
  Kalan program sabittir; sonraki nöral durumlar yeniden simüle edilmez.
  Görev adı/hedefler yalnız dış analizdedir; alternatifler eğitime verilmez.
  OUTPUT/STOP ve yapısal değişiklikler bu yerel karşılaştırmaya dahil değildir.
- `tests/test_decision_credit.py`: adım ayrıştırması, sonlu farkla ilk derece
  türev, zıt kararların katkı iptali, zorunlu sözdizimi sıfır gradyanı, yalnız
  eğitim testleriyle yerel karşılaştırma, maske kapsamı ve kaynak korunması.
- Bu adım tanısal çalışmadır; yeni eğitim ve canlı model aktarımı yoktur.

### 5 Ekim: görev bazında ödül referansı

- **Doğrulama:** tam suite **299 passed in 53.38s**;
  `data/analysis/task_critic_tests.json`. İki critic birim testi ve gerçek
  eğitim/değerlendirme entegrasyon testi dahil. README ve canlı laboratuvar
  belgesine deney sonucu/rapor bağlantıları ve güncel test sayısı eklendi.
- **Sonuç:** üç seed, toplam **768 eğitim + 672 değerlendirme** tamamlandı.
  Yeni görevlerde global **3/72 (%4,2)**, per_task **2/72 (%2,8)**; artırma
  iki koşulda da 0/24. Identity global 6/24, per_task 4/24. Per_task yanlış
  örnekte yeni görev başarısı 4/72 ile normalden yüksek; kontrol geçmedi.
  Geçiş eşiği başarısız, timeout iki koşulda da 0. Ayrı reward referansı tek
  başına güvenilir öğrenmeyi sağlamadı; ana modele aktarım yapılmadı.
- `data/analysis/task_critic_summary.json` ve `task_critic_report.md` üretildi.
  Kaynak/kod hashleri, başlangıç programları, eşlenmiş örnekler, 768 güncellemenin
  baseline/advantage hesapları, critic başına 32 görev sayacı, endpoint baseline,
  sonlu 8×9 readout ve değişmeyen connectome doğrulandı. Gizli sonuçlar tekrar
  yürütüldü; ölçüm dosyaları `data/runs/task-critic-study/` altında.
- `data/analysis/task_critic_live_integrity.json`: kaynak SHA-256 hâlâ
  `69f08a50ba0e20dffe354adf5b613f4b2cb651c3a7b97e2f8b972eadca4e9ff4`;
  latest yolu ve ana modelin **200 bölüm / 200 güncellemesi** korundu.
- Sıradaki aday çalışma: toplam program ödülünün farklı komut kararlarına
  dağıtımını ve görevler arası actor etkileşimini denetlemek. Görev bazında
  referans başarısız olduğu için varsayılan yöntem yapılmaz; daha uzun/kapsamlı
  kod hedefinden önce örnekten doğru aritmetik program üretimi geliştirilmelidir.
- `tests/test_task_reward_reference.py`: bağımsız görev ortalamaları, baseline'ın
  komut dağılımına girmemesi, geçersiz güncellemede durum korunması; iki birim
  testi geçti. Kayan nokta için test karşılaştırması toleranslı yapıldı.
- `tests/test_python_world.py`: dört dengeli görevin gerçek eğitim döngüsünde
  ayrı referansları güncellemesi ve değerlendirmede critic/politika/RNG'nin
  korunması için entegrasyon testi eklendi; deney sonrası tam suite geçti.
- `experiments/summarize_task_critic.py`: kaynak/kod hashleri, eşlenmiş örnekler,
  baseline/advantage dizileri, critic sayaçları, sabit connectome, endpoint ve
  gizli test sonuçlarının tekrar yürütülmesiyle denetim/rapor üretimi.
- Eğitim `data/runs/task-critic-study/` altında başladı. Eğitimden önceki baseline
  kaydı global durumda mevcut değer, görev bazında gerçek güncelleme metrikleri
  olarak tutulur; world.reset ile değişen görevin eski etiketi kullanılmaz.
- `flycore/task_reward_reference.py`: araştırma critic’i, her görev için ayrı
  hareketli ödül ortalaması. Başlangıç eski global baseline, oran aynı %5.
  Actor girdileri ve readout boyutu değişmez; ağırlıklar ödülle güncellenir.
  Görev adı yalnız program bittikten
  sonraki reward-reference seçimi için kullanılır. Başarı/ceza miktarı değişmez.
- `experiments/task_critic_study.py`: aynı model kopyası, üç seed, global/per_task,
  128 eğitim/seed; önce 16, sonra 32 test ve 32’er eşlenmiş sıfır/yanlış örnek.
  Sekiz ölçülmüş çıkış, göreli kodlama, 12 ms/36 ms bekleme, ifade müfredatı ve
  exploration ortak. Öz-pekiştirme yok; teacher program veya görev etiketi
  actor’a verilmez. Critic baseline/counts ayrıca `critic.json` içinde saklanır.
- Geçiş eşiği önceden: her yeni görev >=%25, global ve kendi eğitim öncesini
  geçme, canlı sinyalin sıfır/yanlış örnek kontrolünü geçmesi, identity koruması,
  timeout olmaması. Ana kayda otomatik aktarım yok; critic endpoint’i araştırma
  dosyasıdır, mevcut canlı oturuma doğrudan yükleme yapılmaz.

### 5 Ekim: ödülün komut seçimlerine etkisi

- `flycore/reward_diagnostics.py`: ajanın kaydedilmiş kendi seçim/nöral izinden
  gradyanı RNG kullanmadan yeniden kurar. Readout’un kopyasında gerçek güncelleme,
  entropy kapalı, yalnız entropy, yalnız bias ve yalnız nöral ağırlık müdahaleleri
  ölçülür. Ana readout değişmez; karşı-olgusal kopyalar eğitime verilmez.
- Puan/baseline/advantage, seçilen komut olasılıkları, iz log-olasılığı ve
  güncellemenin diğer görevlerin sabit başarılı izlerine etkisi kaydedilir.
  Bias/nöral etkiler ayrı müdahalelerdir; olasılık etkileri toplamsal pay değildir.
- `experiments/reward_credit_study.py`: önceki discovery deneyindeki 2304
  programın kayıtlı izlerini ve 994 ek öz-pekiştirme adımını aynı sırayla tekrar
  hesaplar. İlk başarılı eğitim izleri sonradan seçilen dış ölçüm panelidir;
  gelecekteki izler politikaya öğretim olarak verilmez. Son ağırlık/baseline/
  sayaçların eski endpoint ile eşleşmesi zorunludur; yeni eğitim yoktur.
- `tests/test_reward_diagnostics.py`: pozitif/negatif adım yönü, kaynak
  readout’un korunması, negatif mutlak puanın pozitif göreli advantage ile
  pekişmesi ve diğer sabit izde rekabet; zorunlu sözdiziminde sıfır adım ve
  yasak kayıtlı seçim/NaN puanda atomik davranış.
- `experiments/summarize_reward_credit.py`: puan/baseline ilişkisi, olasılık
  değişimleri, sonlu/norm sınırlı adımlar ve görevler arası sabit panel ölçümü.
  Göreli ödül, mutlak ceza, bias normu ve gerçek genelleme ayrımları raporlanır;
  tanıdan otomatik actor düzeltmesi yapılmaz.
- Tekrar hesaplama tamamlandı: **2304 program / 994 ek pekiştirme adımı**,
  dokuz koşunun endpoint ağırlık farkı **0**; baseline/sayaçlar da aynı.
  Yeni eğitim **0**. 329 başarılı programın kendi izini zayıflatan güncelleme **0**.
- 1975 başarısız programın **23** tanesinde negatif reward / pozitif advantage;
  gerçek adımda başarısız iz olasılığı **21**, entropy kapalı tanıda **23** kez
  arttı. Bu normal göreli ödül davranışı tek başına hata değildir; düşük
  başarının tamamını bu nadir durum açıklamaz. Üretim algoritması değiştirilmedi.
- Başarılı güncellemelerin diğer görevlerin sabit doğru izlerine etkisi
  **442/741 azalma**, **299/741 artma**. Identity başarısı sonrası increment
  doğru izinde **180/246** azalma; increment başarısı sonrası identity izinde
  **31/34** azalma. Görevler arası ortak ağırlık etkisi gözlendi, fakat bunlar
  posthoc sabit iz ölçümleri; taze program başarısı veya kalıcı unutma kanıtı değil.
- Bias sütununun adım kare normundaki medyan payı **%51,5**; olasılık etkisinin
  payı olarak sunulmaz. `data/analysis/reward_credit_report.md`,
  `reward_credit_summary.json`; ham `data/runs/reward-credit-study/`.
- `data/analysis/reward_credit_live_integrity.json`: ana kaynak hash’i aynı,
  **200 bölüm / 200 güncelleme** korunuyor. Tanı kopyaları ana dosyaya yazılmadı.
- Tam suite **296 passed in 52.80s**, `data/analysis/reward_credit_tests.json`.
  README ve canlı laboratuvar belgesi mutlak/göreli ceza ve sabit iz/genelleme
  ayrımını içeriyor. Sonraki aday: yalnız critic’in görev bazında ödül istatistiği,
  görev adı actor girdisine eklenmeden ve eşlenmiş eğitim/yanlış örnek/koruma
  kontrolleriyle sınanmalı. Bu tanıdan otomatik model düzeltmesi yapılmadı.
- `data/runs/reward-credit-study/provenance.json`: tekrar hesaplama sonrası
  kullanılan tanı kodu ve özgün training/replay/endpoint dosyalarının SHA-256
  kaydı; kayıt zamanı açıkça `recorded_after_reproduction` olarak işaretlendi.

### 5 Ekim: nöral bağlam ve mevcut sinyal etkileşimi

- `flycore/neural_interactions.py`: 24 nöral geçmiş özelliğine mevcut×ilk
  karar sinyalinin 64 çarpımını ekleyen 88 özellikli araştırma readout’u.
  Görev etiketi, ham gözlem veya doğru komut eklenmez; yalnız ölçülen sinyaller.
  Eş boyutlu `self` kontrolü mevcut×mevcut çarpımları kullanır; her iki koşulda
  ilk/önceki nöral geçmiş vardır, yalnız çarpımın eş sinyali değişir.
- Eski ağırlık/bias/baseline/sayaç korunur, yeni sütunlar sıfırdır. Program
  başlangıcında geçmiş sıfırlanır. Sıfır kontrolü tüm 88, etkileşimi-kapat
  kontrolü yalnız son 64 özelliği kapatır. Ana canlı model değiştirilmez.
- `experiments/interaction_signal_study.py`: mevcut sabit önekli kayıtlar,
  aynı eğitim/heldout ve sabit ridge alpha=1 ile dış tanı; actor eğitimi değildir.
- `experiments/interaction_learning_study.py`: üç seed, self/context, 128
  eğitim/seed; önce 16, sonra 32 test ve eşlenmiş 32’er sıfır/yanlış örnek;
  context adayında 32 etkileşimi-kapat testi. Ortak 12 ms/36 ms bekleme,
  ifade müfredatı, signed reward ve exploration; öz-pekiştirme yok.
  Geçiş eşiği baştan yazıldı: her yeni görev >=%25, kontrol ve kendi öncesini
  geçme, müdahalelerde düşüş, identity koruma ve timeout olmaması. Terfi otomatik değil.
- Dış tanı: konum 0 history/self/context **111/118/118**, konum 1
  **132/123/126**, konum 2 **121/120/108** (her biri /240). Etkileşimler
  bu sabit tanıda belirgin, tutarlı üstünlük göstermedi. Eğitim karşılaştırması
  ayrı ölçümdür; olumlu sonuç varsayılmadan tamamlanır.
- `tests/test_neural_interactions.py`: çarpımların yalnız mevcut/ilk ölçümden
  gelmesi, özellik sınırları, alias olmaması ve program sıfırlaması.
  `tests/test_python_world.py`: 88 boyuta geçişte eski politika/bias/sayaç
  koruması, tüm-sinyal/yalnız-etkileşim müdahalesi ve salt okunur değerlendirme.
- `experiments/summarize_interaction_learning.py`: aynı başlangıç programları,
  kod/kaynak hash’leri, eşlenmiş görev/kontroller, gerçek süre ve sayaçlar,
  değişmeyen connectome ve sonlu 8×89 ağırlıklar; gizli Python sonuçlarını
  yeniden yürütme. Başarısız eşikler ve tanı/öğrenme ayrımı da rapora girer.
- Tam ölçüm tamamlandı: **768 eğitim / 768 değerlendirme**, üç seed.
  Self ve context son testte aynı: identity **9/24**, artırma **2/24**,
  azaltma **1/24**, iki kat **1/24**; yeni görevler **4/72 (%5,6)**.
  Ek bağlam çarpımları bu sınırlı eğitimde üstünlük sağlamadı.
- Context müdahaleleri: yeni görevlerde sıfır **2/72**, yanlış örnek **4/72**,
  etkileşimi kapatma **3/72**. Yanlış örnek kontrolü ve yeni görev >=%25 eşiği
  geçmedi. Identity kontrolle aynı, timeout **0**. Ana modele geçirilmedi.
- Denetim geçti: başlangıç programları aynı, bütün görev/girdi/kontrol sıraları
  eşlenmiş, süre/sayaçlar doğru, 8×89 ağırlıklar sonlu, connectome matrisi
  kaynakla aynı ve gizli sonuçlar tekrar yürütmeyle doğrulandı.
  `data/analysis/interaction_learning_report.md`, `interaction_learning_summary.json`;
  ham kayıtlar `data/runs/interaction-learning-study/`.
- `data/analysis/interaction_learning_live_integrity.json`: ana kaynak hash aynı;
  **200 bölüm / 200 güncelleme** korunuyor. Canlı model 8 özellikli kaldı.
- Tam suite **293 passed in 55.22s**, `data/analysis/interaction_learning_tests.json`.
  README ve canlı laboratuvar belgesi yeni katmanın ölçümünü ve sınırlarını içerir.
  Sonraki öncelik: ödül/ceza güncellemelerinin hangi komut seçimlerini
  güçlendirdiğini ve görevler arasında nasıl etki yaptığını ölçmek; daha zengin
  nöral temsil bu koşuda tek başına güvenilir aritmetik beceri sağlamadı.

### 5 Ekim: nöral geçmiş deneyinin tamamlanması

- Oturum kesildiğinde altı eğitim koşusu ve normal/sıfır/yanlış örnek testleri
  tamamlanmıştı; yalnız son seed’in geçmiş-kapat kontrolü eksikti.
- `experiments/recover_history_evaluation.py`: kaynak/kod hash’lerini ve
  endpoint’in grafiğini doğrular, readout ağırlık/baseline/sayacını ve parametreleri
  aynı araştırma adaptörüne yükler. Yalnız eksik kontrolü tamamlar; eğitim tekrar
  edilmez. Kurtarılan adayın normal değerlendirmesini kayıtlı program/sonuçlarla
  eşleştirerek 32 ek doğrulama yapar; bunlar deney bütçesinden ayrı kaydedilir.
- `tests/test_python_world.py`: araştırma endpoint’inin genişletilmiş ağırlık,
  baseline ve sayaçlarını yeniden kurma, kaynak readout’u koruma ve farklı
  connectome matrisiyle endpoint yüklemeyi reddetme testi.
- Kurtarma tamamlandı: **0 yeniden eğitim**, yalnız seed 23/history için eksik
  32 geçmiş-kapat testi. Endpoint’ten yeniden üretilen 32 normal program/sonuç
  eski kayıtla aynı. `data/runs/history-learning-study/recovery.json`;
  ek 32 doğrulama ana 768 değerlendirmeye dahil edilmedi.
- Nihai sonuç: nöral geçmişin yeni görev toplamı **4/72**, eş boyutlu tekrar
  kontrolü **3/72**. Identity **13/24 → 7/24**; artırma **2/24 → 2/24**,
  azaltma **0/24 → 1/24**, iki kat **1/24 → 1/24**.
- History adayında sıfır sinyal **1/72**, yanlış örnek **4/72**, geçmişi kapatma
  **3/72**. Yanlış örnek başarısı düşmedi; yeni görev >=%25 ve identity koruması
  eşikleri geçmedi. Nöral geçmiş tanıda görev bilgisini korudu, fakat bu sınırlı
  eğitimde güvenilir ve dengeli kod becerisine dönüşmedi. Ana modele geçirilmedi.
- Denetim geçti: kaynak/kod ve dış tanı kaynak hash’i, başlangıç programlarının
  eşitliği, örnek/kontrol sıraları, gerçek tick sayısı, sonlu 8×25 ağırlıklar,
  sayaçlar ve yeniden yürütülen gizli sonuçlar. Bütün koşullarda timeout **0**.
  `data/analysis/history_learning_report.md`, `history_learning_summary.json`.
- `data/analysis/history_learning_live_integrity.json`: ana kaynak hash’i aynı;
  son kullanıcı dalında **200 bölüm / 200 güncelleme** korunuyor. Araştırma
  readout’u 24 özellikli, canlı model 8 özellikli olarak kaldı; doğrudan yükleme yok.
- Tam suite **291 passed in 54.38s**, `data/analysis/history_learning_tests.json`.
  README ve canlı laboratuvar belgesi bağlam adaptörü, sonuçlar ve kesintiden
  kurtarmayı açıklar. Sonraki öncelik: nöral görev bağlamını mevcut komut durumuyla
  birlikte değerlendiren readout’u sınamak; yalnız doğrusal geçmiş eklemek bu
  koşuda güvenilir ve dengeli aritmetik öğrenimi için yeterli görünmüyor.

### 3 Ekim: program içinde nöral geçmiş

- `flycore/neural_history.py`: yalnız ölçülen sekiz nöral özellikten mevcut,
  önceki ve ilk karar sinyalini saklayan 24 özellikli araştırma adaptörü.
  Geçmiş her programda sıfırlanır; görev/ödül/ham gözlem eklenmez. Sıfır-sinyal
  kontrolü tüm 24 özelliği kapatır, LIF dinamiklerini değiştirmez.
- Readout genişletme eski sekiz ağırlık ve bias’ı aynen taşır; yeni sütunlar
  sıfırdır, baseline/güncelleme sayacı korunur. Yeni program başında araştırma
  izi sıfırlanır; ana kullanıcının yarım programı veya kaydı değiştirilmez.
- Eş boyutlu kontrol `repeat`: mevcut sinyal üç kez tekrarlanır, geçmiş yoktur.
  Böylece 24 ağırlık sütunuyla öğrenme kapasitesi/optimizasyon etkisi, geçmiş
  kullanımından ayrılır. İlk karar sinyali sabitlenir; bu genel biyolojik bellek
  veya programlar arası görev hafızası iddiası değildir.
- `experiments/history_signal_study.py`: önceki aynı 12 ms ölçüm kayıtlarında
  aynı eğitim/heldout ayrımı ve sabit ridge tanısıyla mevcut/tekrar/geçmiş
  karşılaştırması. Etiketler yalnız dış tanı içindir, politika eğitimine girmez.
- Tanı tamamlandı: ilk kararda her temsil **111/240**; konum 1 mevcut/tekrar
  **78/240**, geçmiş **132/240 (%55)**; konum 2 mevcut/tekrar **81/240**,
  geçmiş **121/240 (%50,4)**. `data/analysis/history_signal_summary.json`.
  Önceki kararın sinyali ayrımı iyileştirdi; bu ödülle kod öğrenimi değildir.
- `experiments/history_learning_study.py`: aynı kaynak kopyasından üç seed,
  history/repeat 24 özellik, 128 eğitim/seed; önce 16, sonra 32 program.
  32’er sıfır/yanlış örnek ve history adayında ayrıca geçmiş kanallarını kapatma
  kontrolü. Ortak 12 ms karar/36 ms ilk bekleme; yalnız bağlam temsilinin etkisi.
  Yeni sütunlar sıfır, ilk politika korunur; öz-pekiştirme kapalı.
  Geçiş eşiği önceden yazıldı: yeni görevlerde >=%25, kontrol ve eğitim öncesini
  geçme, identity koruması, timeout olmaması. Otomatik terfi yok.
- `tests/test_neural_history.py`: sinyallerin kopyalanması, ilk/önceki karar
  sırası, bölüm sınırı ve geçersiz girişte atomik davranış; genişletmede eski
  ağırlık/bias/olasılık/baseline/sayaç ve KL ayarlarının korunması, yeni boyutta
  ödülle güncelleme. `tests/test_python_world.py`: gerçek simülasyon adaptörü,
  sıfır/geçmişi-kapat kontrolü ve salt okunur değerlendirmede bağlamın korunması.
- `experiments/summarize_history_learning.py`: ilk politikaların eşit program
  üretmesi, 24 özellikli sonlu ağırlıklar, gerçek tick/sayaçlar, eğitim/gizli
  sonuç ayrımı ve tüm eşlenmiş kontroller denetlenir. Gizli sonuçlar tekrar
  yürütülür; boyut/bellek/optimizasyon ve tanı/öğrenme ayrımı raporda açıklanır.
- Son öğrenme raporuna önceki dış tanının konum bazında 8/24 özellikli tablosu
  da eklenir; dış sınıflandırıcı başarısı gerçek Python üretiminden ayrı gösterilir.

### 3 Ekim: karar penceresiyle ödülle öğrenme

- `experiments/window_learning_study.py`: 12/36 ms karar pencereleri, aynı
  kullanıcı kaydından üç seed’li eşlenmiş ödülle eğitim. Her koşul/seed 128
  eğitim, önce 16 ve sonra 48 test; 48’er sıfır-sinyal ve yanlış örnek kontrolü.
  Kontroller son testle aynı görev/girdi ve RNG başlangıcını kullanır.
- Ortak göreli kodlama, yumuşak sekiz çıkış, 36 ms ilk bekleme, ifade müfredatı,
  sıcaklık/entropy ve signed reward sabit. Yalnız karar penceresi değişir.
  Öz-pekiştirme kapalı; hazır çözüm veya görev etiketi politikaya verilmez.
  Zorunlu OUTPUT/STOP sözdizimi yardımı olarak ayrılır. Program bütçesi eşit,
  nöral simülasyon süreleri eşit değildir. Gerçek spike/tick sayıları kaydedilir.
- Eşik önceden yazıldı: her yeni görev >=%25 gizli başarı; 36 ms yeni görevlerde
  12 ms’yi ve kendi eğitim öncesini geçmeli; canlı sinyal eşlenmiş sıfır/yanlış
  kontrolü geçmeli; identity korunmalı; timeout olmamalı. Otomatik terfi yok.
  Ana model değiştirilmez; araştırma endpoint’i tam canlı oturum kaydı değildir.
- Ön koşu erken durduruldu: kullanılan eski başarı özetleyicisi eğitimde
  `hidden_success=null` satırlarına uygun değildi. Eğitim ve gizli değerlendirme
  başarılarını ayıran yerel özetleyici eklendi. Eksik koşu sonuç sayılmadı,
  `data/runs/window-learning-study/aborted.json` ile korunuyor; tam ölçüm
  `data/runs/window-learning-study-final/` altında temiz kopyadan başlıyor.
- `tests/test_python_world.py`: 12/36 ms koşullarında gerçek tick formülü,
  eşlenmiş görev örnekleri ve yanlış örnek kontrolü; değerlendirmede ebeveyn
  ağırlık/RNG/LIF/sayaçlarının korunması. Eğitimde gizli sonuç null iken doğru
  sayım ve kontrol koşullarında eğitim/yanlış bütçe reddi de sınanır.
- `experiments/summarize_window_learning.py`: kod/kaynak hash’leri, gerçek
  simülasyon işi, eşlenmiş örnek/RNG protokolü, eğitim ve gizli sonuç ayrımı,
  sayaç ve ağırlık sonluluğu; gizli sonuçları yeniden yürütme. Eşik başarısız
  olsa da bütün koşullar raporlanır; ana modeli otomatik değiştirmez.
- Öğrenme raporu yeni görevlerin eğitim öncesi/sonrası ve eşlenmiş kontrol
  oranlarını ayrı özetler; önceki tanısal sınıflandırma artışının Python
  öğreniminde artış anlamına gelmediğini açıklar.
- Tam deney bitti: üç seed × iki pencere, **768 eğitim / 960 değerlendirme**.
  12 → 36 ms gizli başarı: identity **11/36 → 17/36**, artırma **0/36 → 1/36**,
  azaltma **4/36 → 2/36**, iki kat **2/36 → 3/36**. Yeni görevler her iki
  koşulda **6/108 (%5,6)**; uzun pencere toplu üstünlük göstermedi.
- 36 ms’de yeni görevlerin eğitim öncesi başarısı **0/36**, eğitim sonrası
  **6/108**; eşlenmiş sıfır kontrolü **3/108**, yanlış örnek **7/108**.
  Eğitimde artış ve identity koruması var, fakat yeni görev eşiği/12 ms’yi geçme/
  yanlış örnek kontrolü başarısız. Ana modele terfi yapılmadı. Tanısal ayrımın
  artması bu koşuda güvenilir aritmetik öğrenimine dönüşmedi.
- Denetim geçti: kaynak/kod hash’leri, tam eşlenmiş görev örnekleri, sayaç ve
  gerçek süreler, sonlu 8×9 ağırlıklar, yeniden yürütülen gizli sonuçlar.
  Gerçek simülasyon işi kısa **70.536 tick**, uzun **149.112 tick**; timeout **0**.
  `data/analysis/window_learning_report.md`, `window_learning_summary.json`;
  ham sonuçlar `data/runs/window-learning-study-final/` altında.
- `data/analysis/window_learning_live_integrity.json`: ana kaynak SHA-256 aynı;
  **200 bölüm / 200 güncelleme** korunuyor. Canlı karar penceresi 12 ms olarak kaldı.
- Tam suite **287 passed in 64.61s**, `data/analysis/window_learning_tests.json`.
  README ve canlı laboratuvar belgesi ölçüm/kontrol sonuçlarını içeriyor.
  Sonraki öncelik: komutlar boyunca görev bağlamını taşıyan kısa nöral geçmişin
  readout’a katkısını sınamak; yalnız son pencereyi uzatmak yeterli görünmüyor.

### 3 Ekim: çıkış ortalamalarında görev bilgisinin kaybı

- Önceki deneyde yanlış örnek kontrolü geçmedi. Yeni ölçüm, mevcut sekiz
  çıkış ortalamasının 128 ölçülen çıkış nöronundaki görev bilgisini kaybedip
  kaybetmediğini ayırır; ana canlı politika ve kullanıcı kaydı değiştirilmez.
- `flycore/neural_features.py`: aynı son spike penceresinden görevden bağımsız
  sabit nöron sırasıyla 1/4/8/16 grup/popülasyon; toplam 8/32/64/128 özellik.
  Ham gözlem, görev etiketi veya ödül bu özelliklere eklenmez. Ölçülen pencere,
  grup sayısı ve spike sayıları doğrulanır; dinamikler ve öğrenme değiştirilmez.
- `experiments/output_signal_study.py`: üç örnek seed’i, ayrık eğitim/heldout
  girdileri, her split için 20 eşlenmiş dört-görev grubu ve üç karar konumu.
  Göreli kodlama, 36 ms ilk bekleme ve 12 ms pencereler bütün koşullarda aynı.
  Mevcut yumuşak sekiz özellik, daha ayrıntılı spike oranları ve sıfır kontrolü
  aynı ölçümlerde karşılaştırılır. Tanısal ridge sınıflandırıcısı yalnız eğitim
  verisinde ölçeklenir/fit edilir, alpha=1 önceden sabittir. Görev etiketleri ve
  sabit önekler ajana eğitim gösterimi olarak verilmez. Politika öğrenimi yoktur.
- `tests/test_neural_features.py`: ölçülen popülasyon ortalamasının korunması,
  nöron sırası ve salt okunur özellik çıkarımı, geçersiz pencere/grup reddi;
  tanısal sınıflandırıcının ayrı girdiler ve sıfır sinyal davranışı.
- İlk 12 ms ölçümünde daha ayrıntılı çıkışlar belirgin iyileşme sağlamadı.
  Buna dayanarak ikinci, açıkça ayrı bir tanısal koşul eklendi: karar penceresi
  36 ms; diğer girdiler, grup sırası ve örnek seed’leri aynı. `--decision-ms`
  yalnız 12 veya 36 kabul eder. Bu takip deneyi ilk koşul görüldükten sonra
  seçildi; süre/hesaplama maliyeti ilk koşuldan yüksek ve öğrenme kanıtı değildir.
- `experiments/summarize_output_signal.py`: aynı görev/girdi sırasını iki pencere
  koşulunda denetler; süre, özellik sınırları ve grup ortalamalarını doğrular;
  eğitimde ölçeklenen tanı sonuçlarını ham kayıtlardan tekrar hesaplar.
  İlk örnek sonucu sonrası seçilen uzun pencere ve sınıflandırıcı sınırlamaları
  raporda açıkça ayrılır. Görev ayrımı kod üretim başarısı olarak sunulmaz.
- İki koşul tamamlandı: toplam **2880 karar penceresi**. Mevcut yumuşak sekiz
  özellikte tanısal ayrım, 12 → 36 ms ile konum 0 **111/240 → 129/240**
  (%46,2 → %53,8); konum 1 **78/240 → 121/240** (%32,5 → %50,4);
  konum 2 **81/240 → 106/240** (%33,8 → %44,2). Sıfır kontrolü %25.
  Üç seed aynı beynin farklı örnek dizileridir; bağımsız eğitim tekrarları değildir.
- Daha ayrıntılı ham çıkışlar 12 ms’de belirgin iyileşmedi. 36 ms’de konum 1
  ham 8 ile **124/240**, ham 128 ile **140/240**; konum 2 ham 8 **106/240**,
  ham 32 **129/240**. Bu sınırlı tanı, bütün konumlarda üstün yeni temsil veya
  doğru Python üretimi kanıtı değildir; mevcut ortalamalarda hiç görev bilgisi
  olmadığı sonucuna da varılamaz.
- Denetim geçti: grup ortalamaları orijinal popülasyon oranlarına dönüyor,
  görev/girdi sıraları eşlenmiş, ölçülen süreler doğru, özellikler sonlu ve
  yeniden fit edilen tanı sonuçları aynı. Readout ağırlıkları/sayacı değişmedi.
  `data/analysis/output_signal_report.md`, `output_signal_summary.json`;
  ham `data/runs/output-signal-study/` ve `output-signal-long-study/`.
- `data/analysis/output_signal_live_integrity.json`: kaynak hash aynı,
  **200 bölüm / 200 güncelleme** korunuyor. Ana politika, nöral özellik boyutu
  ve canlı 12 ms karar penceresi değiştirilmedi. Yeni yöntem araştırma modülünde.
- Tam suite **285 passed in 39.28s**, `data/analysis/output_signal_tests.json`.
  README ve canlı laboratuvar belgesi yeni ölçüm ve sınırlarını içeriyor.
  Sonraki adım: 36 ms pencereyi mevcut readout ile eşlenmiş ödülle öğrenme
  deneyinde sınamak; gizli Python testleri, yanlış örnek kontrolü ve önceki
  beceriyi koruma eşiği geçmeden canlı modele aktarmamak.

### 3 Ekim: doğru program keşfi ve pekiştirme

- Yeni odak: seyrek doğru programların keşfi ile düzenli üretilmesini ayrı
  ölçmek. Ana kullanıcı modeli korunur; öğretici doğru program enjekte edilmez.
- `worlds/expression_world.py`: görevden bağımsız, tek değer veya tek ikili
  işlem üreten ifade müfredatı. Operandlar ve ADD/SUB/MUL nöral politikayla
  seçilir; ifade bitince OUTPUT/STOP sözdizimi gereği tek seçenektir. Maske
  hedefleri veya görev etiketini kullanmaz. Sözdizimi desteği öğrenimden ayrılır.
- `flycore/self_imitation.py`: yalnız ajanın kendi başarılı eğitim programından
  saklanan nöral özellik/maskelerle küçük ve norm sınırlı ek pekiştirme adımı.
  Bu işlem self-imitation (off-policy çapraz entropi) olarak raporlanır;
  standart ödül gradyanı değildir. Baseline, episode sayacı, RNG ve eligibility
  değişmez; ek ağırlık güncellemeleri ayrı sayılır. Ana canlı döngüye bağlanmadı.
- `worlds/example_world.py`: sürümlü örnek kodlaması deney aracından world
  katmanına taşındı; eski `experiments.task_signal_study.EncodedWorld` erişimi
  import olarak korunur. World katmanı artık deney modülüne bağımlı değildir.
- `experiments/discovery_reinforcement.py`: aynı kaynak kopyası, üç seed,
  serbest / ifade / ifade+öz-pekiştirme koşulları; koşul başına 256 eğitim.
  Önce 24, sonra 48 değerlendirme ve 24'er sıfır-sinyal/yanlış örnek kontrolü.
  Başarıda program olasılığı öncesi/sonrası ve deney sonundaki olasılık,
  kendi keşfedilen başarılı program bankası ve ek optimizer adımları kaydedilir.
  Başarılı bankayı görevler arasında dengelemek için kullanılan adlar nöral
  gözleme verilmez. Bütün koşullar aynı deneysel göreli/yumuşak/bekleme sinyalini
  ve aynı ödülü kullanır. Sözdizimi/öğrenme ve RL/öz-pekiştirme etkileri ayrıdır;
  kaynak hash'i, protokol ve öğrenim koşulu önceden kaydedilir.
- `tests/test_self_imitation.py`: kendi örneklenmiş izinin olasılığının
  artması, norm sınırı, RL baseline/sayaç/eligibility'nin korunması; zorunlu
  sözdizimi seçimlerinin sıfır gradyanı ve geçersiz replay'de atomik davranış.
  `tests/test_python_world.py`: görevden bağımsız ifade maskesi, bütün dört
  aritmetik çözüme erişim, gerçek Python testi ve salt okunur değerlendirme.
  Müfredatın geçerli fakat yanlış programlara izin verdiği de doğrulanır.
- `experiments/summarize_discovery.py`: başarılı bankanın gerçekten geçmişte
  ajanın üretip eğitim testlerinden geçirdiği programdan geldiğini, en güncel
  başarılı iz seçimini, norm/olasılık değişimini ve eşlenmiş değerlendirmeyi
  denetler. Keşif ve gizli test başarısı ayrı; zorunlu sözdizimi ve öğrenilen
  kararlar ayrı yorumlanır. Başarısız koşullar da rapora girer.
- Deney sürücüsünde bilinmeyen koşul/kontrol ve dengeli olmayan değerlendirme
  bütçeleri reddedilir. Rapor, araştırma `endpoint.npz` ağırlıklarının tam canlı
  oturum kaydı olmadığını ve aynı world/nöral adaptörleri gerektirdiğini açıklar.
- Deney tamamlandı: üç seed × üç koşul, toplam **2304 eğitim / 1080 değerlendirme**.
  İfade koşuluna göre öz-pekiştirmede gizli test başarısı artırma **1/36 → 6/36**,
  iki kat **3/36 → 12/36**. Azaltma **0/36**; identity **13/36 → 9/36**.
  Ek öz-pekiştirme adımları **994**, bütün koşullarda timeout **0**.
- Kontroller için tam son değerlendirmeden ayrı, aynı görev/girdi sırasındaki
  ilk 24 program/seed de özetlendi: yeni görevlerde canlı sinyal **8/54**,
  sıfır sinyal **3/54**, yanlış örnek **9/54**. Yanlış örnek başarısı düşmedi;
  görevleri güvenilir biçimde ayırıp öğrenme gösterilemedi. Önceden yazılan
  geçiş eşiği başarısız; aday ana canlı modele geçirilmedi.
- Denetim geçti: eşlenmiş örnekler, gerçek geçmiş başarıdan replay, en güncel
  bankadan seçim, norm sınırları, sonlu ağırlıklar ve gizli sonuçlar tekrar
  doğrulandı. `data/analysis/discovery_report.md` ve `discovery_summary.json`;
  ham sonuçlar `data/runs/discovery-reinforcement/` altında. Eğitim sürücüsünün
  başlangıç hash’leri tutuldu; koşul/kontrol giriş doğrulamaları koşu başladıktan
  sonra eklendi, geçerli protokolün davranışını değiştirmedi.
- `data/analysis/discovery_live_integrity.json`: kaynak SHA-256 değişmedi,
  son kullanıcı kaydındaki **200 bölüm / 200 öğrenme güncellemesi** ve geniş keşif
  korundu. Araştırma ağırlıkları kaynak dosyaya yazılmadı.
- Tam test **283 passed in 36.75s**; `data/analysis/discovery_tests.json`.
  README ve canlı laboratuvar belgesi sonuçları, eşlenmiş kontrolleri ve araştırma
  sınırlamalarını yansıtacak şekilde güncellendi. Sonraki öncelik: örneklerden
  görev koşullanmasını güçlendirirken mevcut beceriyi korumak; yalnız keşif ve
  başarılı iz tekrarı güvenilir aritmetik öğrenimi için yeterli görünmüyor.

### 3 Ekim: örneklerden görev ayrımının geliştirilmesi

- Yeni öncelik: artırma/azaltma/iki kat görevlerini örneklerden ayırt eden
  nöral sinyali geliştirmek. Canlı eğitim kaydı korunur; ölçümler kopyasında yapılır.
  Kullanıcı önceki turdan sonra eğitime devam etmiş; bu deneyin kaynağı artık
  200 öğrenme güncellemesi olan son kayıttır, önceki 100 güncellemeye dönülmedi.
- `worlds/example_encoding.py`: sürümlü, yalnız verilen (x,y) örneklerinden
  hesaplanan özellikler. Eski `absolute_v1` sayısal kodlama ve deneysel
  `relative_v2` (ikinci kanal y-x değişimi) tanımlandı; görev etiketi veya
  test hedefleri kodlamaya eklenmez. Ana uygulama bu aşamada değiştirilmedi.
- `experiments/task_signal_study.py`: kodlama ve 36 ms duyusal beklemenin
  ayrı etkilerini dört koşulla ölçer. Aynı x, başlangıç LIF durumu, önek ve
  geri bildirim; eğitim/ayrı girdilerde 20'şer dengeli grup. Çıkış hızları ve
  kırpılmış özellikler ayrı değerlendirilir. Sabit önekler tanısaldır; eğitim
  örneği veya doğru program olarak kullanılmaz. Kaynak kopyası/hash'i kaydedilir.
- İlk sinyal ölçümü tamamlandı (80 ayrı girdi değerlendirmesi/konum): ilk
  karar için eski kodlama %25, göreli kodlama %36,25; 36 ms beklemeyle göreli
  kodlama %43,75. Ham çıkış hızlarında göreli + bekleme %50. Bu, tanısal görev
  ayrımının iyileşmesidir; doğru kod üretildiği anlamına gelmez.
- `experiments/task_signal_study.py`: deneysel yumuşak çıkış dönüşümü
  z/(1+z) ve ilk karardan önce gerçek 36 ms simülasyon ekleyen adaptör.
  Özellikler yalnız nöral çıkışlardan hesaplanır; gözlem readout'u atlamaz.
- `experiments/task_learning_study.py`: eski sinyal / göreli örnek + yumuşak
  çıkış + duyusal bekleme paketini aynı kaynak kopyası, üç seed ve her koşulda
  128 dengeli aritmetik eğitimle karşılaştırır. Önce 32, sonra 64 değerlendirme;
  ayrıca 32'şer sıfır sinyal ve yanlış örnek kontrolü. Her iki koşul aynı geniş
  keşif ve çıktı gerektiren bitirme kuralını kullanır. Ödül değişmez; otomatik
  model değişimi yok. Güvenilir öğrenme koşulu önceden protokole yazıldı.
- `tests/test_python_world.py`: eski kodlamanın uyumluluğu; göreli kodlamanın
  görev adı/gizli testleri kullanmaması; farklı büyüklüklerde artış yönünün
  korunması; kırpmanın sildiği spike farklarının yumuşak dönüşümde kalması;
  duyusal beklemenin bölüm başına bir kez sayılması; değerlendirmede ana
  ağırlık/RNG/LIF durumunun korunması ve yanlış örnek kontrolünün gerçek
  ödül görevini değiştirmemesi için testler eklendi.
- `experiments/summarize_task_learning.py`: kaynak hash'i, eşlenmiş eğitim ve
  kontrol örnekleri, gerçek simülasyon adımları, sonlu ağırlıklar ve kaydedilen
  gizli test başarısını yeniden denetler. Kodlama/bekleme/kırpma tanısı ile
  gerçek program başarısı ayrı tablolanır; başarısız öğrenme koşulu da raporlanır.
- Deney ve bağımsız kayıt denetimi tamamlandı: toplam 768 eğitim / 960
  değerlendirme, iki koşulda sıfır timeout. Göreli örnek + bekleme + yumuşak
  özellikler ilk kararın tanısal görev ayrımını 20/80 (%25) → 40/80 (%50)
  artırdı. Tanısal sınıflandırıcı kod üreten ajana bağlanmadı.
- Son gizli değerlendirmede identity kontrol 14/48, paket 22/48; artırma,
  azaltma ve iki kat her iki koşulda 0/48. Yanlış örnek kontrolünde paketin
  identity sonucu 12/24; görev örneklerini güvenilir kullandığı gösterilmedi.
  Yeni görevlerin ≥%50 başarısı ve kontroller koşulu geçmedi; paket ana
  kullanıcı modeline uygulanmadı. Ana geniş keşif modu açık kalır.
- Eğitimde deneysel paket bir artırma ve bir iki kat programı keşfetti;
  ikisi de sonradan ayrı girdilerle kontrol edildi. Kontrolde bu yeni
  görevler hiç keşfedilmedi. Seyrek doğru keşif güvenilir üretime dönüşmedi;
  bunu tek başına unutma olarak yorumlamıyoruz. Sonraki odak öğretici doğru
  kod enjekte etmeden program keşfini ve ödülle pekişmeyi ayrı geliştirmektir.
- `data/analysis/task_learning_report.md`, `task_learning_summary.json`:
  tanı, gerçek program başarısı, keşfedilen programlar ve başarısız koşullar
  kaydedildi. Deneysel endpoint'ler protokoldeki adaptörlerle kullanılır;
  canlı modele yüklenmez. Son tam suite **279 passed in 35.00s**, Python
  derleme kontrolü geçti; `task_learning_tests.json` doğrulama kaydıdır.
- `data/analysis/task_learning_live_integrity.json`: araştırma öncesindeki
  canlı kaynak kaydının SHA-256'sı aynen korundu; güncel ana model 200 öğrenme
  güncellemeli ve geniş keşif açık. Bu çalışma ana modelde eğitim başlatmadı.

### 3 Ekim: keşif modunun ana oturumda etkinleştirilmesi

- Önceki son etkinleştirme komutu, otomatik onay incelemesi araç kullanım
  sınırı nedeniyle tamamlanamadığından çalıştırılmamıştı. Kullanıcının devam
  isteğiyle işlem normal onay akışından tekrar yürütüldü ve tamamlandı.
- Ana sunucu kapalıydı; son `20260928T160021-3ba28efa` tam kaydıyla yeniden
  açıldı. `data/analysis/exploration-upgrade-source.npz` korunmuş kaynak yedeğiyle
  karşılaştırıldı; yeni oturum `20261003T163901-7521b27e`.
- Geniş keşif açıldı ve yeni tur hazırlandı: 100 deneme / 100 öğrenme
  güncellemesi, mevcut 32 komut tercihi, yeni sınır 200. Uygulama duraklatılmış
  halde açık bırakılır. Kullanıcı modeli deney adayının ağırlıklarıyla değiştirilmedi.
- `data/analysis/exploration_live_upgrade.json`: bütün kaynak NPZ dizileri,
  ağırlıklar, baseline, politika RNG, LIF durumu, program/görev ve eski sayaçlar
  aynen korundu. Yalnız seçilen keşif parametreleri, çıktı gerektiren bitirme
  kuralı ve yeni tur sınırı değişti. Araştırma karşılaştırması 16 komutla yapıldı;
  32 komut seçeneği için ayrı öğrenme başarısı iddiası yok.
- Önceki mobil yeniden çizim düzeltmesi salt okunur Chrome kontrolüyle doğrulandı;
  `data/analysis/live-ui-exploration-verified/fly-mobile.png` görsel olarak incelendi.
  Son tam test sonucu 273 passed (28 Eylül); yeni eğitim deneyi veya gereksiz
  tekrar test çalıştırılmadı. Birinci önceliğin tanı/keşif/sözdizimi düzeltmesi
  tamamlandı; sonraki odak örneklerden güvenilir görev ayrımı ve öğrenmedir.
- Ana oturumun salt okunur Chrome kontrolü de geçti:
  `data/analysis/live-ui-exploration-current/verification.json`. Keşif kutusu
  açık, 100 güncelleme, 32 komut ve 200 denemelik sınır görüntüleniyor;
  Başlat düğmesi hazır, canlı beyin tuvali açık, tarayıcı hatası yok. Bu kontrol
  sırasında eğitim veya tek adım başlatılmadı.

### 28 Eylül: tekrara sıkışmanın ölçülmesi ve kontrollü düzeltme

- Kullanıcının birinci önceliği: aynı kod kalıplarına sıkışmayı ölçmek ve
  keşif/ödül mekanizmasını sonuçlara göre iyileştirmek. Canlı model yerine
  tam kaydının ayrı kopyasıyla çalışılır; mevcut öğrenme silinmez.
- `experiments/diagnose_repetition.py`: son programların tekrar/komut sayımları;
  aynı girdiler, program öneki, başlangıç LIF durumu ve geri bildirim altında
  dört görevin nöral özellik/eylem olasılığı karşılaştırması eklendi. Eğitim ve
  ayrı girdilerde basit görev ayırma ölçümü; tanısal önekler eğitim çözümü değildir.
  Ölçüm örnekleri ve kaynak checkpoint hash'i ayrı çıktı klasörüne kaydedilir.
- İlk ölçümün kaynağı artık 100 güncellemeli kullanıcı dalıdır (kullanıcı canlı
  eğitime devam etmiş). `data/runs/repetition-diagnosis/`: son 40 denemede 12 boş
  program, 10 farklı program, sıfır ADD/SUB/MUL. Eşlenmiş 24 grubun tamamında
  ilk 12 ms sonunda dört görevin çıkış özellikleri aynı. Basit heldout görev
  ayırma doğruluğu %25; bu ölçüm tek başına bütün ağın bilgi taşımadığını göstermez.
- 36 ms duyusal bekleme tanısında ilk komut özellikleri çoğu görev için farklı
  oldu, fakat görev ayırma %22,9 kaldı. Bekleme üretim modeline eklenmedi.
- `experiments/repetition_study.py`: aynı kaynak kopyası ve üç seed ile mevcut
  ayarlar / temperature=2, entropy=0.05 / aynı keşif + boş çıktıya -0.75 ceza
  karşılaştırması. Her koşul 96 dengeli karma görev eğitimi, önce/sonra 36 ayrı
  değerlendirme; komut olasılıkları, nöral özellikler, geçerli eylemler kaydedilir.
  Başarı ve timeout korunmadan yalnızca çeşitlilik artışı düzeltme sayılmaz.
  Kullanıcı modeline deney ağırlıkları otomatik aktarılmaz.
- İlk üç koşullu karşılaştırma tamamlandı: keşif aritmetik komut denemelerini
  artırdı; yalnız keşifte gizli başarı 23/108'den 33/108'e çıktı, fakat boş
  program sayısı 22/108'den 23/108'e yükseldi. Ayrı boş çıktı cezasında 25/108
  boş program var. Önceden yazılan boş çıktı iyileşme koşulu sağlanmadı;
  yalnızca cezayı artırmak çözüm olarak sunulmuyor.
- `experiments/productive_exploration.py`: takip deneyinde çözümden bağımsız
  bir sözdizimi koşulu denenir: OUTPUT seçilmeden STOP seçilemez. Komutlar
  yine olasılıkla seçilir; hedefler/testler maskeye girmez. Aynı kaynak/seed/
  bütçeyle kontrol; başarı, çalışır program ve timeout sonuçları da denetlenir.
  Bu kuralın sağladığı boş çıktı azalması öğrenilmiş yetenek sayılmayacaktır.
- `flycore/policy_diagnostics.py`, `flycore/live_session.py`: her seçimden
  önce gerçek komut olasılıkları, izinli eylemler, nöral özellikler ve seçim
  dağılımı ölçülür; RNG veya öğrenme değişmez. Son 40 programın çeşitliliği,
  en sık program payı, boş çıktı ve başarı sayısı ayrı raporlanır.
- `flycore/live_checkpoint.py`: tanısal ölçümler ve yarım programın seçim
  izi tam kayda eklenir. Eski kayıtlarda olasılık uydurulmaz; son programlar
  varsa mevcut JSONL kaydından okunur. Eski ağırlıklar ve RNG korunur.
- `ui/index.html`, `ui/app.js`, `ui/style.css`: Komut Seçimi paneli, gerçek
  olasılık çubukları ve tekrar/başarı özeti. Başarılı kodun tekrarının normal
  olabileceği açıkça belirtilir. Tanısal okumaların dinamikleri değiştirmemesi,
  tam kayıt devamı, eski kayıt göçü ve 40 program penceresi testleri eklendi.
- Canlı uygulama için seçilebilir `Geniş keşif` eklendi: temperature=2,
  entropy_bonus=0.05 ve çıktıdan önce STOP'u kapatan sözdizimi filtresi.
  `worlds/python_world.py` varsayılan eski araştırma davranışını korur;
  filtre hedefleri kullanmaz ve süre/komut sınırında çözüm eklemez.
  Mod yalnız programlar arasında değişir, ağırlık/baseline/RNG silmez,
  yeni görev/tam kayıt/reset boyunca saklanır. Eski kayıtlar eski modla açılır.
  Bu aşamada kullanıcı sunucusuna henüz uygulanmadı; takip deneyi bekleniyor.
  Sözdizimi bağımsızlığı, süre sınırında gerçek başarısızlık ve modun tam
  kayıtla sürdürülmesi için ek testler yazıldı.
- Takip deneyi ve kayıt denetimi tamamlandı: kontrol / seçilen mod için 108
  heldout değerlendirmede boş çıktı 22 / 0, çalışır program 86 / 107, gizli
  başarı 23 / 31, aritmetik komut 0 / 22; her iki koşulda sıfır timeout.
  Seed başına farklı program sayılarının toplamı 33 / 56. Modun kendi eğitim
  öncesi gizli başarısı 25/108; sonra 31/108. Sonuçlar güçlü genelleme veya
  aritmetik öğrenimi kanıtı değildir. Karma üç temel görev ölçüldü.
- `experiments/summarize_repetition.py`: kaynak hash'leri, eşlenmiş görev/girdi
  dizileri, sözdizimi maskeleri, karar olasılıkları ve gizli başarılar yeniden
  doğrulandı. Başarısız ön koşullar dahil tüm sonuçlar
  `data/analysis/repetition_report.md` ve `repetition_summary.json` içinde.
  Toplam 1152 eğitim / 864 değerlendirme; deney ağırlıkları aktarılmadı.
- Tam suite **273 passed in 31.19s**; derleme ve JavaScript sözdizimi kontrolü
  geçti. `experiments/check_live_ui.py` keşif kutusu, sekiz gerçek seçim
  olasılığı çubuğu/API eşitliği ve boş çıktı sayacını kontrol edecek şekilde
  genişletildi. Tarayıcı doğrulaması ayrı 8766 test sunucusunda yapılır.
- İlk tarayıcı kontrolü, özel çizilen anahtarın iç input'una doğrudan tıklamayı
  denediği için durdu (görsel span işaretçiyi karşılıyor). Kontrol kullanıcı gibi
  anahtarın label'ına tıklayacak şekilde düzeltildi; başarısız koşu geçer sayılmadı.
- `README.md` ve `docs/live-python-lab.md`: ölçüm paneli, keşif modu, sözdizimi
  desteği/öğrenme ayrımı ve deney sonuçları belgelendi. Ana sunucu bu sırada
  kapalı bulundu; diskteki son 100 güncelleme / tamamlanmış program kaydı korunuyor.
- Tarayıcı kontrolü geçti: `data/analysis/live-ui-exploration-verified/`.
  Altı gerçek program / altı güncelleme, sıfır boş çıktı, dört başarı; sekiz
  olasılık çubuğu motorla eşleşti. Beyin, duraklatma, yeni turda ağırlık/baseline
  korunması ve mobil taşma kontrolü geçti. UI örneklemi benchmark değildir.
- Görsel incelemede ekran dışında kalan 3D bedenin mobil boyut değişiminde
  tuvalinin temizlenip yeniden çizilmediği görüldü. `ui/fly.js` boyut değişince
  bir kare çizer; ekran dışındayken sürekli çizim yine durur. Bu görsel düzeltme
  için yeniden eğitim çalıştırılmadan ekran görüntüsü kontrolü yapılır.

### Yeni adım: Python aritmetik görevleri

- `worlds/python_world.py`: artırma (`x+1`), azaltma (`x-1`), iki kat (`2*x`)
  ve dört görevli aritmetik eğitim modu eklendi. Karma aritmetikte identity
  de tekrar edilir; her dört programda birer görev, aynı girdi örnekleri ve
  tek Stage 2 ipucu kullanılır. Çözüm/etiket ağa verilmez. Eski üç görevli
  `mixed` sırası ve eski sabit görevler değişmedi.
- Yeni aritmetik görevlerin eğitim ve heldout girdileri ayrıldı; her görevde
  örnek, görünür test ve gizli test girdileri de ayrı. Ödül/ceza formülü,
  nöral motor ve kullanıcının öğrenilmiş ağırlıkları değiştirilmedi.
- `flycore/live_session.py`: altı görev için sayaçlar ve UI görev bilgileri;
  eski tam kayıtlara yeni görev sayaçları sıfırdan eklenir, eski sayaçlar/
  ağırlıklar korunur. Yeni görevler de mevcut Stage 2 boyutuyla uyumludur.
- `ui/index.html`, `ui/app.js`: yeni görev seçenekleri ve dört görevlik
  başarı sayaçları. Eski sunucu desteklemiyorsa yeni seçenekler pasiftir.
  `experiments/check_live_ui.py` aritmetik modun sekiz gerçek programla ve
  görev başına iki denemeyle tarayıcı doğrulamasına genişletildi.
- `experiments/train_arithmetic_python.py`: kullanıcının tam kaydını ayrı
  klasöre kopyalar; üç seed × 80 eğitim, seed başına önce/sonra/sıfır-sinyal
  kontrolünde 32'şer heldout değerlendirme yapar. Eğitim bütçesi 16 komut;
  toplam 240 eğitim / 288 değerlendirme. Gizli testler ayrı gerçek Python
  sürecinde çalışır, öğrenmeye girmez. Protokol/kaynak hash'leri önce yazılır;
  adaylar kullanıcı modeline otomatik aktarılmaz. Sonuç henüz ölçülüyor.
- `tests/test_python_world.py`: yeni görevlerin gerçek Python/gizli test
  doğruluğu, dengeli tekrar üretilebilir sıra ve ortak ipucu/örnekler,
  eski kayıt göçü ve aritmetik sıra geri yüklemesi, eşlenmiş değerlendirme
  girdileri ve değerlendirme sırasında değişmeyen ağırlık/RNG testleri eklendi.
- Tam suite **264 passed in 34.66s**, Python derleme ve JavaScript sözdizimi
  kontrolleri geçti. Açık kullanıcı oturumu artık 19 denemelik başka bir
  eğitim dalı (`20260927T131226-30db0b95`); duraklatılmış durumda. Eski 100
  denemelik kayda dönülmeyecek; güncel son dal korunacak. Araştırma bu dalın
  kopyasını kullanır. Tarayıcı testi ayrı 8766 / `live-python-arithmetic-check`
  klasöründe yapılır.
- İlk tarayıcı koşusunda yeni oturum isteği 30 saniyelik tarayıcı sınırını
  aştı. Ayrılan istemci bağlantısı yanlışlıkla simülasyon hatasına çevriliyordu;
  `experiments/live_fly.py` yanıt yazımındaki bağlantı kopmasını artık yerel
  taşıma hatası olarak ele alır. İki regresyon testi eklendi. Değişmeyen beyin
  geometrisi `flycore/live_session.py` içinde oturum sıfırlamalarında tekrar
  hesaplanmak yerine yeniden kullanılır. Tarayıcı kontrolü deney bittikten
  sonra tek başına tekrarlanacak; ilk başarısız deneme başarı sayılmadı.
- `README.md` ve `docs/live-python-lab.md`: aritmetik görevlerin kullanımı,
  ortak ipucu, identity tekrarları ve deneyin otomatik model değişimi yapmaması
  belgelendi. Araştırma raporu sonuçlar tamamlanınca eklenecek.
- Ek doğrulamada bir geçici Windows dosya yenileme erişim hatası görüldü.
  `flycore/live_checkpoint.py` atomik değiştirme işleminde yalnızca Windows
  5/32/33 hataları için en fazla dört kısa deneme yapar; hedef kayıt silinmez,
  kalıcı hata yine bildirilir. Geçici/kalan kilitte eski dosyanın korunması
  test edildi. HTTP regresyon testinin eksik Content-Type başlığı düzeltildi.
- İlk araştırma koşusu tamamlandı fakat bir seed'in başlangıç ölçümünde
  üç Python zaman aşımı görüldü; aynı sırada ağır tarayıcı kontrolü çalışıyordu.
  Bu koşu kaynak yükünden etkilenmiş ön koşu olarak korunur. Aynı kaynak
  checkpoint, seed'ler ve bütçeyle tarayıcı/test yükü olmadan tek başına tekrar
  yapılacak; rapor iki koşuyu da ayırt edecek. Ödül/timeout sınırları değiştirilmedi.
- Düzeltmelerle son tam suite: **267 passed in 35.43s**. Tek başına tekrar
  `data/runs/arithmetic-python-isolated/` klasöründe aynı kaynak kopyasıyla
  başlatıldı; tarayıcı doğrulaması bunun bitmesini bekliyor.
- `experiments/summarize_arithmetic_python.py`: dengeli eğitim, güncelleme
  sayısı, kaynak kopyası hash'i, sonlu ağırlıklar ve eşlenmiş değerlendirme
  sırası denetlenir. Kayıtlı gizli başarılar Python worker ile yeniden
  hesaplanır; görev başına önce/sonra/sıfır sinyal tablo ve JSON özeti üretilir.
- **28 Eylül: ayrı deney tamamlandı ve denetlendi.** 240 eğitim / 288
  değerlendirme, eğitim ve değerlendirmede sıfır timeout. Her görev için
  24 gizli değerlendirmede önce → sonra: identity 1 → 5, artırma 0 → 0,
  azaltma 0 → 1, iki kat 0 → 0. Sıfır nöral sinyal kontrolünde identity
  yine 5/24; diğerleri 0/24. Bu sonuçlar güvenilir aritmetik öğrenimini
  desteklemiyor; aday kullanıcı modeline aktarılmadı. Sonraki odak görev
  ayırt etme sinyali ve ödül geri bildiriminin etkisini ayrı ölçmektir.
- `data/analysis/arithmetic_python_report.md` ve `arithmetic_python_summary.json`
  üretildi. İlk ön koşu dahil toplam 480 eğitim / 576 değerlendirme yapıldı;
  ana rapor yalnızca tarayıcı/test yükü olmadan tekrarın sonuçlarını kullanır.
- 28 Eylül'de önceki sunucular kapalıydı. Güncel kullanıcı sunucusu 8765'te
  son 19 denemelik tam kayıttan yeniden açıldı. Test sunucusu ayrı 8766'da;
  kullanıcının eski kaydı yerine araştırma adayı yüklenmedi.
- `data/analysis/arithmetic_live_upgrade.json`: 19 deneme / 19 güncellemeli
  kaynak kaydın bütün NPZ dizileri, readout/baseline/RNG ve nöral durumunun
  yeni sunucuda aynen korunduğu doğrulandı. Kaynak SHA-256 deney kaynağıyla
  aynı. `data/analysis/arithmetic_tests.json` son 267 test sonucunu içerir.
- Son UI koşusu sekiz bölüm için 90 saniyelik test beklemesine takıldı;
  ayrı test sunucusunda aritmetik eğitim ilerliyor ve motor hatası yoktu.
  `experiments/check_live_ui.py` beklerken beyin paneline döner; yazılımsal
  WebGL'in ekran dışındaki beden çizimi eğitimle yarışmaz. Yalnızca testin
  UI bekleme süresi 150 saniyeye çıkarıldı; uygulamanın Python timeout'u,
  simülasyon/ödül kuralı ve deney sonuçları değiştirilmedi. Yeniden doğrulanıyor.

- **Son aritmetik tarayıcı doğrulaması geçti:**
  `data/analysis/live-ui-arithmetic-verified/verification.json`; dört görevin
  her birinde iki deneme, sekiz gerçek program / sekiz güncelleme, pozitif ve
  negatif ödüller. Yeni turda ağırlık ve baseline korundu. Beyin API sayımları,
  voltaj/kare/filtre/arama/kamera/bağlantı kontrolleri ve duraklatılmış görüntünün
  sabit kalması doğrulandı; tarayıcı hatası yok. Masaüstü ve mobil görüntüler
  ayrıca görsel olarak incelendi; dört görev sayacı ve 3D model görüntüleniyor.
  Bu küçük UI koşusu öğrenme başarısı ölçümü olarak kullanılmaz.
- `README.md` güncel ekran görüntüsüne yönlendirildi ve eski pilotun increment
  kapsamı tarihsel olarak netleştirildi. `docs/live-python-lab.md` son tarayıcı
  kontrolü, düşük aritmetik öğrenme sonucu ve güncel 19 güncellemeli kullanıcı
  dalının korunmasıyla güncellendi. Ana 8765 sunucusu hatasız, duraklatılmış,
  19 deneme / 19 güncelleme ve yarım programı korunmuş durumda doğrulandı.
- Doğrulama için açılan ayrı 8766 test sunucusu, duraklatılmış durumu ve süreç
  komut satırındaki test klasörü doğrulandıktan sonra kapatıldı. Ana kullanıcı
  sunucusu 8765 açık bırakıldı; son kontrolde hata yok ve 19 güncelleme korunuyor.

### 27 Eylül: uzun programlar ve kalıcı eğitim

- Kullanıcı 8 komut sınırının artırılmasını ve eğitimin turlar/uygulama
  yeniden başlatmaları arasında korunmasını istedi. Sınır 8 Python satırı
  değil 8 nöral komuttu; sekiz komut türü ile program uzunluğu ayrı kavramlardır.
  Aynı oturumda ağırlıklar korunuyordu; eski Yeni oturum işlemi araştırma
  endpoint'ini yeniden yüklüyordu ve otomatik geri yükleme yoktu.
- `worlds/python_worker.py`, `worlds/python_world.py`: seçilebilir 8/16/32
  komut sınırı, worker'a sınır aktarımı ve her aritmetik işlemden sonra 256 bit
  ara değer kontrolü eklendi. Girdi/stack sınırları ve komut izin listesi korundu.
  Eski 29 nöral kanal değişmedi; ilk 8 konum aynı kodlanır, sonraki konumlar
  son konum kanalında azalan bir değerle belirtilir. Bu yeni uzunluklara
  erişim sağlar; otomatik olarak uzun program öğrenildiği iddia edilmez.
- `flycore/live_checkpoint.py`: pickle kullanmayan, atomik yazılan tam canlı
  kayıt eklendi. Ağırlıklar/baseline, politika ve görev RNG, LIF voltaj/refrakter
  durumu, yarım program, reward eligibility, görev sırası, örnekler, sonuçlar,
  sayaçlar ve nöral pencere saklanır. Grafik/config/seed uyumu doğrulanır.
  Son kayıt işaretçisi yalnızca çıktı klasörü içindeki kaydı gösterebilir.
- `flycore/live_session.py`: her adım/kontrol sonrası kayıt; açılışta otomatik
  geri yükleme; yeni turda +100 deneme ve görev değişiminde mevcut öğrenilmiş
  readout'u koruma. Açılış her zaman duraklatılmıştır; geri yükleme yeni dal
  klasörüne yazılır, kaynak kayıt korunur. Eski sürüm endpoint'lerinden ağırlık,
  baseline/RNG ve güncelleme sayısı aktarılır; eski yarım program/görev sırası
  kaydedilmediği için bu eski biçimde yeniden başlatılır.
- `ui/index.html`, `ui/app.js`, `ui/style.css`: komut bütçesi, dinamik limit,
  kayıt durumu, öğrenmeyi koruyan Yeni tur ve açıkça ayrı Başlangıç modelinden
  başla kontrolleri. Görev seçimi de öğrenmeyi korur. Bütçe tamamlanan programdan
  sonraki programda uygulanır. `ui/brain.js` kontrol sonrası sıfırlanan nöral
  ölçümü de yeniler. `experiments/live_fly.py` varsayılan devam ve isteğe bağlı
  `--fresh` seçeneği sunar. Doğrulamalar sürüyor.
- `tests/test_python_world.py`: 13 komutluk gerçek Python programı, ara sayı
  sınırı, eski giriş kanallarıyla uyum, uzun world programı, turlar/görevler
  arasında ağırlık/baseline/RNG koruma, yarım programdan aynı sonraki kararlar
  ve aynı öğrenme güncellemesiyle devam, bozuk/uyumsuz kayıt reddi, eski
  endpoint aktarımı ve yazma hatasında önceki kaydın korunması sınandı.
  **Tam suite: 258 passed in 31.66s.**
- `experiments/check_live_ui.py` `--continuation` ile 16 komut ayarını ve
  Yeni tur düğmesinin ağırlık/baseline/sayaçları koruduğunu gerçek NPZ kaydından
  denetler. Kullanıcı kayıtlarını sıfırlamamak için ayrı çıktı klasörü/8766
  portunda çalıştırılır. Güncel kullanıcı sunucusu 8765'te, önceki öğrenilmiş
  endpoint'ten aktarım yaparak açıldı; eski sunucu çalışmıyordu, süreç kapatılmadı.
- Kullanıcının son gerçek kaydı **100 bölüm / 100 güncelleme** içeriyordu.
  Eski endpoint ile yeni tam kaydın readout ağırlıkları, baseline ve politika
  RNG'si birebir eşleşti. Kayıt: `data/analysis/live_continuation_import.json`.
- Tarayıcı kontrolü **passed**, hata listesi boş: 16 komut seçimi ve Yeni tur
  sonrasında ağırlık/baseline/6 güncelleme korundu, sınır 106 oldu. 6 karma
  programda 3 başarı / 3 geçerli başarısızlık, timeout yok. Bu küçük koşu
  öğrenme benchmark'ı değildir. Canlı beyin ve mobil kontrolleri de geçti;
  `data/analysis/live-ui-continuation/verification.json` ve görüntüler kaydedildi.
- `README.md` ve `docs/live-python-lab.md`: satır/komut ayrımı, yeni tur,
  otomatik tam devam, eski biçim aktarım sınırı ve 8/16/32 seçimi belgelendi.
  Düzenleme sırasında PowerShell borusunun bozduğu Türkçe metin düzeltildi.
- Gerçek ayrı sunucu yarım program (`INPUT`) sırasında kapatılıp yeniden
  başlatıldı: program/kod, bütün NPZ dizileri, nöral ölçümler, sayaçlar ve
  görev bilgileri aynen geri geldi; uygulama duraklatılmış kaldı.
  `data/analysis/continuation_restart.json` ve `continuation_tests.json` eklendi.
- Kullanıcı modeli 100 güncelleme korunarak **16 komut, 200 toplam deneme
  sınırı** ile yeni tura hazırlandı; otomatik eğitim başlatılmadı. Kullanıcı
  adresi 8765, doğrulama sunucusu 8766 işi bitince kapatıldı.
  `data/analysis/continuation-ready.json` kaydedildi.
- Masaüstü ekran görüntüsünde ekran dışındaki sinek sahnesinin ilk karesi
  boş kalabildiği görüldü. `ui/fly.js` artık görünürlük optimizasyonundan önce
  bir ilk kare çizer; sonrasında ekran dışındaki gereksiz çizim yine durur.
- Son salt okunur Chrome kontrolü de geçti: 8765 kullanıcı modeli hâlâ
  100 bölüm / 100 güncelleme, 16 komut ve 200 sınırıyla duraklatılmış.
  `data/analysis/continuation-ready-browser.json`, `live-ui-continuation/ready.png`
  ve `ready-fly.png` kaydedildi; kullanıcı modelinde test eğitimi yapılmadı.

### 27 Eylül: canlı nöral aktivite görünümü

- Kullanıcı beynin anlık nöral aktivitesini görmek istedi. Google Research'ün
  3 Eylül 2026 tarihli erkek sinek yazısı ile yerel indirme manifesti karşılaştırıldı:
  kaynak aynı MaleCNS veri setidir; yerel sürüm v1.0. Yazıdaki bütün CNS ile
  çalışan alt ağ aynı büyüklükte değildir: uygulama 10.000 nöron / 95.982 bağlantı
  kullanır. LIF aktivitesi hesaplanan model aktivitesidir, canlı hayvandan kayıt değildir.
- Alt ağ anotasyonunda 8.806 nöronun `somaLocation` koordinatı var; 1.194'ünün yok.
  Görünüm gerçek koordinatları kullanacak; eksik konumlar uydurulmayacak.
  Morfoloji/akson dalları bu yerel dosyalarda bulunmuyor. Bağlantı çizgileri
  gerçek grafın en çok 3.000 kenarından oluşan şematik soma bağlantıları olacak.
- `flycore/neural_view.py`: ID sırasına hizalanmış soma konumu/tip/sınıf/girdi-çıktı
  rolü, gerçek kenar örneği ve bütün nöronların spike/voltaj telemetrisi eklendi.
- `flycore/population.py`: isteğe bağlı, salt okunur 1 ms spike karesi kaydı;
  reset'te önceki pencerenin spike sayıları/izleri de temizleniyor. Araştırma
  deneylerinde kare kaydı varsayılan kapalı; hesaplama/öğrenme kuralı değişmedi.
- `flycore/live_session.py`: canlı oturumda her 12 ms karar penceresinin
  spike sayıları, kareleri, son voltajları ve oturumun simülasyon zamanı sunulur.
  `experiments/live_fly.py`: aynı yerel erişim kontrolü altında `/api/brain`
  geometri uç noktası ve `/brain.js` statik modülü eklendi.
- `ui/brain.js`, `ui/index.html`, `ui/style.css`, `ui/app.js`: ayrı 3D beyin
  paneli, ateşleme/voltaj/sınıf renkleri, girdi/çıktı/aktif nöron filtreleri,
  baş/tüm CNS kamera odağı, gerçek bağlantı örneği, tek nöron seçimi/ID araması,
  pencere spike grafiği ve kaydedilmiş 1 ms kare sürgüsü eklendi. Rastgele
  parıldama kullanılmaz; renkler API ölçümlerinden gelir. Duraklatılan görüntü
  son pencereyi tutar. Eski sunucularda destek mesajı gösterilir.
- `tests/test_python_world.py`: karelerden sayımın yeniden oluşturulması ve
  telemetri açık/kapalı aynı dinamikler; gerçek koordinat/ID/kenar eşlemesi;
  salt okunur API ve reset temizliği; geometri için aynı origin kontrolü
  testleri eklendi. Tam suite ve gerçek tarayıcı doğrulaması yürütülüyor.
- Tam suite **251 passed in 33.18s**; Python derleme ve JavaScript sözdizimi
  kontrolleri geçti. `experiments/check_live_ui.py` canlı nöron verisi,
  duraklatılmış piksel eşitliği, eksik koordinatlı ID araması, voltaj, kare
  sürgüsü, filtreler ve kamera testleriyle genişletildi (`--brain`). Önceki
  karma UI testindeki görünürlük beklemesi ve eğitim bekleme süresi düzeltildi.
- Önceki 8765/8766 sunucuları artık çalışmıyordu; hiçbir süreç kapatılmadı.
  Güncel sürüm 8765'te yeni bir oturumla açıldı. Eski eğitim dosyaları korundu.
  Bağlantı kesildiğinde beyin etiketi de “son ölçüm” olarak değişir; eski
  görüntü canlıymış gibi sunulmaz. Shader'da filtrelenmiş noktalar atılır.
- İlk gerçek tarayıcı doğrulaması geçti: 6 karma program / 6 güncelleme,
  her görevden 2 deneme; son pencerede 280 ateşleyen nöron / 377 spike.
  Duraklatılmış beyin görüntüsü piksel düzeyinde aynı kaldı. Masaüstü ve mobil
  görüntüler incelendi, taşma/hata yok (`data/analysis/live-ui-neural/`).
  İlk yazılımsal WebGL koşusunda 4 Python timeout kaydı da görüldü; bunlar
  başarılı kod sayılmadı, gerçek negatif ödüller olarak kaydedildi.
- Görsel inceleme sonrası `ui/brain.js` shader'ına doğru renk uzayı dönüşümü
  eklendi; sessiz hücreler koyu zeminde daha görünür yapıldı. `ui/fly.js`
  beden çizimini 30 FPS ile sınırlar; ekran dışındayken veya sekme gizliyken
  çizmez. Bu, simülasyon zamanını değiştirmeden gereksiz GPU/CPU yükünü azaltır.
  Son tarayıcı kontrolü bu değişikliklerle ayrı çıktı klasörüne kaydedilecek.
- `docs/live-python-lab.md` ve `README.md`: canlı beyin kullanımı, gerçek veri
  kökeni, eksik koordinatlar, hesaplanan aktivite/morfoloji ayrımı ve karma
  görev davranışı belgelendi. Kısmi karma araştırma koşusu açıkça belirtildi.
- `data/analysis/neural_tests.json` tam suite sonucunu;
  `data/analysis/mixed_python_partial.json` yalnızca tamamlanmış seed 7'nin
  önce/sonra ve iki kontrol sonucunu, eksik seed durumuyla birlikte kaydeder.
  Bu kısmi deney toplu öğrenme başarısı iddiası veya canlı modele terfi değildir.
- **Son doğrulama tamamlandı:** `data/analysis/live-ui-neural-final/verification.json`
  durumu passed, tarayıcı hata listesi boş. 6 gerçek karma program / 6 readout
  güncellemesi; görev başına 2 deneme. Son 12 ms pencerede **298 aktif nöron,
  394 spike**, toplam 336 ms simülasyon. Duraklatılmış piksel eşitliği, nöron
  araması, voltaj/kare/filtre/kamera, masaüstü ve mobil taşma kontrolü geçti.
  Son beyin görüntüsü gözle incelendi; sessiz hücreler ve aktif hücreler ayırt ediliyor.
  Artefaktlar: `brain-live.png`, `full-cns.png`, `desktop.png`, `mobile.png`.
- Son yazılımsal WebGL koşusundaki ödüller `[-1,+1,-1,-0.5,-0.5,-1]`:
  1 başarı, 2 geçerli başarısızlık ve 3 gerçek Python süreç zaman aşımı.
  Zaman aşımı nedeni bu turda kesinleştirilmedi; 3 saniye limiti veya ödül
  kuralı değiştirilmedi. Tarayıcı testi başarı oranı benchmark'ı değildir.
  Python başlatma gecikmelerini ölçmek ayrı bir takip işidir.
- **Güncel adres http://127.0.0.1:8765**; doğrulama sonrası karma oturum
  duraklatılmış bırakıldı. Başlat / Tek adım ile gerçek nöral görüntü ilerler.
  Genel Python öğrenimi, tüm CNS simülasyonu ve dallanmış morfoloji halen açık işlerdir.
- Önceki karma deney klasörü tamamlanmış rapor içermiyor: seed 7 tamam,
  seed 11 kısmi, seed 23 yok. Üç seed sonucu tamamlanmış kabul edilmeyecek.
  Öncelik yeni kullanıcı isteği olan canlı beyin görünümüdür; ara kayıtlar korunur.
  Önceki `live-ui-mixed` doğrulama raporu da oluşmamış, yeniden doğrulanacak.

Kaynaklar: https://research.google/blog/a-connectomics-milestone-mapping-the-complete-male-fruit-fly-brain/
ve https://male-cns.janelia.org/download/ .

### Yeni adım: karma Python görevleri

- Kullanıcının “devam edelim” isteğiyle tek görev ezberinden örneklerle görev
  ayrımına geçiliyor. `worlds/python_world.py` içine `mixed` modu eklendi:
  her tam üçlü blokta identity/constant_one/constant_zero birer kez, seed'li
  rastgele sırada; üçlüde aynı girdi örnekleri, farklı hedefler kullanılır.
  Ağa bütün görevlerde aynı Stage 2 ipucu gider. İnsan arayüzünde görülen
  görev adı nöral gözleme eklenmez; ayrımın kaynağı örnek hedefleridir.
- Eğitim/heldout örnek havuzları ayrı tanımlandı; görünür testler ve gizli
  testler örneklerden ayrıdır. Constructor + run_episode çift reset'i ilk
  görevi atlamasın diye, görev sırası yalnızca tamamlanmış bölümden sonra
  ilerler. Önceki bölüm ödül geri bildirimi nedensel olarak korunur.
- `flycore/live_session.py`: karma oturumda model bölüm başına yeniden
  yüklenmez; aynı readout tüm görevlerde öğrenir. Etkin görev, örnekler,
  görev başına deneme/başarı ve görev seed'i kaydedilir ve API'ye eklenir.
- `ui/index.html`, `ui/app.js`, `ui/mixed.css`: karma görev seçimi, her zaman
  görünen üç örnek ve görev başına başarı sayaçları eklendi.
  `experiments/live_fly.py` yeni CSS'i statik izin listesine aldı. Eski
  sunucunun API'siyle de ekran açılır; destek yoksa karma seçenek pasiftir.
- Planlanan doğrulama: 3 seed, 300 karma eğitim bölümü; önce/sonra 90'ar
  heldout bölüm ve nöral sinyal/yanlış örnek kontrolleri. Kaynak araştırma
  endpoint'leri değiştirilmeyecek, sonuçlar otomatik başarı iddiası olmadan
  görev başına raporlanacak. Uzun eğitim veya yeni Python işleci bu turda yok.
- Açık 8765 oturumunda kullanıcı eğitiminin sürdüğü görüldü (82. bölüm).
  Bu süreç durdurulmuyor veya sıfırlanmıyor. Yeni sürüm ayrı 8766 portunda
  doğrulanacak; eski oturumun dosyaları ve bellekteki modeli korunacak.
  Bu nedenle yeni karma CSS kuralları ayrı dosyadan mevcut `ui/style.css`
  dosyasına taşındı; eski sunucuda da statik 404 olmadan arayüz açılacak.
  Geçici `ui/mixed.css` kaldırıldı, sunucu statik listesi eski haliyle kaldı.
- `experiments/train_mixed_python.py`: 3 × 300 bölüm Python karma eğitim,
  önce/sonra aynı seed'li 90 heldout bölüm; sıfır aktivite ve sadece görünür
  örnek hedeflerini yanlış göreve çeviren kontrol eklendi. Gerçek ödül ve
  gizli test hedefi bu kontrolde değişmez. Eğitimden önce protokol/hash
  kaydedilir; araştırma sonucu canlı modele otomatik terfi ettirilmez.
- `tests/test_python_world.py`: altı yeni sınama eklendi (iki split dahil):
  dengeli/tekrar üretilebilir sıra, ilk reset'te görevin atlanmaması, görünür
  örnek/test/gizli test ayrımı, yanlış örnek kontrolünün yalnızca üç hedef
  kanalını değiştirmesi, tek modelde üç görev sayacı ve değerlendirmede
  ağırlık/RNG değişmezliği. Karma deneyin her nöral penceresinde aynı sayısal
  kararlılık sınırları da denetlenir.
- `experiments/check_live_ui.py`: URL/çıktı klasörü ve `--mixed` parametreleri
  eklendi; ayrı 8766 sunucusunda karma seçeneğin kullanıcı arayüzünden
  seçilmesi, en az 6 gerçek Python bölümü, üç görevin de sayaçları, görünür
  örnekler ve mobil görünüm sınanacak. Eski ekran görüntüleri ezilmeyecek.
- Tam suite: **247 passed in 52.92s** (241 + 6), exit code 0.
  `data/analysis/mixed_python_tests.json` kaydedildi. Karma deney ve ayrı
  yeni arayüz sunucusu bu doğrulamadan sonra başlatılıyor.

### Yeni kullanıcı yönlendirmesi: canlı 3D Python sineği

**İlk çalışan sürüm tamamlandı.** Açılış komutu:
`.venv/Scripts/python.exe -m experiments.live_fly`; adres:
**http://127.0.0.1:8765**. Sunucu açık, son tarayıcı doğrulamasından sonra
duraklatılmış halde bırakıldı. Genel Python öğrenimi henüz tamamlanmış değil.

- Kullanıcı ana hedefi yeniden açıkça belirtti: MaleCNS nöron yapısını kullanan,
  sanal ortamda Python kodu üreten, testlerden ödül/ceza alan ve canlı 3D
  görüntülenen sinek. Önceki aşamaya ait “GUI/Python ekleme” kısıtı bu yeni
  istekle değişti. 3D beden görselleştirmesi ve Python World artık aktif kapsam.
- Mevcut durum dürüstçe ayrıldı: nöral motor ve FlyLang deneyleri vardı;
  canlı 3D Python uygulaması henüz yoktu. Şimdi ilk çalışan uçtan uca sürüm
  hazırlanıyor: 3D sinek + canlı Python kodu + gerçek Python testi + ödül/ceza
  + readout öğrenmesi. İlk Python eylem kümesi sınırlı olacak; genel Python
  programlama yeteneği veya biyolojik beden/uçuş emülasyonu iddia edilmeyecek.
- Genelleme deneyi arka planda tamamlandı: `data/runs/generalization-controls/`
  içinde 96 değerlendirme koşusu var. Sonuçlar korunuyor; bu aşamada yeni
  araştırma eğitimi başlatılmadan uygulama katmanı yapılacak.
- Uygulama yerelde çalışacak; mevcut 10.000 nöronlu gerçek alt ağ ve ölçekli
  readout kullanılacak. Kullanıcı başlatınca yeni oturumda sınırlı çevrimiçi
  öğrenme yapılacak; araştırma endpoint'leri değiştirilmeyecek. Sinek bedeni
  gerçek 3D geometri olacak; hareketleri aktivite/karar/ödül olaylarını
  görselleştirecek, anatomik motor kontrolü olarak sunulmayacak.
- `worlds/python_worker.py` ve `worlds/python_world.py`: sekiz bilinen nöral
  eylemden Python fonksiyonu üretiliyor; ayrı `python -I -S -B` sürecinde
  gerçekten derlenip çalıştırılıyor. Kullanıcıdan serbest kaynak kod kabul
  edilmiyor. En çok 8 komut/32 girdi, tam sayı sınırları ve 3 saniye duvar
  saati sınırı var. Başarı +1; geçerli başarısızlık -0,1 ile -0,5 arasında,
  geçersiz program -0,75, timeout -1. Stage 1/2 gözlem ve geri bildirim
  yapısı korunuyor. Bu genel amaçlı güvenli Python sandbox'ı iddiası değildir.
- `flycore/live_session.py`: gerçek alt ağ ile duraklat/başlat/tek komut,
  görev seçimi, öğrenme aç/kapat ve 100 bölümlük oturum sınırı eklendi.
  Öğrenme yeni oturumdaki readout üzerinde yapılır; iç bağlantılar sabittir.
  Gerçek kod, test çıktıları, ödül, güncelleme metrikleri ve endpoint
  `data/runs/live-python/` içinde tutulur. Araştırma modelleri ezilmez.
- `experiments/live_fly.py`: sadece 127.0.0.1 üzerinde yerel HTTP sunucusu;
  statik dosya izin listesi, JSON boyut sınırı, Host/Origin kontrolü eklendi.
  Arayüz gerçek simülasyon durumunu 250 ms aralıkla alır; hazır başarı veya
  önceden yazılmış çözüm göstermez.
- `ui/index.html`, `style.css`, `app.js`, `fly.js`: canlı Python editörü,
  test tablosu, ödül grafiği ve sekiz popülasyon göstergesi eklendi. 3D sinek
  baş/göz/gövde/segmentli karın/altı bacak/iki kanat/anten geometrilerinden
  oluşur; döndürme/yakınlaştırma ve aktivite/ödül animasyonu vardır.
- `ui/vendor/`: Three.js r180, resmi `mrdoob/three.js` deposundan sabit tag ile
  indirildi; MIT lisansı ve kaynak URL/SHA-256 manifesti saklandı. Arayüz
  açılırken internet veya CDN gerekmez. Teknik başvuru:
  https://threejs.org/docs/ . Üretim Python bağımlılıklarına yeni paket eklenmedi.
- `tests/test_python_world.py`: 16 test eklendi; gerçek Python çıktıları,
  operand sırası, ayrı süreç, kaynak enjeksiyonu/komut sınırı reddi, girdi
  sınırları, timeout cezası, nedensel geri bildirim, oturum öğrenme/donma,
  bölüm ortası ayar engeli ve HTTP origin/dosya yolu kontrolleri kapsanıyor.
  Tam suite: **241 passed in 18.40s**, kayıt `data/analysis/live_python_tests.json`.
- `experiments/check_live_ui.py`: gerçek Chrome/WebGL tarayıcı kontrolü
  eklendi. Playwright 1.63.0 sadece `.venv` geliştirme aracı olarak kuruldu;
  uygulamanın çalışması için gerekli değil. İlk testteki CSP uyumsuz
  string-predicate beklemesi fonksiyon-predicate ile düzeltildi; uygulamanın
  CSP'si gevşetilmedi. Canlı polling nedeniyle network-idle yerine DOM
  hazırlığı kullanıldı; yerel SVG favicon eklenerek gereksiz 404 giderildi.
- Tarayıcı sonucu **passed**, hata listesi boş. Gerçek 5 program / 5 readout
  güncellemesi; ödüller `[-0.75, -0.75, -0.5, -0.42, +1.0]`. Son program
  beş Python testinin hepsini geçti. Bu bir başarı garantisi/benchmark
  değildir; canlı döngünün uçtan uca doğrulamasıdır. Masaüstü ve 390 px mobil
  görünüm incelendi; yatay taşma yok. Sinek modelinin 3D görüntüsü görüldü.
  Kayıtlar: `data/analysis/live-ui/verification.json`, `desktop.png`,
  `fly-3d.png`, `mobile.png`. Oturum `data/runs/live-python/` altında korunuyor.
- `docs/live-python-lab.md` eklendi; kullanım, Python sınırları, ödül formülü,
  warm-start davranışı, kayıtlar ve 3D modelin biyolojik olmayan hareket
  eşlemesi açıklandı. README açılış komutu/bağlantı/görüntüyle güncellendi.
  `QFly_FlyCode_Gelistirme_Plani.md` eski GUI/Python kapsamını yeni kullanıcı
  talebine göre düzeltti; beden biyofiziği hâlâ yapılmış sayılmıyor.
- Önceki tamamlanmış genelleme işi de kapatıldı: `data/runs/generalization-controls/summary.json`
  ve `data/analysis/generalization_report.md` eklendi. Identity yeni sayılarda
  %56,33, uzak sayılarda %53; aynı etiketli karma görevlerde %24,67. Konum
  eşlenmiş replay karma görevde %25,33; görev anlamının örneklerden genel
  olarak öğrenildiği iddiası desteklenmedi. Bu bulgu sonraki Python eğitimini
  yönlendirecek; kayıplar yeni arayüz tarafından gizlenmiyor.
- Kalan ana ürün işleri: karma Python görevlerini örneklerden öğrenmeyi
  güçlendirmek ve Python dil/eylem kapsamını genişletmek. Ardından tam oturum
  geri yükleme ve daha uzun kontrollü eğitim gerekir. İlk canlı 3D/Python
  döngüsü tamamlandı; genel Python kodlayan ajan hedefi tamamen bitmedi.
- Son bütünlük kontrolü: sunucu 127.0.0.1:8765'te cevap veriyor ve duraklatılmış;
  10.000 nöron / 95.982 bağlantı doğrulandı. Altı kaynak araştırma endpoint'i
  ve UI oturumunun kaynak model hash'i değişmedi. Three.js manifest hash'leri
  ve yeni belge bağlantıları doğrulandı; on yeni uygulama/test/UI dosyasının
  SHA-256 değerleri `data/analysis/live-python-verification.json` içine yazıldı.

### 26 Eylül: genelleme ve aktivite kontrollü değerlendirme — çalışma kaydı

- Increment öncesi üç ana iş tanımlandı: (1) Stage 1–2 genellemesini ölçmek,
  (2) aktivite düzeyi benzer kontrollerle katkıyı ayırmak, (3) bulgulara göre
  Stage 1–2'yi güçlendirip geçiş kararı vermek. İlk ikisi bu değerlendirmede
  ele alınıyor; toplam proje için kesin iş/deneme sayısı verilmedi.
- Eğitim yok: ölçekli + bias açık modelin seed 7/11/23, Stage 1/2 original
  endpoint'leri kullanılacak. Graf, popülasyonlar ve ağırlıklar korunacak.
- Stage 1 panelleri: referans, yeni örnek sayıları, uzak sayılar, daha önce
  eğitilmemiş constant_zero aktarımı. Stage 2 panelleri: referans, yeni örnek
  sayıları, uzak sayılar, aynı Stage 2 etiketi altında identity/constant_one/
  constant_zero karışımı. Aktarım ile aynı fonksiyonun yeni sayılarda
  çalışması ayrı raporlanacak; karışık görev başarısızlığı tek başına daha
  önce öğretilmeyen bir becerinin öğrenme hatası sayılmayacak.
- Kontroller: canlı özellik, sıfır özellik, kanal permütasyonu (her kararda
  sekiz değerin çoklu kümesi ve toplam aktivite birebir korunur), aynı token
  pozisyonunda başka eğitimsiz bölümlerden tüm özellik vektörünü tekrar
  oynatma. Son kontrol popülasyonlar arası ortak değişimi kaynak bankada
  korur; kapalı döngüdeki gerçek dağılım eşleşmesi ayrıca ölçülecek.
- Her panel/seed için 100 ayrı kaynak-bankası bölümü, dört kontrolün her
  birinde 100 değerlendirme bölümü planlandı: toplam 2.400 banka + 9.600
  değerlendirme, sıfır eğitim. Görev listeleri, RNG'ler, endpoint/kod hash'leri
  ve protokol sonuçlardan önce kaydedilecek. Önceki bölüm geri bildirimi
  her koşul içinde nedensel olarak korunur; gizli testler gözleme verilmez.
- `experiments/generalization_controls.py` eklendi: deterministik görev
  listeleri, eğitimden bağımsız kontrol RNG'si, konum bazlı vektör tekrar
  oynatma ve kanal permütasyonu; tüm bölümlerde ağırlık değişmezliği ve
  her karar öncesi sonlu / [-200,0] voltaj sınırı denetlenir. Gerçek kullanılan
  aktivite vektörleri ve kaynak satır indeksleri NPZ'ye, programlar ve başarı
  sınıfları JSONL'ye kaydedilir. Karışık görevde istenen ve üretilen fonksiyon
  türleri ayrı sayılır. Eksik banka konumu için genel havuz fallback sayısı
  açıkça raporlanır; sessizce sıfır sinyal üretilmez.
- `tests/test_generalization_controls.py` eklendi: sekiz test; yeni/eskiden
  görülen sayı ayrımı, seed tekrarı, karışık görevlerde sabit stage ipucu,
  tam aktivite çoklu kümesi korunumu, replay konumu ve çevrimleri,
  fallback raporu, bozuk banka reddi ve tüm bölüm değerlendirmesinde
  ağırlık/RNG değişmezliği ile sıfır müdahale kaydı kapsanıyor.
- Tam suite sonucu: **225 passed in 17.84s** (217 + 8), exit code 0;
  `data/analysis/generalization_tests.json` kaydedildi. Önceden doğrulanan
  Windows temp ACL sorunu nedeniyle proje içi yeni basetemp ile sandbox
  dışında çalıştırıldı. Üretim kodunda ve eski testlerde bu amaçla değişiklik
  yapılmadı. Değerlendirme `data/runs/generalization-controls/` altında başlıyor.

### 26 Eylül: readout bağımlılığı deneyi tamamlandı

Çıktı popülasyonlarına eğitim öncesi belirlenen sabit ölçekler uygulanınca
identity başarısı üç seed ortalamasında **%12,67 → %52,00** oldu. Aynı yeni
protokolde shuffled **%11,33**, frozen **%8,00**. Bias'ı tamamen kaldıran
varyant **%32,67**'de kaldı; sonraki referans ölçekli + bias açık modeldir.

| Original model | Stage 0 | Stage 1 | Stage 2 |
| --- | ---: | ---: | ---: |
| Önceki ham özellik + bias | %90,00 | %13,67 | %12,67 |
| Ölçekli + bias | %95,33 | %30,00 | %52,00 |
| Ölçekli, bias kapalı | %92,67 | %14,00 | %32,67 |

Ayrı ve eş seed'li tam bölüm müdahalesinde ölçekli + bias modelinin identity
başarısı canlı aktiviteyle **%51,67**, sıfır aktiviteyle **%13,00**, sabit
ortalama aktiviteyle **%31,00**. Böylece değişen nöral sinyalin karara katkısı
ölçülebiliyor. Koşullu dağılım tanısındaki Stage 2 TV değeri **0,000397 →
0,334143** yükseldi. Bu değer başarı yüzdesi değildir.

**Increment'e henüz geçilmedi ve önerilmiyor:** Stage 1–2 başarısı hâlâ düşük;
az sayıda seed ve görev kullanıldı. Shuffled kontrol aktivite dağılımını
eşlemez. Bulgular, özel biyolojik anatominin genel üstünlüğünü kanıtlamaz.
Sonraki sınırlı iş Stage 1–2'de genelleme ve aktivite düzeyi eşlenmiş
kontroller olmalı; genel program tercihi ile girdiye bağlı üretim ayrılmalı.

- **Deneyler:** 54 yeni koşu, 5.400 eğitim ve 10.800 pilot değerlendirme bölümü.
  Eski pilot yeniden eğitilmedi. Ek olarak 16.200 canlı/sıfır müdahale, 1.620
  koşullu tanı ve 2.700 sabit ortalama değerlendirme bölümü; bu sayılara
  değerlendiricinin ek greedy kontrolleri dahil değildir.
- **Bütünlük:** 81 endpoint (54 yeni + 27 eski) doğrulandı. Kayıt sayıları,
  bölüm sıraları, sonlu ağırlıklar, donmuş readout, bias kapalı sütun,
  ölçek/endpoint hash'leri ve ön kararlılık kapıları kontrol edildi. Eski
  27 modelin hash'leri önceki doğrulama kaydıyla aynı.
- **Yeni sonuç dosyaları:** `data/runs/readout-dependence/summary.json`,
  `verification.json`, `final_source_hashes.json`; ham/ölçekli/bias kapalı
  varyantların `*_diagnostics.json` ve `*_constant.json` dosyaları tamamlandı.
  Başlangıç üretim kodu hash'leri korundu; sonradan eklenen sabit kontrol ve
  değişen test dosyası son hash kaydında ayrıca yer alır.
- **Yeni rapor:** [readout_dependence_report.md](data/analysis/readout_dependence_report.md)
  protokolü, tüm kontrolleri, ölçümleri ve sınırlamaları içerir. Sayısal özet
  [summary.json](data/runs/readout-dependence/summary.json) içindedir.
- **Belgeler:** bu dosyanın tarihi, güncel sonuç özeti ve çalışma kaydı
  güncellendi; README yeni sonuca ve rapora yönlendirildi. Önceki pilot
  raporu tarihsel kayıt olarak korunur; eski sonuçlar yeniden yazılmaz.
- **Test ortamı:** 26 Eylül tekrar doğrulamasında Windows sandbox'ın eski ve
  yeni pytest geçici klasörlerini okuyamaması 80 fixture kurulum hatası
  üretti; 137 test geçti. Proje içi basetemp denemesindeki eksik üst klasör
  ayrıca düzeltildi. Kod/test mantığı değiştirilmeden tüm suite, yeni ve
  yalnızca proje içindeki bir basetemp ile sandbox dışında çalıştırıldı.
  Başarısız ortam denemeleri `test_verification_default_temp.json`,
  `test_verification_missing_parent.json`, `test_verification_sandbox_acl.json`
  olarak saklandı; son sonuç `test_verification.json` içine yazıldı:
  **217 passed in 19.70s**, exit code 0. Bu aşamadaki toplam 10 yeni testle
  önceki 207 testin tamamı da geçiyor. Test atlanmadı, test mantığı
  ortam sorunu için değiştirilmedi. Son rapor ve README bağlantıları doğrulandı.

### 22 Eylül: readout bağımlılığı deneyi — çalışma kaydı

- Kullanıcı isteği: bu aşamadaki her kod, test, config ve deney değişikliği bu
  bölümde dosyası, amacı ve sonucu ile kaydedilecek.
- Başlangıç bulgusu: 12 ms pencerenin çıktı hızları teorik maksimum hıza
  bölünüyor; özellikler bias girdisi 1'e göre küçük kalıyor. Önceki identity
  tanısında özellik sıfırlama TV değeri yaklaşık 0,000397 idi.
- Deney kararı: graf, LIF, ödül, popülasyon ID'leri ve eğitim bütçesini koruyarak
  eğitimsiz örneklerden sabit popülasyon ölçekleri hesaplamak; ölçeklenmiş
  özellikleri bias açık/kapalı koşullarında sınamak. Sıfır aktivite sıfır
  kalacak, gözlem readout'a doğrudan eklenmeyecek. Original/shuffled/frozen
  ve Stage 0–2, seed 7/11/23, aşama başına 100 bölüm korunacak. Önceki ham
  özellikli pilot referans olarak korunacak; bu çalışma tam faktöriyel tarama
  değildir. Increment veya iç plastisite eğitimi başlatılmayacak.
- Değerlendirme: aynı durumda özellik sıfırlamaya ek olarak bütün bölüm
  boyunca sıfır özellikli değerlendirme yapılacak. Ölçekler yalnızca gerçek
  grafın eğitim öncesi aktivitesinden çıkarılacak ve kontrollere aynen
  uygulanacak; sonuçlara göre yeniden ayarlanmayacak.
- `flycore/readout.py`: varsayılanı açık olan `include_bias` seçeneği eklendi.
  Kapalıyken bias özelliği sıfırdır; politika ve entropy gradyanı bias öğrenemez.
- `flycore/population.py`: sekiz pozitif, sonlu sabit ölçek ve [0,1] kırpma
  eklendi. Ham nöral aktivite ayrı kalır; `readout_activity()` yalnızca çıktı
  aktivitesini dönüştürür. Eğitimsiz sıfırlama müdahalesi nöral dinamikleri
  değiştirmez. Endpoint metadata'sına ölçek, bias ve müdahale durumu yazılır.
- `experiments/real_connectome_pilot.py`: yeni ölçek/readout ayarları config'den
  alınır; eski config'lerin varsayılan davranışı korunur.
- `experiments/diagnose_readout.py`: endpoint aynı ölçek/bias ile kurulur;
  koşullu dağılım tanısına 100'er bölümlük eş seed'li tam ve sıfır özellikli
  değerlendirmeler eklendi. Eğitim yapılmaz; eski sonuç dosyaları ezilmez.
- `experiments/readout_dependence.py`: protokolü eğitimden önce kaydeden yeni
  sürücü. Seed 2026, Stage 0–2'de 20'şer eğitimsiz bölümün aktivitelerinden
  popülasyon başına p95 ölçeği hesaplar; payda alt sınırı 1/64, sessiz kanalın
  kazancı 1. Aynı ölçekli bias açık/kapalı YAML'leri ve ham örnekleri kaydeder.
  Ölçek hesabı ödül/başarı etiketlerini kullanmaz. Kayıt yeri
  `data/runs/readout-dependence/`; sonuçlar 26 Eylül özetiyle tamamlandı.
- `tests/test_readout_dependence.py`: dokuz sınama eklendi; bias kapalıyken
  öğrenme/entropy/KL yolu, kesilmiş bağlantıda bypass olmaması, ölçek ve sıfır
  müdahalesinin LIF durumunu değiştirmemesi, sessiz kanal/ölçek sınırı,
  geçersiz ayarlar ve endpoint metadata'sı kapsanıyor. Tam suite sonucu:
  `.venv/Scripts/python.exe -m pytest -q` → **216 passed in 17.54s** (207 + 9).
- Eğitimsiz ölçek hazırlığı tamamlandı: 60 bölüm, 261 karar penceresi. Token
  sırasıyla kazançlar `[64, 32, 64, 64, 64, 64, 32, 32]`; tamamen sessiz kanal
  yok. En seyrek iki kanal pencerelerin yaklaşık %4,21 ve %2,30'unda aktif;
  ölçekleme yeni bilgi üretmez. Kırpılan pencere oranı kanal başına %0–3,45.
  `protocol.json`, `feature_samples.npy`, `feature_calibration.json`,
  `scaled_bias.yaml`, `scaled_no_bias.yaml` kaydedildi. Protokol ve ölçekler
  donduruldu; iki pilot ve eski pilotun eş bütçeli sıfırlama değerlendirmesi
  tamamlandı. Eski pilot ağırlıkları yeniden eğitilmedi.
- Tekrar üretilebilirlik için altı değişen kod/test dosyasının SHA-256
  değerleri `data/runs/readout-dependence/source_hashes.json` içine kaydedildi.
- İlk iki seed'in ölçeklenmiş sonuçlarında identity artışı görülünce yorum
  kontrolü genişletildi: `experiments/constant_activity_control.py` eklendi.
  Yeni eğitim/ayar taraması yapmadan aynı son durumları sabit ortalama özellik
  vektörüyle 100'er bölüm değerlendirir. Ortalama aynı eğitim öncesi 261
  örnekten, varyantın ölçeklemesinden sonra hesaplanır. Amaç, sıfır özellik
  kontrolünün ayıramadığı genel aktivite ile duruma göre değişen aktivite
  etkisini ayırmak. Bu ek analiz ilk sonuçlar görüldükten sonra tasarlandı;
  baştan belirlenmiş ana protokolün parçası olarak sunulmayacak.
- `tests/test_readout_dependence.py`: sabit aktivite müdahalesinin canlı
  aktiviteden bağımsızlığı ve değerlendirmede deepcopy ile doğru ajanı
  kullanması için bir test daha eklendi. Çalışan pilotun motoru veya ayarları
  değiştirilmedi; yeni dosya yalnızca eğitim sonrası değerlendirme içindir.

### Önceki aşama: 22 Eylül ham özellikli pilot

MaleCNS ham verisi artık fiziksel olarak `flybrain/malecns-v1.0/` altında;
eski `data/raw/malecns-v1.0/` yolu junction ile korunuyor. Üç bağlı alt ağ,
üç NT işaret politikası, 162 kombinasyonluk ağırlık taraması ve kararlılık
doğrulamasından sonra sınırlı Stage 0–2 pilotu tamamlandı.

Seçilen model: 10.000 nöron, conservative filtre sonrası 95.982 gerçek bağlantı,
`30 * log1p(synapse_count)` ağırlık büyüklüğü; 464 girdi ve 128 çıktı nöronu.
Üç seed, original/shuffled/frozen ve aşama başına 100 eğitim bölümü kullanıldı.
Original Stage 0/1/2 başarısı %90,00 / %13,67 / %12,67; shuffled sonuçları
%89,67 / %13,67 / %13,00. Nöral aktivite kararlı ve girdiye duyarlı olsa da
readout kararına etkisi zayıf; **increment'e geçiş önerilmiyor**.

[13 maddelik ölçüm ve pilot raporu](data/analysis/real_connectome_report.md)
ile [pilot kayıtları](data/runs/real-connectome-pilot/report.json) güncel sonucu
belgeler. Aşağıdaki mimari/pipeline ve sentetik deney bölümleri önceki aşamanın
kaydını korur; buralardaki “henüz gerçek veri eğitimi yok” ifadeleri bu pilot
öncesindeki duruma aittir. Yeni adaptör ve tanılar 27 test eklemiştir.

Bu belge projenin ne olduğunu, bugüne kadar nelerin yapıldığını, ölçülen
sonuçları ve açık işleri tek yerde özetler. Ayrıntılar için ilgili belgelere
bağlantı verilmiştir; buradaki sayılar o belgelerden ve `data/runs` altındaki
kayıtlardan alınmıştır.

---

## 1. Proje nedir?

QFly / FlyCode, Drosophila (meyve sineği) connectome verisinden esinlenen bir
nöral simülasyon + ödül temelli öğrenme prototipidir. Amaç, bir spiking ağın
(LIF nöronları) yalnızca görev girdileri, test sonuçları ve ödül sinyaliyle
küçük programlar üretmeyi öğrenmesidir. İlk somut hedef: `x -> x + 1`
(increment) programını sentezlemek.

Proje **biyolojik sinek emülasyonu veya bilinç iddiası taşımaz.** Bu, deneysel
bir yapay sinir sistemi çalışmasıdır ve her sonuç kontrol koşullarıyla birlikte
raporlanır.

Ana tasarım ilkesi: `FlyCore` world-agnostic çekirdektir; her deney ortamı bir
`World Adapter` olarak eklenir (şu an tek world: `CodeWorld` / FlyLang).

Uzun vadeli plan [QFly_FlyCode_Gelistirme_Plani.md](QFly_FlyCode_Gelistirme_Plani.md)
dosyasında (23 bölüm) yer alır.

---

## 2. Mimari ve dosya yapısı

```
observation → işaretli girdi kodlama → LIF simülasyonu → token seçimi (decoder)
           → FlyLang VM → World değerlendirmesi → reward → ağırlık güncellemesi
```

| Klasör / dosya | İçerik | Satır |
| --- | --- | ---: |
| `flycore/core.py` | Ajan: LIF simülasyonu, decoder, episode döngüsü | 188 |
| `flycore/neural.py` | LIF nöron modeli, sinaptik gecikme | 67 |
| `flycore/connectome.py` | `ConnectomeGraph`, CSV yükleme (`src,dst,weight,sign`) | 59 |
| `flycore/connectome_data.py` | `ConnectomeArchive` — memmap kenar deposu, alt graph projeksiyonu | 110 |
| `flycore/subgraph.py` | **Yeni:** subgraph YAML yükleyici — NT→işaret, ölçek, giriş/çıkış popülasyonu config'den | 110 |
| `flycore/plasticity.py` | Ödül modülasyonlu Hebbian / eligibility izleri | 30 |
| `flycore/readout.py` | Softmax çıktı katmanı, policy-gradient, KL sınırı | 150 |
| `flycore/training.py` | Ortak eğitim döngüsü | 92 |
| `flycore/batch_training.py` | Batch (16 program) güncelleme varyantı | 76 |
| `flycore/checkpoint.py` | V3 checkpoint (V1/V2 okunabilir) | 154 |
| `flycore/baselines.py` | shuffled / random graph kontrolleri | 27 |
| `flycore/flylang.py` | FlyLang VM (stack tabanlı, 8 token) | 71 |
| `worlds/code_world.py` | Program üretim ortamı | 77 |
| `worlds/evaluator.py` | Test çalıştırma, ödül hesabı | 88 |
| `worlds/curriculum.py` | Stage 0–3 görev tanımları | 24 |
| `experiments/train_flylang.py` | Tek koşu eğitimi CLI | 111 |
| `experiments/benchmark_learning.py` | Çoklu seed / stage / koşul benchmark | 132 |
| `experiments/compare_increment.py` | Ödül şekillendirme karşılaştırması | 65 |
| `experiments/probe_update.py` | Tek episode güncelleme sondası | 75 |
| `experiments/analyze_learning.py` | Öğrenme yörüngesi analizi | 96 |
| `experiments/download_connectome.py` | MaleCNS v1.0 indirici: pinned GCS URL, Range resume, sidecar, CRC32C/boyut/başlık doğrulama, atomik rename | 190 |
| `experiments/preprocess_connectome.py` | Feather → `edges.bin` + `neurons.parquet` + `graph_meta.json` (staging + atomik rename) | 165 |
| `experiments/inspect_connectome.py` | **Yeni:** arşiv sağlık raporu (ağırlık/derece dağılımı, NT, superclass) | 160 |
| `configs/` | `default`, `readout`, `increment`, `increment_batch`, `increment_bounded`, `increment_guarded`, `datasets/malecns-v1.0.json`, `subgraph/TEMPLATE.yaml` | — |
| `tests/` | 18 test dosyası, 180 test | ~1700 |
| `docs/` | 6 deney/durum raporu (+ `connectome-pipeline.md`) | — |

Toplam kaynak kodu ≈ 2.500 satır (testler hariç). Bağımlılıklar: numpy, pandas,
pyyaml, pytest, pyarrow, google-crc32c.

### FlyLang

Token seti: `INPUT, CONST_0, CONST_1, ADD, SUB, MUL, OUTPUT, STOP`. VM stack
tabanlıdır; bilinmeyen komut, stack taşması, adım/program sınırı ve tamsayı bit
sınırı denetlenir. Üretilen program hiçbir zaman Python olarak çalıştırılmaz.

### Curriculum

| Stage | Görev | Örnek çözüm | Durum |
| --- | --- | --- | --- |
| 0 | Geçerli sonlanma | `STOP` | Çözülüyor |
| 1 | Sabit çıktı 1 | `CONST_1 OUTPUT STOP` | %97,7 (3 seed) |
| 2 | Identity | `INPUT OUTPUT STOP` | %99,7 (3 seed) |
| 3 | Increment | `INPUT CONST_1 ADD OUTPUT STOP` | %62,9 ort. (9 seed), seed'e duyarlı |
| 4–5 | Aritmetik, koşul, bellek | — | Henüz yok |

Stage komutla seçilir; otomatik geçiş yoktur.

---

## 3. Bugüne kadar tamamlanan iş

Plan belgesindeki geliştirme sırasına göre:

| # | Adım | Durum |
| --- | --- | --- |
| 1 | Veri ve preprocess pipeline | ✅ indirme + doğrulama + arşiv + sağlık raporu + subgraph config (bkz. §5) |
| 2 | Minimal nöral simülasyon ve graph | ✅ |
| 3 | Input/Output population ve action decoding | ✅ (3 decoder modu: `spikes`, `policy`, `uniform`) |
| 4 | FlyLang prototipi | ✅ (v0.1, 8 token) |
| 5 | Reward-modulated learning | ✅ (Hebbian + softmax readout policy-gradient) |
| 6 | Baseline karşılaştırmaları | ✅ (original / shuffled / random / frozen / uniform) |
| 7 | İlk gerçek görev eğitimi | ✅ sentetik graph üzerinde; gerçek connectome üzerinde ❌ |

Ek olarak tamamlanan altyapı: telemetri (`metrics.jsonl`, `summary.json`,
`report.json`), V3 checkpoint ve `--resume`, seed tekrarlanabilirliği, action
maskeleme, entropy warmup, KL politika sınırı, batch eğitimi, öğrenme yörüngesi
analiz aracı.

---

## 4. Deney sonuçları (kronolojik)

Tüm deneyler **sentetik graph** üzerindedir: 62 LIF nöronu, 432 sabit
bağlantı, öğrenen kısım softmax çıktı katmanı (`plasticity.learning_rate: 0`).

| Deney | Konfig | Sonuç | Rapor |
| --- | --- | --- | --- |
| Entegrasyon smoke (Stage 2, 20 ep.) | `default.yaml` | Dört koşulda da %0 — yalnızca entegrasyon doğrulaması | README |
| Readout benchmark (Stage 1–3, 3 seed, 1000 ep.) | `readout.yaml` | Stage 1: %97,7, Stage 2: %99,7; frozen %5 / %8. **Increment 3 seed'de de öğrenilemedi** | [readout-experiment.md](docs/readout-experiment.md) |
| Increment ödül şekillendirme (3000 ep.) | `increment.yaml` | baseline %0 → keşif değişikliği %33,3 → birleşik %57,3; bağımsız 3 seed'de %35,7 (%98, %2, %7) | [increment-experiment.md](docs/increment-experiment.md) |
| Politika kararlılığı (6 seed, 3000 ep.) | `increment_bounded` / `increment_guarded` | Mevcut yöntem %76,5; baştan KL sınırı %0,3; ödüle bağlı sınır %71,7. Sınırlama iyileştirmedi | [policy-stability-experiment.md](docs/policy-stability-experiment.md) |
| Keşif analizi (9 seed) | `increment.yaml` | 9/9 seed doğru programı en az bir kez buluyor; 6/9 seed %80 pencere eşiğine ulaşıyor; seed 11, 47, 59 pekiştiremiyor (%1, %2, %7) | [discovery-and-batch-experiment.md](docs/discovery-and-batch-experiment.md) |
| Batch 16 (9 seed, 3000 ep., 188 güncelleme) | `increment_batch.yaml` | **Başarısız:** ort. %0,11 (mevcut yöntem %62,89). 0/9 seed eşiğe ulaştı | aynı belge |

**Geçerli varsayılan yöntem:** `configs/increment.yaml` (ödül şekillendirme +
entropy warmup, KL sınırı kapalı, batch yok). Sonraki denemeler (KL sınırı,
batch) bunu geçemedi ve deneysel seçenek olarak tutuluyor.

**Öğrenme sorusu netleşti:** Sorun doğru programı *keşfetmek* değil (her seed
buluyor), seyrek başarıları *güvenilir üretime dönüştürmek*.

Kayıtlar: `data/runs/` altında 16 koşu klasörü + 2 analiz JSON'u.

---

## 5. Gerçek connectome verisi: pipeline tamamlandı (21 Eylül, akşam)

Ayrıntılı belge: [docs/connectome-pipeline.md](docs/connectome-pipeline.md).

### Veri durumu

| Adım | Durum |
| --- | --- |
| Üç ham MaleCNS v1.0 tablosu (`data/raw/malecns-v1.0/`) | ✅ indirildi; boyut + yayıncı CRC32C + SHA-256 makbuzla doğrulandı (HEAD başlıkları da manifest ile eşleşiyor) |
| `manifest.json` makbuzu | ✅ `verified_at 2026-09-21T14:36Z` |
| Arşiv `data/processed/malecns-v1.0-traced/` | ✅ `edges.bin` (409 MB), `neurons.parquet`, `neuron_ids.npy`, `graph_meta.json`, `health.json` |
| `--verify` (checksum + kenar aralığı) | ✅ geçti |

### Sağlık raporu özeti (`health.json`)

| Ölçüm | Değer |
| --- | ---: |
| Traced nöron | 165.122 (annotasyonda 211.577) |
| Kenar (her iki ucu Traced) | 25.563.197 (ham 151.856.684 satırdan) |
| Korunan sinaps | 124.025.046 (ham 311.833.243) |
| İzole nöron / öz-bağlantı | 535 / 101 |
| Kenar ağırlığı (sinaps) min / medyan / p95 / p99 / max | 1 / 2 / 17 / 46 / 2.591 |
| Giriş derecesi medyan / p99 / max | 100 / 861 / 11.526 |
| Çıkış derecesi medyan / p99 / max | 113 / 797 / 11.203 |
| NT: ach / glu / gaba / his / unclear / eksik | 103.718 / 29.296 / 22.055 / 5.910 / 3.100 / 502 |
| İşaretlenebilir (ach+gaba+glu) / işaretlenemeyen nöron | 155.069 / 10.053 (bağlı olan 9.535) |

Superclass bazında: `ol_intrinsic` 89.390, `cb_intrinsic` 32.160, `vnc_intrinsic`
13.151, `visual_projection` 9.201; `ol_sensory` (4.114) tamamen histaminerjik,
`vnc_motor` (708) çoğunlukla `unclear`/glutamat.

### Kodda yapılanlar

- **İndirici** yeniden yazıldı; 27 testle (yerel HTTP sunucusu) resume, Range
  reddi, yanlış `Content-Length`, CRC uyuşmazlığı, redirect, kesik aktarım,
  nihai dosyanın korunması ve makbuzun ancak tam doğrulamayla yazılması sınanıyor.
- **Preprocess** staging dizinine yazıp atomik yeniden adlandırıyor; 12 test.
- **`ConnectomeArchive` / `flycore/subgraph.py`**: 21 test; global ID ↔ local
  index karışması, `reject`/`exclude`, ölçek ve işaret uygulanması doğrulandı.
- **`inspect_connectome.py`** sağlık raporu; 3 test.
- **`train_flylang` / `benchmark_learning`**: `--subgraph <yaml>` seçeneği;
  `graph_projection.json` koşu klasörüne yazılır; 3 uçtan uca test. Sentetik
  varsayılan ve `--connectome` CSV yolu değişmedi.

### Henüz yapılmayan

- Gerçek arşiv üzerinde **hiç eğitim çalıştırılmadı** (bilinçli olarak).
- Alt ağ seçim stratejisi ve dolu bir `configs/subgraph/*.yaml` yok.

---

## 6. Sonraki adımlar (önerilen sıra)

1. **Alt ağ stratejisi kararı** (`health.json` + `docs/connectome-pipeline.md`
   "açık kararlar" bölümüne göre): hangi superclass/bölge, kaç nöron, hangi
   seçim ölçütü. Karar ayrı bir belgede gerekçelendirilmeli.
2. NT → işaret haritası (`glutamate` işareti, histamin, monoaminler, `unclear`)
   ve `weight_scale` + `min/max_weight` ilişkisi; sinaps dağılımı (medyan 2,
   p99 46) buna göre ölçek seçimini yönlendirir.
3. Giriş (54) ve çıkış (8) nöron seçimi — biyolojik değil mühendislik seçimi
   olduğu açıkça belgelenerek.
4. Dolu subgraph config ile önce **kısa smoke** (`--episodes 20`), sonra aynı
   increment protokolü (3000 ep., ≥3 seed, original/frozen/uniform/shuffled/random).
5. Sentetik tarafta açık soru: seyrek başarıyı pekiştirme (seed 11/47/59);
   öğrenme algoritması bu turda bilinçli olarak değiştirilmedi.

---

## 7. Hızlı komutlar

```powershell
# Kurulum ve test
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q

# Standart increment benchmark (sentetik graph)
.\.venv\Scripts\python.exe -m experiments.benchmark_learning --config configs/increment.yaml --stages 3 --seeds 7 11 23 --episodes 3000 --eval-episodes 100 --conditions original frozen uniform --output data/runs/my-increment-check

# Yörünge analizi
.\.venv\Scripts\python.exe -m experiments.analyze_learning data/runs/my-increment-check --output data/runs/my-analysis.json

# Gerçek veri pipeline'ı
.\.venv\Scripts\python.exe -m experiments.download_connectome          # data/raw/malecns-v1.0 (doğrulanmış dosyaları atlar)
.\.venv\Scripts\python.exe -m experiments.preprocess_connectome        # data/processed/malecns-v1.0-traced (mevcutsa reddeder)
.\.venv\Scripts\python.exe -m experiments.inspect_connectome data/processed/malecns-v1.0-traced --verify --output data/processed/malecns-v1.0-traced/health.json
.\.venv\Scripts\python.exe -m experiments.train_flylang --config configs/increment.yaml --subgraph configs/subgraph/<ad>.yaml --episodes 20 --seed 7
```

Çıktı klasörleri yeni olmalıdır; mevcut bir klasör `--resume` olmadan tekrar
kullanılmaz.

---

## 8. Yorumlama sınırları

- Sonuçlar sentetik, tam bağlı 62 nöronluk graph'a aittir; biyolojik topoloji
  hakkında hiçbir iddia taşımaz.
- Öğrenen bileşen klasik policy-gradient softmax katmanıdır; connectome
  ağırlıkları bu deneylerde sabittir.
- Gizli testler aynı aritmetik görevin farklı sayılarıdır; genel programlama
  yeteneği ölçmez.
- Tek bir tesadüfi doğru program başarı sayılmaz; başarı oranı, eğitim sonrası
  sabit politikadan örneklenen 100 programla ölçülür.
- Gerçek connectome yüklemek tek başına sinek beynini emüle etmek anlamına
  gelmez; işaret ve ölçek simülasyon varsayımlarıdır.
