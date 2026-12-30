# MaleCNS v1.0 connectome pipeline — 21 Eylül 2026

Bu belge gerçek connectome verisinin projeye nasıl girdiğini, her adımda neyin
doğrulandığını ve hangi kararların **kodda değil config'de** verildiğini anlatır.
Sentetik graph deneyleri (`docs/*-experiment.md`) değiştirilmemiştir; regression
ve baseline olarak kalırlar.

## Veri kaynağı

| Alan | Değer |
| --- | --- |
| Veri kümesi | MaleCNS v1.0 (FlyEM / HHMI Janelia, Cambridge, MRC LMB, Google Research) |
| İndirme sayfası | <https://male-cns.janelia.org/download/> (yalnızca referans; hiçbir dosya buradan çekilmez) |
| Lisans | CC-BY-4.0 |
| Manifest | `configs/datasets/malecns-v1.0.json` |

Manifest'teki üç dosya doğrudan Google Cloud Storage nesne adresleridir ve
`generation` numarasıyla sabitlenmiştir (değişmez nesne):

```
https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/body-annotations-male-cns-v1.0-minconf-0.5.feather      (14.483.314 B, crc32c vjz9cg==)
https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/body-neurotransmitters-male-cns-v1.0.feather          (43.282.834 B, crc32c jcpNFg==)
https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/connectome-weights-male-cns-v1.0-minconf-0.5.feather  (1.051.241.946 B, crc32c dKRPVQ==)
```

21 Eylül 2026'da yapılan HEAD isteklerinde üç nesnenin `Content-Length`,
`x-goog-hash: crc32c` ve `x-goog-generation` değerleri manifest ile birebir
eşleşti; `Accept-Ranges: bytes` desteklendi. `validate_spec()` manifest'te
`storage.googleapis.com` dışı, sorgu dizisi içeren, `/download/` geçen veya
dosya adıyla bitmeyen URL'leri reddeder; `.../download/https://...` gibi
birleştirme hataları oluşamaz.

## 1. İndirme — `experiments/download_connectome.py`

```powershell
.\.venv\Scripts\python.exe -m experiments.download_connectome            # -> data/raw/malecns-v1.0
```

Garanti edilen davranışlar (hepsi `tests/test_download_connectome.py` içinde
yerel HTTP sunucusuyla sınanır, internet gerekmez):

- Dosya `<ad>.part` olarak akar; `<ad>.part.json` sidecar'ı URL/boyut/CRC
  kaydeder. Tamamlanan `.part` yalnızca **boyut + CRC32C** doğrulanınca
  atomik olarak nihai ada taşınır.
- Mevcut `.part`: sidecar manifest ile uyuşuyorsa veya (eski araçla yazıldığı
  için) sidecar yoksa **resume** edilir; sidecar farklı bir kaynağı gösteriyorsa
  ya da dosya manifest boyutundan büyükse nedeni loglanır ve baştan başlanır.
- Resume `Range: bytes=<offset>-` ile yapılır; `206` yanıtında `Content-Range`
  ve toplam boyut denetlenir. Sunucu Range'i yok sayıp `200` dönerse dosya
  sıfırdan güvenle yeniden yazılır (loglanır).
- `Content-Length` beklenen kalan bayt sayısıyla eşleşmezse, sunucu
  `x-goog-generation` / `x-goog-hash` başlıklarında farklı bir nesne
  bildirirse indirme açık hatayla durur.
- Kesilen aktarım (`IncompleteRead`, zaman aşımı, soket hatası) artan
  bekleme ile 3 denemeye kadar resume edilir; yeniden yönlendirmeler izlenir.
- Doğrulanmış nihai dosya bir daha indirilmez ve **asla üzerine yazılmaz**;
  bozuk nihai dosya silinmez, hata ile raporlanır.
- CRC uyuşmayan tam boyutlu `.part` silinir (aksi hâlde sonsuza dek bozuk
  dosyadan resume edilirdi); nihai dosya oluşmaz.
- `manifest.json` makbuzu (SHA-256 dahil) **bütün** dosyalar doğrulandıktan
  sonra yazılır.

## 2. Ön işleme — `experiments/preprocess_connectome.py`

```powershell
.\.venv\Scripts\python.exe -m experiments.preprocess_connectome          # -> data/processed/malecns-v1.0-traced
```

1. `manifest.json` makbuzu okunur; her ham dosya boyut, CRC32C ve SHA-256 ile
   makbuza karşı yeniden doğrulanır. Ham veri **değiştirilmez**.
2. Annotasyonlardan `status == "Traced"` nöronlar seçilir (`--status` ile
   değiştirilebilir), `bodyId`'ye göre sıralanır. Sıralı `bodyId` dizisi
   `neuron_ids.npy` (int64) olur; **kenarlar bu dizideki 0 tabanlı konumları
   kullanır, bodyId değil.**
3. Nörotransmitter tablosu `body` üzerinden eşlenir; `consensus_nt` ve
   `predicted_nt_confidence` `neurons.parquet`'e eklenir. Kaydı olmayan
   nöronlar `null` kalır ve sayılır.
4. 1 GB'lık bağlantı tablosu PyArrow record batch'leriyle akıtılır; yalnızca
   iki ucu da seçili olan satırlar `edges.bin`'e yazılır
   (`source:<u4, target:<u4, synapses:<u8>`, 16 B/kenar). Ağırlık ham sinaps
   sayısıdır; ölçekleme, kırpma veya işaret çıkarımı yapılmaz.
5. Çıktı önce `<output>.part` dizinine yazılır, `graph_meta.json` en son
   üretilir ve dizin atomik olarak yeniden adlandırılır. Hata olursa staging
   dizini kaldırılır; var olan çıktı asla üzerine yazılmaz.

`graph_meta.json`: nöron/kenar sayıları, dışlanan satırlar, ham/korunan sinaps
toplamları, öz-bağlantı (autapse) sayısı, izole nöron sayısı, NT dağılımı,
eksik NT kayıtları, üç dosyanın SHA-256'sı ve kaynak dosya makbuzu.

## 3. Sağlık raporu — `experiments/inspect_connectome.py`

```powershell
.\.venv\Scripts\python.exe -m experiments.inspect_connectome data/processed/malecns-v1.0-traced --verify --output data/processed/malecns-v1.0-traced/health.json
```

Memmap üzerinden batch'lerle: kenar ağırlığı min/median/max/yüzdelikler (tam
histogram), giriş/çıkış derece ve sinaps toplamı dağılımları, izole nöronlar,
NT dağılımı, işaretlenebilir (ach/gaba/glu) ve işaretlenemeyen nöron sayıları,
`superclass` bazında nöron/bağlı/işaretlenebilir sayıları ve medyan dereceler,
`somaSide`, en sık `type`'lar. Rapor alt ağ **seçmez**; seçim için girdi sağlar.

## 4. Alt ağ projeksiyonu — `flycore/subgraph.py`

Bir subgraph YAML'ı (`configs/subgraph/TEMPLATE.yaml`) şunları **açıkça**
bildirir; hiçbiri koddan çıkarılmaz:

| Alan | Anlamı |
| --- | --- |
| `archive` | Arşiv klasörü |
| `neurons.ids` / `ids_file` | Simüle edilecek global bodyId kümesi |
| `transmitter_signs` | `consensus_nt` → `-1 / 1`; nöronun **bütün** çıkan kenarlarına uygulanır |
| `unknown_transmitters` | `reject` (varsayılan öneri) veya `exclude`; dışlanan kenar sayısı kaydedilir |
| `weight_scale` | LIF ağırlığı = sinaps sayısı × ölçek; ardından `plasticity.min/max_weight` kırpması uygulanır |
| `input_neurons` | `2 × observation_size` global ID, önce pozitif sonra negatif kanallar |
| `action_neurons` | 8 global ID, `INPUT, CONST_0, CONST_1, ADD, SUB, MUL, OUTPUT, STOP` sırasıyla |

`ConnectomeArchive.simulation_subgraph()` seçili kümeyle indüklenen alt graph'ı
`ConnectomeGraph`'a (global ID'lerle) projekte eder. Local index'lerin global
ID sanılması testlerle engellenir. Sonuç `graph_projection.json` olarak koşu
klasörüne yazılır.

```powershell
.\.venv\Scripts\python.exe -m experiments.train_flylang --config configs/increment.yaml --subgraph configs/subgraph/<ad>.yaml --episodes 3000 --eval-episodes 100 --seed 7 --compare-baselines
.\.venv\Scripts\python.exe -m experiments.benchmark_learning --config configs/increment.yaml --subgraph configs/subgraph/<ad>.yaml --stages 3 --seeds 7 11 23 --episodes 3000 --eval-episodes 100 --conditions original frozen uniform shuffled random
```

`--subgraph`, `--connectome`/`--input-neurons`/`--action-neurons` ile
birleştirilemez. Sentetik varsayılan ve CSV yolu aynen çalışır.

## Kapsam dışı / açık kararlar

- Alt ağ seçim stratejisi (hangi nöronlar, hangi bölge, kaç nöron) henüz
  belirlenmedi; `inspect_connectome` raporuna göre karar verilip ayrı bir
  belgede gerekçelendirilecek.
- `glutamate → -1`, `histamine`, monoaminler ve `unclear` için işaret kararı.
- `weight_scale` ve `min/max_weight` ilişkisi; ham sinaps sayılarının dağılımına
  göre seçilmeli.
- Duyusal/motor popülasyon seçimi: mevcut FlyLang arayüzü 54 giriş ve 8 çıkış
  nöronu bekler; biyolojik olarak anlamlı bir eşleme yoktur, bu mühendislik
  seçimidir ve öyle raporlanmalıdır.
- Gerçek connectome yüklemek sinek beynini emüle etmek anlamına gelmez; LIF
  parametreleri, gecikmeler ve öğrenme kuralı önceki deneylerden devralınmıştır.
