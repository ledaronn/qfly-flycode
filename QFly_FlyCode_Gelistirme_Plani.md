# QFly / FlyCode — Geliştirme Planı

> Güncel kullanıcı yönlendirmesi: İlk ürün hedefi canlı 3D ortamda sınırlı
> Python kodu üreten, gerçek test sonucundan ödül/ceza alan connectome ajanıdır.
> Aşağıdaki eski aşama planında “3D dünya yapılmayacak” maddesi ilk prototip
> kapsamını anlatır; yeni kullanıcı isteğiyle 3D görselleştirme ve Python World
> aktif kapsama alınmıştır. Biyolojik beden/uçuş emülasyonu hâlâ ayrı bir iştir.
> Güncel uygulama ve değişiklik kaydı: [PROJE_DURUMU.md](PROJE_DURUMU.md).

> Amaç: Gerçek bir Drosophila connectome verisini bilgisayarda çalışan bir sinir ağı simülasyonuna dönüştürmek ve bu ağı ödül/ceza temelli plastisite ile önce basit bir programlama dili, ardından kısıtlı Python görevleri çözebilen bir ajana çevirmek.
>
> Bu proje **“gerçek sinek bilinci”** veya **“birebir biyolojik sinek emülasyonu”** iddiasında değildir. Connectome verisi, nöral dinamikler, plastisite ve giriş/çıkış eşlemeleri ile oluşturulan deneysel bir yapay sinir sistemi kullanılacaktır.

---

## 1. Proje hedefi

İlk büyük hedef:

> Drosophila connectome tabanlı bir ağ, yalnızca görev girdileri + test sonuçları + reward/punishment sinyalleri ile `x -> x + 1` gibi basit bir program sentezi görevini öğrenebilsin.

Uzun vadeli sıra:

1. **FlyCore** — connectome yükleme + nöral simülasyon + plastisite
2. **FlyLang** — çok küçük bir programlama dili
3. **Restricted Python** — güvenli ve sınırlı Python alt kümesi
4. **Python Code World**
5. Aynı FlyCore ile:
   - Okey World
   - Quantum World
   - başka deney ortamları

Ana prensip:

```text
                 FLY CORE
                    |
        +-----------+-----------+
        |           |           |
        v           v           v
   Python World   Okey World  Quantum World
```

FlyCore bir kez yazılacak. Her yeni deney yalnızca yeni bir `World Adapter` olacaktır.

---

# 2. Kesin kapsam

## Bu sürümde yapılacaklar

- Canlı 3D sinek, Python kod paneli ve test/ödül görünümü (ilk sürüm tamamlandı)
- Sınırlı Python şablonlarının gerçek Python sürecinde değerlendirilmesi

- Drosophila connectome verisini indirilebilir/işlenebilir biçimde kullanmak
- Nöronlar ve bağlantıları kompakt veri yapısına dönüştürmek
- Leaky Integrate-and-Fire benzeri bir nöral simülatör oluşturmak
- Input population ve output population mekanizması eklemek
- Reward-modulated plasticity uygulamak
- FlyLang isimli küçük sanal makine oluşturmak
- Program üretimini nöral aktiviteye bağlamak
- Programları güvenli sandbox içinde test etmek
- Reward'u test başarısından üretmek
- Eğitim telemetrisi ve checkpoint sistemi eklemek
- Random/shuffled baseline ağları ile karşılaştırma yapabilmek

## Bu sürümde yapılmayacaklar

- Gerçek sinek bedeninin bütün biyofiziği ve anatomik motor kontrolü
- Görsel sistemin tam biyolojik modeli
- Uçuş fiziği
- Quantum World
- Okey
- Doğal dil
- LLM'nin sinek yerine kod üretmesi
- İnternete açık kod çalıştırma
- İşletim sistemi komutlarına erişim
- Gerçek Python'un tüm sözdizimi
- “Bilinç”, “duygu”, “acı” gibi öznel durum iddiaları

---

# 3. Veri kaynağı

Tercih edilen veri:

## Janelia MaleCNS v1.0

Amaç:

- Beyin + ventral nerve cord içeren erkek Drosophila merkezi sinir sistemi connectome'u
- Gelecekte bedensel/sensory-motor deneylere geçiş için daha uygun temel

İlk aşamada yalnızca gerekli minimal veri kullanılmalı:

- neuron annotations
- neurotransmitter bilgisi
- aggregated neuron-to-neuron connection graph

Ham EM görüntüleri, skeleton paketleri veya tek tek tüm synapse koordinatları **ilk sürüm için indirilmemeli**.

### Beklenen başlangıç dosyaları

Örnek mantık:

```text
data/raw/
    neurons.csv
    neurotransmitters.csv
    connections.csv
```

Sonra preprocessing sonucu:

```text
data/processed/
    neurons.parquet
    edges.parquet

    graph/
        src.bin
        dst.bin
        weight.bin
        sign.bin
        neuron_meta.parquet
        graph_meta.json
```

> Not: Gerçek dosya adları veri kaynağının güncel indirme sayfasına göre uyarlanmalı.

---

# 4. Veri işleme

`tools/preprocess_connectome.py` oluştur.

Görevleri:

1. neuron ID'leri ardışık indekslere map et
2. bilinmeyen/bozuk kayıtları raporla
3. connection graph'ı temizle
4. bağlantı ağırlıklarını sakla
5. neurotransmitter bilgisinden mümkünse excitatory/inhibitory işaret tahmini üret
6. compact binary/NumPy/Parquet çıktı oluştur
7. checksum ve metadata yaz

Örnek metadata:

```json
{
  "dataset": "MaleCNS",
  "version": "1.0",
  "num_neurons": 0,
  "num_edges": 0,
  "preprocess_version": 1,
  "source_files": [],
  "created_at": ""
}
```

### Gereksinimler

- Raw data hiçbir zaman değiştirilmemeli.
- Preprocessing deterministik olmalı.
- Aynı veri + aynı ayarlar aynı çıktıyı üretmeli.
- `--small-subgraph` seçeneği eklenmeli.

Örnek:

```bash
python tools/preprocess_connectome.py \
  --input data/raw \
  --output data/processed \
  --small-subgraph 10000
```

Bu seçenek ilk prototip için 10K nöronluk alt ağ üretmekte kullanılabilir.

---

# 5. Repo yapısı

Önerilen yapı:

```text
flycode/
|
|-- README.md
|-- DEVELOPMENT.md
|-- pyproject.toml
|-- requirements.txt
|
|-- configs/
|   |-- default.yaml
|   |-- small_10k.yaml
|   |-- full_connectome.yaml
|   `-- flylang_curriculum.yaml
|
|-- data/
|   |-- raw/
|   |-- processed/
|   `-- checkpoints/
|
|-- flycore/
|   |-- __init__.py
|   |
|   |-- connectome/
|   |   |-- loader.py
|   |   |-- graph.py
|   |   `-- metadata.py
|   |
|   |-- neural/
|   |   |-- lif.py
|   |   |-- simulator.py
|   |   |-- populations.py
|   |   `-- state.py
|   |
|   |-- plasticity/
|   |   |-- eligibility.py
|   |   |-- reward_stdp.py
|   |   `-- rules.py
|   |
|   |-- io/
|   |   |-- sensory_encoder.py
|   |   |-- action_decoder.py
|   |   `-- interface.py
|   |
|   |-- reward/
|   |   |-- reward_signal.py
|   |   `-- scheduler.py
|   |
|   `-- checkpoints/
|       |-- save.py
|       `-- load.py
|
|-- worlds/
|   |-- base.py
|   |
|   `-- code_world/
|       |-- environment.py
|       |-- task.py
|       |-- evaluator.py
|       |-- curriculum.py
|       |-- reward.py
|       |
|       |-- flylang/
|       |   |-- tokens.py
|       |   |-- parser.py
|       |   |-- vm.py
|       |   `-- validator.py
|       |
|       `-- sandbox/
|           |-- runner.py
|           `-- limits.py
|
|-- baselines/
|   |-- random_graph.py
|   |-- shuffled_graph.py
|   `-- mlp_agent.py
|
|-- experiments/
|   |-- train_flylang.py
|   |-- evaluate.py
|   `-- compare_baselines.py
|
|-- telemetry/
|   |-- logger.py
|   |-- metrics.py
|   `-- events.py
|
|-- ui/
|   |-- app.py
|   |-- brain_view.py
|   |-- program_view.py
|   `-- metrics_view.py
|
|-- tests/
|   |-- test_connectome.py
|   |-- test_lif.py
|   |-- test_plasticity.py
|   |-- test_flylang.py
|   |-- test_sandbox.py
|   `-- test_training_loop.py
|
`-- tools/
    |-- preprocess_connectome.py
    |-- inspect_dataset.py
    `-- export_checkpoint.py
```

---

# 6. FlyCore API tasarımı

FlyCore mümkün olduğunca world-agnostic olmalı.

Örnek arayüz:

```python
class FlyCore:
    def reset(self, checkpoint=None):
        ...

    def inject_observation(self, observation):
        ...

    def simulate(self, duration_ms: float):
        ...

    def decode_action(self):
        ...

    def apply_reward(self, value: float):
        ...

    def save_checkpoint(self, path):
        ...

    def load_checkpoint(self, path):
        ...
```

World tarafı:

```python
class World:
    def reset(self):
        ...

    def observe(self):
        ...

    def step(self, action):
        ...

    def reward(self):
        ...

    def done(self):
        ...
```

Training loop:

```python
world.reset()
fly.reset()

while not world.done():

    observation = world.observe()

    fly.inject_observation(observation)
    fly.simulate(duration_ms=100)

    action = fly.decode_action()

    world.step(action)

    reward = world.reward()
    fly.apply_reward(reward)
```

Bu API daha sonra Python World dışında da kullanılacak.

---

# 7. Nöral model

İlk model:

## Leaky Integrate-and-Fire

Minimum state:

```text
membrane potential
spike state
refractory timer
incoming current
```

Basit denklem:

```text
tau_m * dV/dt = -(V - V_rest) + I
```

Threshold aşılırsa:

```text
spike = 1
V = V_reset
```

### Gereksinimler

- vectorized implementation
- mümkün olduğunca sparse graph kullanımı
- NumPy ilk prototip için yeterli
- gerekirse sonra:
  - Numba
  - PyTorch sparse
  - JAX
  - Rust/C++
  - CUDA

### İlk performans hedefi

10K nöronluk alt graf:

- hızlı test edilebilmeli
- dakikalar yerine saniyeler içinde episode çalıştırabilmeli
- deterministic seed desteklemeli

Tam connectome performansı ikinci aşama.

---

# 8. Input population

Programlama görevleri doğal sensory input değildir.

Bu nedenle görev bilgisi nöral popülasyonlara encode edilecek.

Örnek:

```text
TASK TYPE
INPUT VALUES
CURRENT PROGRAM STATE
EXECUTION RESULT
ERROR TYPE
```

Bunlar belirlenmiş input populations'a spike/current olarak çevrilir.

Örnek:

```text
input_populations:
  task_kind
  number_a
  number_b
  test_progress
  previous_reward
  syntax_error
  runtime_error
```

İlk sürümde basit population coding kullanılabilir.

Örneğin integer encoding:

```text
value = 5
```

belirli nöron grubunda rate-coded spike pattern'a çevrilir.

Daha sonra encoding yöntemleri deneysel olarak değiştirilebilir.

---

# 9. Output population

Sinek doğrudan metin yazmayacak.

Her program token'ı bir action olacak.

Örnek FlyLang v0.1:

```text
INPUT
CONST_0
CONST_1
ADD
SUB
MUL
OUTPUT
STOP
```

Output neurons farklı action population'larına bölünür.

Simülasyon penceresi sonunda:

```text
spike_count(INPUT)   = 44
spike_count(ADD)     = 12
spike_count(STOP)    = 4
```

En yüksek skor:

```text
INPUT
```

olarak seçilir.

### Tie-break

- deterministic random seed
- veya softmax sampling
- config üzerinden seçilebilir

Örnek:

```yaml
decoder:
  mode: softmax
  temperature: 0.8
```

---

# 10. FlyLang

Amaç: gerçek Python'dan önce çok küçük bir instruction set.

## FlyLang v0.1

Tokenlar:

```text
INPUT
CONST_0
CONST_1
ADD
SUB
MUL
OUTPUT
STOP
```

VM stack-based olabilir.

Örnek:

```text
INPUT
CONST_1
ADD
OUTPUT
STOP
```

Input:

```text
5
```

Output:

```text
6
```

### VM gereksinimleri

- deterministic
- no network
- no filesystem
- no subprocess
- maximum instruction count
- stack limit
- execution timeout gerekmeden instruction-count ile güvenli sonlandırma

Örnek:

```python
vm.run(
    program,
    input_value=5,
    max_steps=64,
)
```

Sonuç:

```python
ExecutionResult(
    valid=True,
    output=6,
    steps=5,
    error=None,
)
```

---

# 11. İlk curriculum

## Stage 0 — valid program

Amaç:

```text
STOP
```

veya geçerli instruction sequence üretmek.

Reward:

```text
invalid program    0.0
valid program      0.1
```

---

## Stage 1 — constant output

Görev:

```text
anything -> 1
```

Başarı örneği:

```text
CONST_1
OUTPUT
STOP
```

---

## Stage 2 — identity

Görev:

```text
x -> x
```

Program:

```text
INPUT
OUTPUT
STOP
```

---

## Stage 3 — increment

Görev:

```text
x -> x + 1
```

Hedef:

```text
INPUT
CONST_1
ADD
OUTPUT
STOP
```

Hidden tests:

```text
-4 -> -3
0  -> 1
1  -> 2
7  -> 8
21 -> 22
```

---

## Stage 4 — arithmetic

Görevler:

```text
x -> x - 1
x -> x * 2
```

---

## Stage 5 ve sonrası

FlyLang instruction set daha sonra genişletilecek:

```text
DUP
SWAP
LT
GT
EQ
JUMP
JUMP_IF
LOAD
STORE
```

Böylece:

- conditionals
- memory
- loops

eklenebilir.

---

# 12. Reward tasarımı

İlk sürümde reward sade tutulmalı.

Örnek:

```text
invalid program          0.00
valid but no output      0.05
program runs             0.10
25% tests pass           0.25
50% tests pass           0.50
75% tests pass           0.75
100% tests pass          1.00
```

İsteğe bağlı ceza:

```text
syntax/runtime error     -0.05
max-step timeout         -0.10
```

Ağır negatif cezalardan kaçınılmalı.

### Reward shaping deneysel olmalı

Config:

```yaml
reward:
  valid_program: 0.05
  executable: 0.10
  per_test_fraction: 0.85
  timeout_penalty: -0.05
```

Daha sonra “yalnızca final correctness reward” ile kontrol deneyi yapılmalı.

---

# 13. Reward-modulated plasticity

İlk hedef:

- tüm synapse'ları öğrenilebilir yapmak zorunlu değil
- kontrollü alt bölgelerde öğrenme açılmalı

Öneri:

```text
eligibility trace
+
global reward signal
```

Basit yaklaşım:

```text
pre spike
    |
post spike
    |
eligibility += f(delta_t)

sonra:

delta_w = learning_rate * reward * eligibility
```

### Gereksinimler

- reward gecikmesini destekle
- eligibility decay
- weight clipping
- learning-rate config
- learning on/off masks
- plasticity checkpoint
- telemetry

Örnek config:

```yaml
plasticity:
  enabled: true
  learning_rate: 0.0001
  eligibility_tau_ms: 1000
  min_weight: 0.0
  max_weight: 5.0
```

---

# 14. Eğitim episode'u

Bir episode:

1. task seç
2. hidden test set oluştur
3. brain state başlangıçlandır
4. input encode et
5. token üret
6. STOP veya max token sınırına kadar devam et
7. programı çalıştır
8. hidden tests'i uygula
9. reward hesapla
10. plasticity uygula
11. telemetry yaz
12. checkpoint koşulunu kontrol et

Örnek:

```text
Episode #5321

Task:
x -> x + 1

Generated:
INPUT
CONST_1
ADD
OUTPUT
STOP

Tests:
-4 -> -3  PASS
 0 ->  1  PASS
 8 ->  9  PASS

Reward:
1.0
```

---

# 15. Hidden tests

Ajan eğitimde test girdilerinin tamamını önceden görmemeli.

Her episode için:

```text
visible examples
+
hidden tests
```

ayrımı yapılabilir.

Örnek:

Visible:

```text
2 -> 3
5 -> 6
```

Hidden:

```text
-10 -> -9
0   -> 1
9   -> 10
81  -> 82
```

Ama ilk aşamada görevin formu doğrudan encode edilecekse visible example zorunlu değildir.

---

# 16. Sandbox

Gerçek Python aşamasına geçildiğinde kesin izolasyon şart.

## Yasaklar

Generated code:

- network kullanamaz
- filesystem okuyamaz/yazamaz
- subprocess açamaz
- shell çalıştıramaz
- import serbest olamaz
- environment variable okuyamaz
- process control yapamaz

İlk restricted Python yalnızca AST whitelist ile çalışmalı.

Örnek izin verilenler:

```text
FunctionDef
arguments
Return
Name
Constant
BinOp
Add
Sub
Mult
Compare
If
For
range
```

Yasak:

```text
Import
ImportFrom
Attribute
Call (whitelist dışı)
exec
eval
open
__import__
globals
locals
```

### Güvenlik

Kod mutlaka:

- ayrı process
- CPU time limit
- memory limit
- wall-clock timeout
- empty environment
- temporary isolated working directory

ile çalıştırılmalı.

---

# 17. Restricted Python'a geçiş

FlyLang başarıya ulaştığında mapping oluştur:

```text
FlyLang      Python

INPUT        function argument
CONST_1      1
ADD          +
SUB          -
MUL          *
OUTPUT       return
```

İlk hedef Python:

```python
def solve(x):
    return x + 1
```

Bu aşamada serbest karakter üretimi yok.

Token-based generation kullanılacak.

Örneğin vocabulary:

```text
def
solve
(
x
)
:
return
+
-
*
0
1
2
...
NEWLINE
INDENT
EOF
```

Daha sonra vocabulary büyütülebilir.

---

# 18. Baseline deneyleri

Gerçek connectome'un özel olup olmadığını görmek için zorunlu.

## A. Real Connectome

Orijinal graph.

## B. Shuffled Connectome

Aynı:

- neuron count
- edge count
- mümkünse degree distribution

korunup bağlantılar karıştırılır.

## C. Random Network

Benzer boyutta random graph.

## D. Conventional model

Küçük:

- MLP
- RNN
- reservoir

baseline.

### Ölçümler

```text
episodes_to_success
final_success_rate
hidden_test_accuracy
program_length
reward_curve
retention
generalization
catastrophic_forgetting
simulation_time
memory_usage
```

---

# 19. Telemetry

Her episode için minimum kayıt:

```json
{
  "episode": 5321,
  "task": "increment",
  "program": ["INPUT", "CONST_1", "ADD", "OUTPUT", "STOP"],
  "tests_passed": 10,
  "tests_total": 10,
  "reward": 1.0,
  "program_length": 5,
  "simulation_ms": 500,
  "wall_time_ms": 120,
  "active_neurons": 1234
}
```

Ek optional bilgiler:

```text
spike counts
population activity
weight delta stats
eligibility stats
reward history
decoder probabilities
```

Format:

```text
runs/<run_id>/
    config.yaml
    metrics.jsonl
    checkpoints/
    programs/
    summary.json
```

---

# 20. Checkpoint sistemi

Checkpoint şunları içermeli:

```text
network weights
membrane state (opsiyonel)
plasticity state
episode number
curriculum stage
random seeds
config hash
dataset version
```

Örnek:

```text
checkpoints/
    run_001/
        ep_000100.npz
        ep_001000.npz
        best.npz
```

Resume:

```bash
python experiments/train_flylang.py \
  --resume checkpoints/run_001/best.npz
```

---

# 21. UI / görselleştirme

UI ilk milestone için zorunlu değil.

Önce CLI çalışmalı.

Sonrasında basit masaüstü arayüz:

```text
+------------------------------------------------------+
| FLYCODE                                  RUNNING     |
+-------------------------+----------------------------+
| BRAIN ACTIVITY          | CURRENT TASK               |
|                         |                            |
| neuron activity         | x -> x + 1                 |
| spike graph             |                            |
|                         | PROGRAM                    |
| dopamine/reward         | INPUT                      |
|                         | CONST_1                    |
|                         | ADD                        |
|                         | OUTPUT                     |
|                         | STOP                       |
+-------------------------+----------------------------+
| TESTS                   | METRICS                    |
|                         |                            |
| -4 -> -3 PASS           | Episode 5321              |
|  0 ->  1 PASS           | Reward 1.0                |
|  8 ->  9 PASS           | Stage 3                   |
|                         | Sim speed x120             |
+------------------------------------------------------+
```

UI teknolojisi ilk aşamada serbest:

- PySide6
- DearPyGui
- web frontend

Ancak UI, FlyCore'dan ayrılmalı.

---

# 22. Komut satırı arayüzü

Minimum CLI:

```bash
python tools/preprocess_connectome.py --input data/raw --output data/processed

python experiments/train_flylang.py \
  --config configs/small_10k.yaml

python experiments/evaluate.py \
  --checkpoint data/checkpoints/best.npz

python experiments/compare_baselines.py \
  --config configs/small_10k.yaml
```

---

# 23. Config tasarımı

Örnek:

```yaml
seed: 42

dataset:
  path: data/processed
  max_neurons: 10000

simulation:
  dt_ms: 1.0
  decision_window_ms: 100
  refractory_ms: 2

neuron:
  v_rest: -65.0
  v_reset: -65.0
  threshold: -50.0
  tau_m_ms: 20.0

plasticity:
  enabled: true
  learning_rate: 0.0001
  eligibility_tau_ms: 1000

decoder:
  mode: softmax
  temperature: 1.0

flylang:
  max_tokens: 16
  max_vm_steps: 64

training:
  max_episodes: 100000
  checkpoint_every: 1000
  success_window: 100
  stage_threshold: 0.95
```

---

# 24. Milestone planı

## Milestone 0 — Repo temelini kur

Tamamlanma kriterleri:

- repo yapısı
- pyproject/requirements
- config loader
- logging
- unit test altyapısı

---

## Milestone 1 — Connectome preprocess

Tamamlanma kriterleri:

- raw graph yükleniyor
- compact format oluşturuluyor
- neuron/edge sayıları doğrulanıyor
- 10K subgraph export edilebiliyor
- tekrar çalıştırma deterministic

Test:

```bash
pytest tests/test_connectome.py
```

---

## Milestone 2 — LIF simulator

Tamamlanma kriterleri:

- synthetic küçük graph çalışıyor
- spike propagation doğrulanıyor
- deterministic seed
- 10K neuron graph çalışıyor

Test:

```text
input neuron stimulated
      ->
expected downstream neuron spikes
```

---

## Milestone 3 — Input/output populations

Tamamlanma kriterleri:

- observation encode ediliyor
- output population aktivitesi action'a çevriliyor
- birkaç synthetic test geçiyor

---

## Milestone 4 — FlyLang VM

Tamamlanma kriterleri:

Bu program:

```text
INPUT
CONST_1
ADD
OUTPUT
STOP
```

için:

```text
5 -> 6
-2 -> -1
```

doğru çalışmalı.

Parser/VM tam testli olmalı.

---

## Milestone 5 — Reward loop

Tamamlanma kriterleri:

- generated program VM'de çalışıyor
- hidden tests uygulanıyor
- reward üretiliyor
- reward FlyCore'a geri dönüyor

---

## Milestone 6 — Plasticity

Tamamlanma kriterleri:

- reward sonrası seçili synapse ağırlıkları değişiyor
- zero reward'da beklenen davranış
- negative reward destekleniyor
- weight limits korunuyor

---

## Milestone 7 — İlk öğrenme deneyi

Synthetic küçük ağ ile:

```text
x -> x + 1
```

öğrenilebildiğini göster.

Bu aşamada gerçek connectome zorunlu değil.

Ama training pipeline'ın gerçekten öğrenebildiği kanıtlanmalı.

---

## Milestone 8 — Real connectome

10K gerçek connectome subgraph'a geç.

Deney:

```text
Stage 0
valid program

Stage 1
constant output

Stage 2
identity

Stage 3
increment
```

Sonuçları kaydet.

---

## Milestone 9 — Baselines

Aynı task'ı:

- real graph
- shuffled graph
- random graph

üzerinde çalıştır.

Aynı budget kullanılmalı.

---

## Milestone 10 — Restricted Python

Yalnızca FlyLang Stage 3+ anlamlı başarı gösterirse başlanacak.

---

# 25. Başarı kriteri

İlk ciddi başarı:

```text
Gerçek connectome tabanlı ağ
+
reward-modulated plasticity
+
FlyLang

=> x -> x + 1
```

görevinde:

- hidden tests üzerinde yüksek doğruluk
- farklı input değerlerine generalization
- aynı programı yalnızca ezberlemek yerine görev yapısını öğrenme belirtisi
- random/shuffled baseline ile karşılaştırılabilir sonuç

### Önerilen minimum istatistik

En az:

```text
5 farklı random seed
```

Her model için raporla:

```text
median episodes-to-success
mean success rate
std dev
runtime
memory
```

---

# 26. Bilimsel dürüstlük kuralları

Projede şu ifadelerden kaçınılmalı:

```text
"Gerçek sinek düşündü."
"Sinek Python öğrendi."
"Bu bilinçli bir sinek."
```

Bunun yerine:

```text
"Drosophila connectome-constrained neural model"
"program synthesis task"
"reward-modulated plasticity"
"behavioral adaptation"
```

kullanılmalı.

Connectome tek başına gerçek sineğin eksiksiz beyni değildir.

Aşağıdaki kısımlar model varsayımıdır:

- neuron dynamics
- synaptic efficacy
- neurotransmitter effect mapping
- plasticity
- input encoding
- output decoding

Her varsayım config ve dokümantasyonda açık olmalı.

---

# 27. Kod kalite kuralları

- Python 3.12+
- type hints
- dataclass / pydantic gerektiği yerde
- black/ruff veya eşdeğeri
- pytest
- deterministic seeds
- hiçbir generated program host shell'e erişmemeli
- subprocess varsa yalnızca sandbox runner içinde ve liste argümanlarıyla
- `shell=True` yasak
- dataset path'leri config ile
- absolute hardcoded path yok
- raw data değiştirilmez
- training loop UI'dan bağımsızdır
- global mutable state minimum tutulur

---

# 28. Performans kuralları

İlk önce correctness.

Sonra profiling.

Optimizasyon sırası:

1. NumPy vectorization
2. sparse arrays
3. memory mapping
4. Numba
5. PyTorch/JAX
6. Rust/C++ extension
7. GPU

Başlangıçta gereksiz C++ yazılmamalı.

---

# 29. Codex için çalışma yöntemi

Bu projeyi tek seferde dev bir PR olarak yapma.

Her milestone ayrı tamamlanmalı.

Her milestone sonunda:

1. kod
2. test
3. kısa README/CHANGELOG notu
4. örnek çalıştırma komutu
5. başarı/başarısızlık çıktısı

oluştur.

Bir milestone başarısızsa sonraki milestone'a geçme.

Özellikle:

```text
Connectome -> LIF -> IO -> FlyLang -> Reward -> Plasticity
```

sırası bozulmamalı.

---

# 30. İlk yapılacak görev

İlk implementation görevi:

## TASK 001 — Repository bootstrap + FlyLang VM

Şunları oluştur:

```text
worlds/code_world/flylang/
    tokens.py
    parser.py
    vm.py
    validator.py

tests/
    test_flylang.py
```

FlyLang v0.1 instruction set:

```text
INPUT
CONST_0
CONST_1
ADD
SUB
MUL
OUTPUT
STOP
```

VM:

- stack-based
- max 64 instruction
- deterministic
- no external access

Aşağıdaki testler geçmeli:

```text
INPUT OUTPUT STOP
5 -> 5
```

```text
INPUT CONST_1 ADD OUTPUT STOP
5 -> 6
```

```text
INPUT CONST_1 SUB OUTPUT STOP
5 -> 4
```

```text
INPUT CONST_1 MUL OUTPUT STOP
5 -> 5
```

Invalid program güvenli biçimde hata döndürmeli.

Örnek sonuç:

```python
ExecutionResult(
    valid=False,
    output=None,
    error="STACK_UNDERFLOW",
)
```

Bu tamamlanmadan connectome koduna geçme.

---

# 31. İkinci görev

## TASK 002 — Connectome loader + synthetic graph test

Önce gerçek veri yerine küçük synthetic graph:

```text
A -> B
B -> C
A -> C
```

ile loader ve graph API oluştur.

Sonra gerçek dataset preprocess eklenecek.

Bu yaklaşım dataset indirme/format sorunlarının core architecture'ı bloklamasını engeller.

---

# 32. Nihai vizyon

Uzun vadede:

```text
                         FLY CORE
                            |
            +---------------+---------------+
            |               |               |
            v               v               v
       FlyCode          FlyOkey         QuantumFly
            |
            v
      Restricted Python
            |
            v
        Real Python
```

Tek bir nöral çekirdek:

- farklı world'lere bağlanabilmeli
- öğrenilmiş ağırlıkları checkpoint olarak taşıyabilmeli
- aynı “sinek” farklı deneylere aktarılabilmeli

Uzun vadeli en ilginç deneylerden biri:

```text
FlyCode'da eğitim alan aynı checkpoint
        ->
Okey World
        ->
Quantum World
```

ve önceki deneyimlerin yeni world'e transfer öğrenme sağlayıp sağlamadığını ölçmek.

---

# 33. En önemli kural

Projenin amacı sonucu önceden kanıtlamak değil.

Şunların hepsi geçerli sonuçtur:

```text
sinek modeli öğrenemedi
```

```text
yalnızca basit arithmetic öğrendi
```

```text
random graph daha iyi çalıştı
```

```text
real connectome belirli görevlerde avantaj gösterdi
```

```text
programming task transfer learning ortaya çıkardı
```

Sonuç ne olursa olsun kayıt altına alınmalı.

Bu nedenle tüm deneyler:

- reproducible
- versioned
- seeded
- logged
- baseline karşılaştırmalı

olmalıdır.
