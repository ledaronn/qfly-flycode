# QFly / FlyCode

![Python 3.13+](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-328%20passed-2ea44f)
![Connectome](https://img.shields.io/badge/MaleCNS%20v1.0-10%2C000%20neurons%20%7C%2095%2C982%20edges-8957e5)
![UI](https://img.shields.io/badge/UI-English%20%2F%20T%C3%BCrk%C3%A7e-0ea5e9)
![Status](https://img.shields.io/badge/Research-Active%20Prototype-blue)

> **An experimental *Drosophila* connectome-driven neural laboratory: a 10,000-neuron LIF network built from real MaleCNS v1.0 synaptic connectivity that generates bounded Python programs live in 3D and learns from input/output examples.**

<p align="center">
  <img src="docs/assets/desktop.png" alt="FlyCode Live Lab — 3D Brain, Virtual Habitat, Python Editor, and Test Runner" width="96%"/>
</p>

<p align="center">
  <img src="docs/assets/brain-live.png" alt="Live 3D Brain — 8,806 positioned MaleCNS neurons" width="48%"/>
  <img src="docs/assets/fly-3d.png" alt="3D Virtual Habitat and Live Python Code Generation" width="48%"/>
</p>

---

## Quick Start

Run the live 3D Python fly and neural activity lab locally:

```powershell
.\.venv\Scripts\python.exe -m experiments.live_fly
```

Open **http://127.0.0.1:8765** and click **Start**.

- **Bilingual UI (EN / TR):** Defaults to **English**; switch live between **EN** and **TR** from the top-right toggle (persisted in `localStorage`, or via `?lang=en` / `?lang=tr`).
- **Live Brain panel:** Orbit and inspect **8,806** neurons with real MaleCNS `somaLocation` coordinates (plus **1,194** unmapped neurons still simulated and searchable by `bodyId`). Toggle **Firing**, **Final voltage**, or **Neuron class**, filter input/output/firing populations, scrub 1 ms recorded spike frames, or switch between **Head region** and **Full CNS**.
- **3D Fly & `solve.py`:** The neural engine selects from 8 bounded Python commands (`INPUT`, `CONST_0`, `CONST_1`, `ADD`, `SUB`, `MUL`, `OUTPUT`, `STOP`), compiles `solve(x)` in an isolated `python -I -S -B` worker, evaluates it on test inputs, and returns reward/penalty feedback to the readout.
- **Persistent sessions:** Progress, weights, RNG states, and mid-program checkpoints are saved atomically (`live_state.npz`). **New round · keep learning** continues training; only **Start from base model** (or `--fresh`) opens a new branch.

---

## Latest Research Breakthrough (December 2026)

### Discovering Where Task Signal Lives in the 10,000-Neuron MaleCNS Connectome

After systematically ruling out readout learning rules, reward shaping, baselines, decision windows, neural history, interaction features, role splits, greedy decoding, frozen bias, and centered spike replay, a connectome-wide read-only probe ([connectome_signal_probe_report.md](data/analysis/connectome_signal_probe_report.md), [gain_voltage_probe_report.md](data/analysis/gain_voltage_probe_report.md)) revealed the exact physical bottleneck:

- In the stable calibrated `1x` LIF regime (`scale = 30.0`), only **8–9 of 128 output neurons** cross spike threshold (`-50 mV`), starving the 8-pool spike readout (`32.5–46.2%` heldout linear task separability).
- However, **71 of the exact same 128 output neurons** (and **1,588+ internal interneurons**) carry rich **subthreshold membrane voltage** signals — yielding **74.2% / 83.3% / 77.1%** heldout task separability across the 128 output neurons (and **85.4%–95.0%** inside internal interneurons), with **zero** new neurons, **zero** sensory bypass, and **zero** unstable gain changes.

### Z-Score Standardized 128-Neuron Voltage Readout (384 Episodes/Seed, 3 Seeds, 0 Timeouts)

Standardizing the active output neurons' subthreshold membrane voltage per neuron (label-free, calibrated on the train split only) and training with a frozen mean-folded initial bias (`freeze_bias=True`) + a per-task 8-trajectory own-discovery ring buffer ([zvoltage_budget_report.md](data/analysis/zvoltage_budget_report.md)) produced the **first controlled multi-task generalization** in the project:

<p align="center">
  <img src="docs/assets/zvoltage_breakthrough.svg" alt="MaleCNS Signal Probe and Z-Voltage 128-Neuron Readout Results" width="96%"/>
</p>

| Evaluation (384 ep, Greedy, 3 seeds) | `identity (x)` | `increment (x+1)` | `decrement (x-1)` | `double (2*x)` | New Tasks | All 4 Tasks | Identity on New Tasks |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Live (true examples)** | **17/24 (70.8%)** | **13/24 (54.2%)** | **13/24 (54.2%)** | **3/24 (12.5%)** | **29/72 (40.3%)** | **46/96 (47.9%)** | **2/72** |
| **Wrong examples (control)** | 3/24 (12.5%) | 2/24 (8.3%) | 5/24 (20.8%) | 0/24 (0.0%) | 7/72 (9.7%) | 10/96 (10.4%) | 26/72 |
| **Zero neural signal (control)** | 24/24 (100%) | 0/24 (0.0%) | 0/24 (0.0%) | 0/24 (0.0%) | 0/72 (0.0%) | 24/96 (25.0%) | 72/72 |

- **All 3 seeds (`7, 11, 23`) solved all 4 tasks simultaneously** under deterministic greedy decoding, with **0 timeouts** across 2,400 episodes and **0.0** weight reconstruction error on own-trace audit replay.
- **Strong causal proof:** Swapping to wrong-task examples causes a **4.6× drop** in total accuracy (`47.9% → 10.4%`), zeroing neural activity collapses new tasks to **0.0%**, and the `identity` shortcut on new tasks drops from **72/72 → 2/72**.
- **Strict promotion gate:** Because `double` (`12.5% < 25%`) and greedy `identity` (`70.8% < 75%`) are still just below the pre-registered promotion threshold, this research candidate has **not** been promoted to the live model yet.
- **Role-separated z-voltage follow-up ([zvoltage_role_report.md](data/analysis/zvoltage_role_report.md)):** Splitting the 128-neuron z-voltage readout into 3 independent position blocks (`pos 0`, `pos 1`, `pos 2+`) lifted greedy `double` (`12.5% → 20.8%`, reaching `50%` on `seed=7`) and explore new tasks (`18.1% → 22.2%`, `2×` above `wrong`), while reducing overall greedy accuracy (`47.9% → 34.4%`) due to 3× parameter fragmentation — pointing next to a **shared base + role residual** readout.

---

## Architecture & Philosophy

- **`flycore/`** — World-agnostic neural engine (`PopulationCore`, vectorized `PopulationLIF`, `RewardReadout` with `freeze_bias` and `activity_center`, `self_imitation`, checkpointing, and live session management).
- **`worlds/`** — Pluggable world adapters (`PythonCodeWorld`, `ExpressionWorld`, `EncodedWorld`, isolated `python_worker`, `FlyLang` VM, and curriculum splits).
- **`ui/`** — Zero-build local Three.js 3D brain + 3D fly habitat + live Python editor + bilingual `i18n.js` (`EN` / `TR`).
- **`experiments/`** — Reproducible research protocols, provenance-hashed studies, and strict own-trace audit scripts.
- **`tests/`** — **328 passing tests** covering LIF dynamics, connectome preprocessing, readout constraints, worker sandboxing, checkpoint integrity, and all research adapters.

### Scientific Boundaries

- **What this is:** A real measured *Drosophila* MaleCNS v1.0 connectome subgraph (**10,000** neurons, **95,982** conservative sign-filtered edges) simulated with LIF dynamics, driving a bounded Python subset (`8` stack/arithmetic tokens) via reward-modulated readout learning.
- **What this is not:** General-purpose Python programming, biological locomotion/flight emulation, or an LLM generating code at runtime. No LLM selects commands during execution.

---

## Connectome Data

Raw MaleCNS v1.0 tables (`165,122` traced neurons, `25,563,197` edges, `124,025,046` synapses) are **not** committed to Git due to size (>1 GB). Dataset provenance, URLs, and SHA-256 / CRC32C checksums are tracked in [`flybrain/malecns-v1.0/manifest.json`](flybrain/malecns-v1.0/manifest.json) and can be downloaded/preprocessed via `experiments/download_connectome.py` and `experiments/preprocess_connectome.py`.

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Latest full test suite: **328 passed** (`data/analysis/zvoltage_role_tests.json`).

---

## Research Log & Detailed Reports

Detailed experiment logs and audited reports (in Turkish, chronologically recorded in [`PROJE_DURUMU.md`](PROJE_DURUMU.md)):

- [384-Episode Role-Separated Z-Voltage + Ring-Buffer Replay](data/analysis/zvoltage_role_report.md)
- [384-Episode Z-Voltage + Ring-Buffer Replay](data/analysis/zvoltage_budget_report.md)
- [Per-Neuron Z-Score Standardized 128-Output Voltage Readout](data/analysis/zvoltage_replay_report.md)
- [Raw 128-Output Voltage Readout](data/analysis/voltage_replay_report.md)
- [Output Voltage & LIF Synaptic Gain Calibration](data/analysis/gain_voltage_probe_report.md)
- [10,000-Neuron Connectome Signal Probe](data/analysis/connectome_signal_probe_report.md)
- [Centered Frozen-Bias + Self-Imitation Replay](data/analysis/centered_replay_report.md)
- [Centered Zero-Mean Neural Readout](data/analysis/centered_readout_report.md)
- [Frozen-Bias Neural-Only Readout](data/analysis/frozen_bias_report.md)
- [Exploration vs Cool / Greedy Selection Evaluation](data/analysis/selection_evaluation_report.md)
- [Bounded Output-Distance Reward Shaping](data/analysis/distance_reward_report.md)
- [Live Python Lab Guide](docs/live-python-lab.md) · [Connectome Pipeline](docs/connectome-pipeline.md) · [Data & Testing](docs/data-and-testing.md)
