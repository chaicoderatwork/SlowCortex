<p align="center">
  <h1 align="center">🧠 SlowCortex</h1>
  <p align="center"><strong>Slow-State Cortical Regularization for Predictive World Models</strong></p>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> •
  <a href="#key-features">Features</a> •
  <a href="#training-phases">Training Phases</a> •
  <a href="#project-layout">Layout</a> •
  <a href="#real-data-mode--preprocessing">Real Data</a>
</p>

---

A clean, validation-first open-source implementation that uses **real human brain signals (fMRI)** as a smart regularizer for compact predictive world models — applied only through a slow pooled latent state.

By aligning fast video latents with slower cortical timescales, SlowCortex pushes toward **biologically grounded AI**: world models that don't just predict pixels, but learn in a way that mirrors how the human brain understands the world. Built as an extension of our earlier [LeWorldModel](https://github.com/) work, this repo delivers dramatically stronger neural predictivity while keeping the core predictive modeling intact.

## Why This Matters

Most world models today are purely self-supervised on video. SlowCortex flips that: it lets **cortical supervision act as a selective teacher**, improving latent quality without breaking the model's ability to forecast the future. Early results show clear gains in brain alignment — bringing us closer to AI systems that think and learn more like humans.

## Key Features

- 🎥 **Compact JEPA-style** passive video world model
- 🧬 **Slow-state temporal aligner** that maps fast latents to fMRI-rate states
- 🔬 **Explicit causal HRF/FIR aligner** for accurate BOLD modeling
- 👤 **Subject-aware parcel prediction head**
- 🔁 **Three-phase training** (V0 → V1 → V2) with full ablation support

> Designed to be immediately useful — even before full Algonauts/CNeuroMod preprocessing is ready.

## What's Implemented

| Phase | Description |
|-------|-------------|
| **V0** | World-model-only baseline (predictive loss + SIGReg) |
| **V1** | Frozen backbone + brain readout (temporal aligner `G` + brain head `B`) |
| **V2** | Selective joint training with slow-state cortical regularization *(main experiment)* |

### Ablation Toggles

Clean toggles for every major ablation:

- ❌ No temporal alignment
- 🧠 Brain loss on fast vs. slow states
- 🚫 No predictive loss during joint phase
- 📊 Encoded vs. predictive trajectory supervision

## Quickstart

Run the synthetic smoke test in seconds:

```bash
# V0 — world model only
PYTHONPATH=src python3 -m slow_state_wm.cli \
  --config configs/v0_synthetic.yaml \
  --max-train-steps 2 --max-val-steps 1

# V1 — frozen backbone + brain readout
PYTHONPATH=src python3 -m slow_state_wm.cli \
  --config configs/v1_synthetic.yaml \
  --max-train-steps 2 --max-val-steps 1

# V2 — joint training with cortical regularization
PYTHONPATH=src python3 -m slow_state_wm.cli \
  --config configs/v2_synthetic.yaml \
  --max-train-steps 2 --max-val-steps 1
```

**Summarize results:**

```bash
PYTHONPATH=src python3 -m slow_state_wm.report_runs \
  --runs-dir runs --metric val/parcel_corr
```

> [!TIP]
> Run the full suite with one command (synthetic or real Algonauts data).
> For production-scale runs on Hyak, we provide a clean, timeout-proof staged workflow with resumable SLURM scripts.

## Project Layout

```
src/slow_state_wm/
├── models/
│   ├── backbone.py       # JEPA-style world model core
│   └── brain.py          # Temporal aligner, HRF/FIR, and parcel head
├── data.py               # Synthetic + manifest loaders
├── trainer.py            # Phase-aware training loop
└── cli.py                # Entry point
configs/                  # Ready-to-run config files
```

## Real-Data Mode & Preprocessing

Supports both **synthetic mode** and **real Algonauts 2025 data** via simple JSONL manifests. Includes official-style preprocessing scripts that respect train/val splits and the standard **4.47s hemodynamic delay**.

## Training Phases & Metrics

Full details on V0–V2, expected tensor shapes, and metrics are tracked across runs:

| Metric | Description |
|--------|-------------|
| **Predictive MSE** | Reconstruction quality of future frames |
| **Parcel-wise Pearson Correlation** | Brain alignment score |
| **Latent Isotropy** | Diversity of learned representations |

## Timescale Alignment

The brain signal is treated as a **delayed, temporally smeared target** — exactly as the hypothesis demands. This makes the regularization meaningful and the results interpretable.

> [!NOTE]
> The slow-state pooling explicitly bridges the gap between fast video frame rates and slow cortical BOLD signals, ensuring biologically valid supervision.

---

Built for **rapid experimentation and falsification**. Whether you're exploring brain-aligned world models, testing new regularization ideas, or scaling up on clusters, SlowCortex gives you a solid, reproducible foundation.

⭐ **Star** if you find it useful, and feel free to open issues or PRs — happy to collaborate on pushing this direction further!
