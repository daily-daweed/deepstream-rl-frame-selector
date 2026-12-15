<div align="center">

# 🎯 Adaptive 2-Shot RL Golden-Shot Selector

**Real-Time Sequential Optimal-Stopping & Quality-Weighted Embedding Fusion for Multi-Camera Video Face Recognition**

[![Language: English](https://img.shields.io/badge/Docs-English-blue.svg)](README.md)
[![Language: Persian](https://img.shields.io/badge/Docs-%D9%81%D8%A7%D8%B1%D8%B3%DB%8C-green.svg)](README.fa.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Policy: Masked PPO](https://img.shields.io/badge/RL-Masked%20PPO-orange.svg)](#2-adaptive-2-shot-mdp-formulation)
[![Inference: C++17 Header](https://img.shields.io/badge/C%2B%2B17-~3%20%C2%B5s%2Fface-brightgreen.svg)](#zero-dependency-c17-deployment)
[![Target: 720p Stride-2](https://img.shields.io/badge/Profile-1280%C3%97720%20%7C%20Stride%202-purple.svg)](#benchmark-results-720p-stride-2)

</div>

---

## Table of Contents
- [Why We Built This](#why-we-built-this)
- [Core Idea & System Architecture](#core-idea--system-architecture)
- [Method Details](#method-details)
  - [1. Camera-Agnostic Similarity Regressor](#1-camera-agnostic-similarity-regressor)
  - [2. Adaptive 2-Shot MDP Formulation](#2-adaptive-2-shot-mdp-formulation)
  - [3. Quality-Weighted Embedding Fusion](#3-quality-weighted-embedding-fusion)
- [Benchmark Results (`720p`, `Stride-2`)](#benchmark-results-720p-stride-2)
- [Zero-Dependency C++17 Deployment](#zero-dependency-c17-deployment)
- [Repository Structure & Usage](#repository-structure--usage)
- [Related Repositories (Modular Ecosystem)](#related-repositories-modular-ecosystem)
- [Call for Datasets & Contributions](#-call-for-datasets--contributions)

---

## Why We Built This

In multi-camera real-time face recognition pipelines (e.g., **NVIDIA DeepStream + TensorRT** on Jetson edge devices), running a face recognition backbone (**ArcFace**) and vector gallery search (**FAISS**) on *every tracked frame* does not scale across 4+ live RTSP streams.

Conversely, common shortcuts fail in opposite ways:
1. **Immediate (Frame-0) Shooting:** Triggers when a subject first enters the frame—typically blurred, small, or in extreme profile—yielding only **`33.24%`** known recognition accuracy.
2. **Static Geometric Heuristics:** Hand-tuned thresholds over bounding-box size, roll/yaw, and confidence (`40.21%` accuracy) cannot tell whether waiting a few more frames will produce a sharper frontal view or cause the track to vanish out of frame (`17.26%` vanish rate), nor do they align well with ArcFace's actual embedding separability.
3. **Per-Frame Heavy CNN Quality Models:** Evaluating an extra deep Face Image Quality Assessment (FIQA) backbone on every active face at every frame consumes GPU budget that is badly needed for multi-stream detection.

**Our Solution:** Formulate live "when-to-shoot" decision-making as a **Sequential Optimal-Stopping + Adaptive 2-Shot Verification problem** solved with **Masked PPO**:
* Runs at **~3 µs per face on CPU** using a zero-dependency exported C++17 header (`rl_golden_shot_policy.hpp`).
* Learns *temporal trajectories* (motion, blur recovery, pose symmetry trend, frame-boundary exit risk) to wait only when better frames are likely.
* Fires **Shot 1** cleanly, reads real **FAISS** feedback (`top1_sim` and `top1 - top2` margin), and decides whether to stop immediately (`CONFIRM_STOP`) to save GPU or capture a diverse **Shot 2** for **Quality-Weighted Vector Fusion**.
* Boosts recognition accuracy on `720p` (`stride = 2`) from **`40.21%` (C++ heuristic)** to **`67.56%`** while maintaining **`0.0%` Unknown False Accept Rate (FAR)** across `560` unknown test tracks.

---

## Core Idea & System Architecture

```mermaid
flowchart LR
    A["Tracker Frame ROI + 5 Landmarks + GPU Sobel"] --> B["8 Core Camera-Agnostic Features"]
    B --> C["Similarity Regressor (8 -> 32 -> 16 -> 1)"]
    C --> D["22D Temporal + Phase-2 State Vector"]
    D --> E["Masked PPO Actor-Critic (22 -> 64 -> 64 -> 4)"]
    E -->|"Action 0: WAIT"| A
    E -->|"Action 1 or 2: SHOOT Current / Best-Seen"| F["ArcFace 512D + FAISS Gallery Search"]
    F -->|"Shot 1 Feedback: top1_sim & margin"| D
    E -->|"Action 3: CONFIRM_STOP"| G["Accept Shot 1 Result"]
    F -->|"Shot 2 Executed"| H["Quality-Weighted Fusion: normalize(w1*e1 + w2*e2)"]
    H --> I["Final Identity / Unknown Decision"]
```

---

## Method Details

### 1. Camera-Agnostic Similarity Regressor
Instead of a brittle linear heuristic, a tiny **`SimilarityRegressor`** (`8 -> 32 -> 16 -> 1`, `833` weights with internal Z-score clamping) predicts expected ArcFace cosine quality `proxy_q` from **8 camera- and resolution-independent core features**:

| Feature | Description |
| :--- | :--- |
| `aspect_ratio` | Clamped bbox width/height aspect ratio |
| `area_ratio_sqrt` | Square-root normalized face area relative to frame resolution |
| `det_conf` | Detector confidence score |
| `roll_ratio` | Eye-line tilt ratio |
| `yaw_symmetry` | Nose-to-eye horizontal projection symmetry |
| `pitch_proxy` | Vertical eye–nose vs. nose–mouth ratio |
| `eye_dist_ratio` | Inter-ocular distance normalized by min bbox dimension |
| `edge_sobel` | 64×64 normalized GPU Sobel sharpness magnitude |

* **Training Objective:** Combines calibrated **`SmoothL1`** regression on known tracks with within-track **`Pairwise Ranking Loss`** across both known and unknown tracks, achieving **Pearson `r = 0.646`** (`fold_a`) and **`76.88%`** / **`85.08%`** within-track pairwise ordering accuracy.

---

### 2. Adaptive 2-Shot MDP Formulation

* **State Space (`22` dimensions):**
  * `8` core static geometric/sharpness features
  * `10` Phase-1 temporal dynamics (`delta_area`, `delta_sobel`, `delta_yaw`, `ema_delta_area`, `ema_delta_proxy`, `pred_sim_cur`, `pred_sim_best`, `ratio_to_max_dim`, `steps_since_best_norm`, `frames_waited_norm`)
  * `4` Phase-2 feedback features (`shots_taken`, `shot1_top1_sim`, `shot1_margin`, `cur_pred - shot1_pred`)
* **Masked Action Space (`4` actions):**
  * `0 — WAIT`: Defer embedding inference and cache candidate if it beats `best_seen`.
  * `1 — SHOOT_CURRENT`: Run ArcFace on the current frame.
  * `2 — SHOOT_BEST_SEEN`: Run ArcFace on the highest-scoring frame cached in the track window.
  * `3 — CONFIRM_STOP` *(unmasked only after Shot 1)*: Accept Shot 1 immediately without spending a second GPU call.
* **Phase-2 Cooldown & GPU Tax:** Enforces a minimum frame cooldown (`MIN_PHASE2_COOLDOWN = 4`) before Shot 2 so the second crop captures genuine pose/sharpness diversity, paired with a GPU compute penalty (`-0.30`) and rescue bonus (`+1.00`) when Shot 2 rescues a track missed by Shot 1.
* **Unknown Safety:** Strongly penalizes false positives (`-5.0` to `-6.5`) while rewarding clear, crisp captures of unknown subjects that stay safely below the gallery threshold.

---

### 3. Quality-Weighted Embedding Fusion
When Shot 2 is triggered, instead of taking `max(top1_sim)` (which inflates false positives on unknown subjects), the pipeline performs **quality-weighted vector fusion**:

$$w_i = \max(0.20,\ \text{proxy\_q}_i)^2, \qquad \mathbf{e}_{\text{fused}} = \frac{w_1 \mathbf{e}_1 + w_2 \mathbf{e}_2}{\|w_1 \mathbf{e}_1 + w_2 \mathbf{e}_2\|_2}$$

The fused 512D embedding is then matched against the FAISS gallery, simultaneously strengthening true identity separation and averaging out single-frame noise on unknown tracks.

---

## Benchmark Results (`720p`, `Stride-2`)

Evaluated on **`933` multi-camera CCTV tracks** (`373` known, `560` unknown) at `1280×720` resolution and `stride = 2` (~12.5 Hz effective decision rate), including strict **unseen-camera / unseen-identity holdout folds** (`fold_a_unseen` and `fold_b_unseen_cam04`):

![Adaptive 2-Shot RL vs Baselines Chart](results/phase1b_720p_s2_chart.png)

### Full Evaluation Suite (`933` Tracks)

| Method | Known Acc (%) ↑ | Unknown FAR (%) ↓ | Mean Sim ↑ | Mean Margin ↑ | Vanish Rate (%) ↓ | Avg Wait (ms) | Shots / Track |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Immediate (Frame 0) | `33.24%` | `0.0%` | `0.3249` | `0.1070` | `0.0%` | `0.0 ms` | `1.00` |
| C++ Heuristic Baseline | `40.21%` | `0.0%` | `0.3719` | `0.1375` | `17.26%` | `637.9 ms` | `1.00` |
| 1-Shot PPO (`720p_s2`) | `57.10%` | `0.0%` | `0.4542` | `0.2042` | **`8.68%`** | `825.8 ms` | `1.00` |
| **2-Shot Fusion PPO (Ours)** | **`67.56%`** | **`0.0%`** | **`0.4999`** | **`0.2357`** | `14.90%` | `1588.2 ms` | `1.51` |
| *Theoretical Oracle Ceiling* | *`88.47%`* | *`0.0%`* | *`0.5768`* | *`0.3171`* | *`0.0%`* | *`1272.2 ms`* | — |

### Unseen Holdout Generalization

| Split | Immediate | C++ Heuristic | 1-Shot PPO | **2-Shot Fusion PPO** | Rescued by Shot 2 | Unknown FAR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fold_a_unseen`** (`448` tracks) | `7.41%` | `12.96%` | `22.22%` | **`35.19%`** | `+5` tracks | **`0.0%`** |
| **`fold_b_unseen_cam04`** (`421` tracks) | `37.03%` | `44.30%` | `54.43%` | **`61.39%`** | `+22` tracks | **`0.0%`** |
| **3-Seed Mean (`full_suite`)** | — | — | `56.30%` | **`65.68%`** | `+53` (best seed) | **`0.0%`** |

> **Key Takeaway:** On `720p` multi-camera streams, the 2-Shot Fusion RL agent improves known identification accuracy by **+27.35 percentage points** (`+68%` relative gain) over the production heuristic and **+10.46 percentage points** over 1-Shot RL, with **`0.0%` Unknown FAR**.

---

## Zero-Dependency C++17 Deployment

`export_policy.py` exports both the `SimilarityRegressor` and the `2-Shot PPO` Actor network directly into a single standalone C++17 header ([`exported_720p/rl_golden_shot_policy.hpp`](exported_720p/rl_golden_shot_policy.hpp)) alongside `.onnx` graphs:

* **No LibTorch / ONNXRuntime required** at runtime for the RL selector.
* **Measured C++ Benchmark** ([`exported_720p/bench_policy.cpp`](exported_720p/bench_policy.cpp)): **`3.07 µs/face`** combined Regressor + Policy inference over `500,000` calls.
* Includes an `OnlineGoldenShotTracker` state machine tracking per-`(camera, track_id)` EMA slopes, cooldowns, Shot-1 FAISS feedback (`record_shot1_result`), and quality-weighted vector weights.

---

## Repository Structure & Usage

```text
deepstream-rl-frame-selector/
├── features.py                # 20D camera-agnostic feature extractor & C++ baseline formula
├── quality_regressor.py       # SimilarityRegressor (SmoothL1 + Pairwise Ranking)
├── env_golden_shot.py         # 1-Shot Masked-PPO simulator & episode loader
├── env_twoshot.py             # 2-Shot Adaptive MDP & quality-weighted embedding fusion
├── train_ppo.py               # Pure PyTorch Masked PPO trainer (1-Shot)
├── train_twoshot.py           # Full training & A/B evaluation suite (2-Shot vs 1-Shot vs C++)
├── extract_episodes.py        # Multi-camera CCTV episode & virtual gallery extractor
├── export_policy.py           # Pure C++17 header + ONNX exporter + numerical parity verifier
├── verify_repo.py             # Standalone checkpoint, ONNX & C++17 parity/latency verifier
├── video_benchmark.py         # Offline end-to-end video FPS & accuracy benchmark
├── checkpoints/               # Trained PyTorch weights (.pt)
├── exported_720p/             # Ready-to-include C++17 header, ONNX, and C++ parity source
├── results/                   # JSON evaluation metrics & comparison plots
├── requirements.txt
└── LICENSE
```

### Quick Start

1. **Clone & Verify Artifacts (No Videos Required):**
```bash
git clone https://github.com/daily-daweed/deepstream-rl-frame-selector.git
cd deepstream-rl-frame-selector
pip install -r requirements.txt
python verify_repo.py
```

2. **Train & Evaluate 2-Shot RL on Extracted Episodes:**
```bash
python train_twoshot.py \
  --data data/episodes_720p_s2.npz \
  --index-prefix data/rl_face \
  --tag 720p_s2
```

3. **Export Zero-Dependency C++17 Header & ONNX:**
```bash
python export_policy.py \
  --ckpt checkpoints/ppo_twoshot_720p_s2_best.pt \
  --out-dir exported_720p
```

---

## Related Repositories (Modular Ecosystem)

This project is being published as modular, interconnected repositories:

| Module | Role | Status / Link |
| :--- | :--- | :--- |
| **RL Golden-Shot Selector** *(this repo)* | Optimal-stopping & 2-shot fusion RL training, evaluation, C++17 header export | Active |
| **DeepStream Multi-Cam Face Pipeline** | Production C++17 / DeepStream / TensorRT / CUDA / FAISS / Redis edge pipeline | [daily-daweed/jetson-deepstream-face-pipeline](https://github.com/daily-daweed/jetson-deepstream-face-pipeline) |
| **Central Monitoring Dashboard** | Web dashboard, TCP event ingest & alert management | [daily-daweed/jetson-face-lcc-server](https://github.com/daily-daweed/jetson-face-lcc-server) |
| **Virtual RTSP Multi-Camera Streamer** | MediaMTX + FFmpeg hardware-ready virtual camera simulator for testing | [daily-daweed/virtual-rtsp-cameras](https://github.com/daily-daweed/virtual-rtsp-cameras) |
| **All-in-One Docker Suite** | Full Docker Compose + Git Submodules stack with live demo GIF | [daily-daweed/jetson-face-surveillance-suite](https://github.com/daily-daweed/jetson-face-surveillance-suite) |

---

## 🤝 Contributions, Issues & Dataset Sharing

If you run into any issues, spot a bug, or have suggestions and ideas to push accuracy or speed even further, **I would truly appreciate your feedback and contributions—let's build and improve this together!**

* **Bug Reports & Feature Ideas:** Please open an [Issue](https://github.com/daily-daweed/deepstream-rl-frame-selector/issues) with details or logs.
* **Closing the Oracle Gap (`67.56%` → `88.47%`):** Notice that the main bottleneck today is **limited diversity of real surveillance training tracks**, not model capacity. Contributions of benchmarks or datasets are warmly welcomed, especially:
  1. **Unconstrained Multi-Angle CCTV / Surveillance Videos paired with Reference Face Images** of the known subjects appearing in them (varying lighting, overhead angles, walking speeds, occlusions, and distance).
  2. **Hard Negative / Unknown Distractor Clips** to keep pushing Unknown False Accept Rates near zero under real-world compression artifacts.
* **Pull Requests & Experiments:** Testing lightweight FIQA signals (such as `CR-FIQA(S)`) as drop-in replacements or priors for `proxy_q`, `1080p` profile benchmarks, and recurrent (`GRU`) temporal policies.

Let's make it better together! 🚀

---

## License

Released under the [MIT License](LICENSE).
