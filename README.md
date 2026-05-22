# 🏁 T.A.R.S. Driver
### IBM AI Race League — Behavioural Cloning Agent for TORCS

> A neural network trained purely from human demonstrations to race the **Corkscrew** circuit in TORCS.

---

| Track overview | On-board view |
|:-:|:-:|
| ![Track](docs/track.png) | ![Racing](docs/racing.png) |
---

## Table of Contents

1. [Method](#method)
2. [Project Structure](#project-structure)
3. [Configuration](#configuration)
4. [Setup](#setup)
5. [Usage](#usage)
6. [Best Time](#best-time)

---

## Method

### Behavioural Cloning (BC)

The agent learns to drive by **imitating human demonstrations**, with no reward function and no environment interaction during training. The pipeline is:

```
Human drives  →  CSV logs  →  Feature extraction  →  MLP training  →  Autonomous driving
```

#### Feature Vector

Each frame is encoded into a fixed-size feature vector fed to the network:

| Feature | Dim | Description |
|---|---|---|
| `speedX`, `speedY` | 2 | Longitudinal and lateral velocity (km/h) |
| `trackPos` | 1 | Lateral position on track (−1 left edge, +1 right edge) |
| `distFromStart` | 1 | Distance from start line (m) — used to derive sector ID |
| `angle` | 1 | Heading angle relative to track axis (rad) |
| `track[0..18]` | 19 | Rangefinder readings at 19 angles around the car (m) |

#### Network Architecture

The model is an `ActorMLP` with **sector-conditioned embeddings** — a learned lookup table that gives the network explicit positional awareness of where on the circuit it is.

```
distFromStart  ──►  Sector ID  ──►  Embedding (64-d)  ──┐
                                                          ├──►  Backbone MLP  ──►  Heads
Telemetry features (24-d)  ───────────────────────────────┘
```

**Backbone:** three linear layers (128 → 128 → 64 units) with BatchNorm, ReLU and Dropout(0.1).

**Output heads** (all independent):

| Head | Activation | Output |
|---|---|---|
| Steer | Tanh | `[-1, 1]` continuous |
| Accel | Sigmoid | `[0, 1]` continuous |
| Brake | BCE | `[0, 1]` continuous |
| Gear | Softmax (7 classes) | argmax → gear 0–6 |

---

### DAgger (Dataset Aggregation)

Higher speeds means higher chance of going in unknown states, so a DAgger error recovery mechanism was put in place to train explicitly against error cases caused by the distribution shift of the pure BC model.

After each DAgger iteration the model is exposed to its own error states paired with correct human actions, progressively closing the distribution gap on problematic sectors such as the final hairpin.

---

## Project Structure

```
.
├── sessions/                  # Training data (one sub-folder per session)
│   └── 2025-01-15_14-32-00/
│       └── manual_log.csv
├── minimap/
│   ├── centerline.npy
│   └── corkscrew_map.png
├── neural_policy.py           # Model definition, loss, training loop
├── train_data.py              # Feature columns, sector definitions, helpers
├── drive_bc.py                # Pure BC inference loop
├── drive_dagger.py            # DAgger data collection (model + human takeover)
├── drive_manual.py            # Human-only arcade controller
├── snakeoil3_jm2.py           # TORCS UDP client
├── actor_bc.pt                # Trained model weights  [generated]
├── actor_scaler.pkl           # Feature scaler         [generated]
├── requirements.txt
├── train.sh
└── drive.sh
```

---

## Configuration

All training hyperparameters live in the `CONFIG` dict at the top of `neural_policy.py`.

```python
# neural_policy.py
CONFIG = dict(
    hidden              = 128,    # Backbone width
    embed_dim           = 64,     # Sector embedding size
    dropout             = 0.10,
    lr                  = 3.34e-4,
    weight_decay        = 9.93e-5,
    batch_size          = 1024,

    # Loss weights
    w_steer             = 1.9,
    w_accel             = 0.6,
    w_brake             = 0.2,
    w_gear              = 0.2,

    # Data filters
    min_speed_x         = -0.1,   # Drop near-stationary frames
    max_damage          = 1000,   # Drop heavily damaged frames
    min_rows_full_lap   = 3300,   # Minimum frames per session

    # Brake class imbalance
    max_pos_break_weight = 1.4,

    # Optional weighted sampler (oversamples turns and braking)
    use_sampler         = False,
    turn_sessions_ratio = 0.0,    # Fraction of sessions kept turn-only

    # Sector size (must match inference in drive_bc.py)
    sector_size_m       = 5.0,

    # Early stopping
    early_stop          = False,
    patience            = 30,
)

EPOCHS = 100
```

---

## Setup

**Prerequisites:** Python 3.11, TORCS with the SCR patch running on port 3001.

```bash
# 1. Clone / copy the project
git clone <your-repo-url>
cd corkscrew-bc

# 2. Install dependencies
pip3.11 install -r requirements.txt

# 3. Collect at least one human driving session
python3.11 drive_manual.py
# Drive a full lap, then select sectors to keep (or * for all)
# A timestamped folder appears under sessions/
```

---

## Usage

### Train

```bash
bash train.sh
```

Reads every `sessions/*/manual_log.csv`, trains for 100 epochs and saves `actor_bc.pt` + `actor_scaler.pkl`. Training progress is printed every 10 epochs.

### Drive (pure BC)

Start TORCS, select the Corkscrew track and Practice Race, then:

```bash
bash drive.sh
```

The agent connects automatically and starts driving.

### WARNING
To avoid issues where the model is unable to execute inference in time for the TORCS server, it is suggested to either increase the UDP packet timeout in TORCS (via the `-a` CLI flag), or ensure that the PC is capable of running the whole process without "Client timeout errors" in TORCS. Failure of doing so can cause non-deterministic behaviour in the model.

### Manual data collection

```bash
python3.11 drive_manual.py
```

Arrow keys to drive, W/S for gears. Useful for bootstrapping the first dataset or adding laps on specific sectors.

---

## Best Time: 1:12.72

| Result Screen | Trajectory |
|:-:|:-:|
| ![Best lap telemetry](docs/best_lap.png) | ![Trajectory](docs/trajectory.png) |

---

<p align="center">
  Built for the <strong>IBM AI Race League</strong> · TORCS · Python 3.11 · PyTorch
</p>
