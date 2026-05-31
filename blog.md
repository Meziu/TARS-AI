# 🏎️ IBM AI Race League — Project Report

> **Course:** Artificial Intelligence  
> **Team:** Group 29

| Member |
|---|
| Andrea Ciliberti |
| Michele Tamburro |
| Antonio Tassino |
| Ionela Zamosteanu |

---

## Table of Contents

1. [Introduction](#introduction)
2. [Data Collection](#data-collection)
3. [Behavioural Cloning](#behavioural-cloning)
4. [Model Improvement](#model-improvement)
5. [Final Results](#final-results)

---

## Introduction

### The Challenge

The objective of the **IBM AI Race League** competition is to train an AI agent capable of driving a Formula 1 car in [TORCS](http://torcs.sourceforge.net/) *(The Open Racing Car Simulator)*, completing a single lap of the race track in the shortest possible time from a standing start. All code is written in **Python**.

Evaluation criteria:
- **Driving stability**
- **Lap completion time**

The car is a Formula 1 model (modified from the simulator's base OW1 version), and the race track is **Corkscrew** — a circuit characterized by frequent right-angle turns and a distinctive corkscrew section just past the halfway point.

### Work Phases

The project was structured around four main phases:

1. **Target Scoping & Analysis** — understanding competition requirements
2. **Data Collection** — gathering training data
3. **Behavioural Cloning** — implementing and studying ML approaches
4. **Refinement** — iterative model improvement toward the best possible lap

### Methodology

Rather than training a generic autopilot, we specialized our approach for the particularities of the Corkscrew track and the provided car's specifications. We also prioritized **stable lap completion under varying starting conditions**, beyond the standard standing start scenario.

---

## Data Collection

### Simulation Environment

The **GymTORCS** engine (accessed via the `snakeoil` Python library) provides, at every simulation step, access to:

| Input Category | Examples |
|---|---|
| Vehicle state | Speed vector, position, angle relative to track tangent |
| Visual sensors | Distance from track boundaries |

Based on these inputs, the model controls the vehicle via:
- 🟢 Accelerating
- 🔴 Braking
- ↔️ Steering
- ⚙️ Gear changes

Other available signals — such as wheel slip, engine RPM, and vertical speed — were found through both preliminary study and empirical testing to add noise rather than improve performance, and were therefore excluded.

### Track Segmentation & Annotation

Group members acted as **human expert drivers**, recording their in-race inputs for subsequent model training. To make data collection more efficient and contextualized, we developed a **track segmentation system**, dividing the track into **19 sectors** based on the positions of curves, straights, and the corkscrew:

```python
# (start, end, name) positions in meters
SECTORS = [
    (0,    390,  "Straight 1"),
    (390,  560,  "Curve 1"),
    (560,  720,  "Straight 2"),
    (720,  820,  "Curve 2"),
    (820,  980,  "Straight 3"),
    (980,  1080, "Curve 3"),
    (1080, 1460, "Straight 4"),
    ...
]
```

This system enabled two key improvements:

- **Selective saving** — at the end of a recording lap, the script prompts the driver to select which sectors to keep, allowing disastrous segments to be discarded and recovery scenarios to be preserved.
- **Weighted sampling** — heavier weighting was applied to braking and cornering sectors, which are more critical and underrepresented compared to straight-line acceleration data.

---

## Behavioural Cloning

### Attempt 1: KNN Regression

After recording approximately twenty test races, we first tried a **K-Nearest Neighbours** regression approach. Results were mixed:

| Problem | Description |
|---|---|
| High-speed instability | Minor simulation noise caused major disturbances; fast lap completion was rare |
| Scalability | Memory usage and inference time degraded as dataset size grew |
| Speed gap | Current speed was too far from optimal examples to enable adequate recovery |
| Data sensitivity | Required a large number of high-quality races to achieve good results |

Despite these drawbacks, in rare and hard-to-reproduce cases the KNN model nearly matched the final MLP-based performance.

### Attempt 2: Multi-Layer Perceptron (Final Approach)

For the competition we adopted a **Multi-Layer Perceptron** neural network using [PyTorch](https://pytorch.org/). As expected, the deep learning approach demanded substantially more varied data, but delivered contextualized learning of the problem dynamics rather than simple imitation.

> **Over 250 races were recorded** during the data collection phase.

#### Architecture

The network takes state inputs alongside a **64-dimensional embedding vector** encoding the car's current sector (using over 700 fine-grained 5-meter segments). This allows the model to learn optimal trajectories and strategies per sector without disrupting behaviour elsewhere on the track.

Outputs are split into **separate heads**, each with a dedicated loss function:

| Output | Type | Loss Function | Rationale |
|---|---|---|---|
| **Steering** | Continuous `[-1, 1]` | Mean Squared Error | Penalises precision errors quadratically |
| **Acceleration** | Continuous `[0, 1]` | Binary Cross-Entropy | Keyboard inputs are binary press/release; BCE better represents driver intent |
| **Brake** | Continuous `[0, 1]` | Binary Cross-Entropy | Same as acceleration |
| **Gear** | Discrete `[0–6]` | Cross-Entropy | One-hot multi-class classification |

#### Training Setup

- **Dataset split:** 90% training / 10% test
- **Early stopping:** triggered when loss improvement stagnates over 20 consecutive iterations

---

## Model Improvement

The improvement phase followed an **iterative train → test → observe** loop, using on-track observations to guide targeted changes.

### Hyperparameter Tuning

Early models failed beyond the first two corners. By observing failure modes, we incrementally adjusted:

- Loss weights per output head
- Number of training epochs
- Number of hidden layers and neurons per layer

Over successive iterations, models improved to consistently reach the corkscrew — where the main challenge remained.

### DAgger: Dataset Aggregation

To handle conditions that diverged from training recordings, we implemented a **DAgger-inspired** approach:

1. The model drives under its own policy until it reaches a critical point
2. A human expert takes over and navigates the obstacle
3. The expert's inputs are saved — capturing **scenarios starting from states the model itself explored**, which standard recordings never covered

This approach also led us to shift from sectorized recordings back to **full-lap recordings**, ensuring the model had exposure to suboptimal driving situations and the recoveries from them.

### Conquering the Corkscrew & Final Hairpin

With DAgger data, the model successfully navigated the corkscrew. The remaining issue was a wall collision at the **final hairpin corner** — despite correct steering, the model braked too early.

The root cause was **over-tuning of the brake loss weight**: some recorded races featured early braking, others featured late aggressive braking, and the over-weighted brake head caused the model to average toward premature braking that was inconsistent with a functional racing line.

Correcting this weight resolved the collision, reducing lap time by approximately **5 seconds**.

---

## Final Results

### Final Architecture

| Parameter | Value |
|---|---|
| Network type | Multi-Layer Perceptron |
| Hidden layers | 2 |
| Neurons per layer | 128 |
| Sector embedding dim | 64 |
| Steering loss weight | High |
| Braking loss weight | High |
| Accel / Gear loss weight | Standard |

The autopilot can take control from a human driver under a wide range of starting conditions, driving stably along near-optimal racing lines.

### Lap Times

| Phase | Lap Time |
|---|---|
| First complete laps (refinement start) | ~1:17.50 |
| 🏆 **Best submitted lap** | **1:12.72** |

The best lap of **1:12.72** was completed cleanly — no cut-corner or wall-collision penalties were triggered by the TORCS simulator, and the car finished without damage.

---

*Report compiled by Group 29 — IBM AI Race League.*
