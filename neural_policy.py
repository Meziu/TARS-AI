import glob

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from train_data import FEATURE_COLS, MODEL_PATH, TARGET_COLS, is_in_turn

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_IN = len(FEATURE_COLS)
N_CONTINUOUS = 3  # steer, accel, brake
N_GEAR_CLASSES = 7  # gears 0-6  (0 = neutral / reverse)

# Data-filtering thresholds — edit here, not buried in code
MIN_SPEED_X = -0.1
MAX_DAMAGE = 1000  # tightened from 30 → exclude badly damaged states

# Per-head loss weights  (tune these first if behaviour is wrong)
W_STEER = 1.0  # steer matters most for staying on track
W_ACCEL = 1.0
W_BRAKE = 1.0  # upweighted to compensate for class imbalance
W_GEAR = 1.0  # auxiliary; gear mistakes are low-cost


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class ActorMLP(nn.Module):
    """
    Behavioural-cloning actor for TORCS.

    Outputs
    -------
    steer : Tanh   → [-1, 1]
    accel : Sigmoid → [0, 1]
    brake : Sigmoid → [0, 1]
    gear  : 7-class logits (0-6); argmax at inference
    """

    def __init__(self, n_in: int = N_IN, hidden: int = 256):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
        )
        # Separate head per output — allows independent loss functions
        self.head_steer = nn.Sequential(nn.Linear(hidden // 2, 1), nn.Tanh())
        self.head_accel = nn.Sequential(nn.Linear(hidden // 2, 1), nn.Sigmoid())
        self.head_brake = nn.Sequential(nn.Linear(hidden // 2, 1), nn.Sigmoid())
        self.head_gear = nn.Linear(hidden // 2, N_GEAR_CLASSES)  # logits for CE loss

    def forward(self, x: torch.Tensor):
        """
        Returns
        -------
        steer  : (B, 1)
        accel  : (B, 1)
        brake  : (B, 1)
        gear_logits : (B, N_GEAR_CLASSES)
        """
        h = self.backbone(x)
        return (
            self.head_steer(h),
            self.head_accel(h),
            self.head_brake(h),
            self.head_gear(h),
        )

    @torch.no_grad()
    def predict_numpy(self, x_np: np.ndarray, scaler: StandardScaler) -> np.ndarray:
        """
        Scale → infer → return [steer, accel, brake, gear] as a numpy array.

        The scaler is *required* here so callers can't accidentally skip it.
        """
        x_scaled = scaler.transform(x_np).astype(np.float32)
        x = torch.tensor(x_scaled).to(DEVICE)
        steer, accel, brake, gear_logits = self.forward(x)
        gear = gear_logits.argmax(dim=1, keepdim=True).float()
        out = torch.cat([steer, accel, brake, gear], dim=1)
        return out.cpu().numpy()


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def compute_loss(
    steer_pred,
    accel_pred,
    brake_pred,
    gear_logits,
    steer_t,
    accel_t,
    brake_t,
    gear_t,
) -> torch.Tensor:
    """Weighted multi-head loss (MSE for continuous, CE for gear)."""
    mse = nn.functional.mse_loss
    bce = nn.functional.binary_cross_entropy
    ce = nn.functional.cross_entropy

    loss = (
        W_STEER * mse(steer_pred, steer_t)
        + W_ACCEL * bce(accel_pred, accel_t)
        + W_BRAKE * bce(brake_pred, brake_t)
        + W_GEAR * ce(gear_logits, gear_t)
    )
    return loss


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data(sessions_dir: str = "sessions", turn_sessions_ratio: float = 0.0):
    """
    Load all manual_log.csv files.
    Returns X_raw, y_continuous, y_gear, session_ids (for grouped split).

    turn_sessions_ratio: fraction of sessions (0.0–1.0) that are filtered to
                         turn rows only via is_in_turn(trackPos).
                         Sessions are shuffled before the split so the selection
                         is random but deterministic within a run.
    """
    session_files = sorted(glob.glob(f"{sessions_dir}/*/manual_log.csv"))
    if not session_files:
        raise FileNotFoundError(f"No CSVs found under '{sessions_dir}/'")

    n_turn_sessions = round(len(session_files) * turn_sessions_ratio)
    # Shuffle so the turn-only subset isn't always the same files
    rng = np.random.default_rng(seed=42)
    shuffled = rng.permutation(len(session_files)).tolist()
    turn_indices = set(shuffled[:n_turn_sessions])

    frames = []
    rows_before_filter = 0
    rows_after_filter = 0

    for session_idx, f in enumerate(session_files):
        df = pd.read_csv(f)
        df = df[df["speedX"].abs() > MIN_SPEED_X]
        df = df[df["damage"] < MAX_DAMAGE]
        rows_before_filter += len(df)

        if session_idx in turn_indices:
            df = df[df["trackPos"].apply(is_in_turn)]

        rows_after_filter += len(df)
        df["_session"] = session_idx
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)

    n_full = len(session_files) - n_turn_sessions
    n_turn = n_turn_sessions
    print(
        f"Sessions : {n_full} full, {n_turn} turn-only "
        f"(ratio={turn_sessions_ratio:.0%})"
    )
    print(
        f"Rows     : {rows_before_filter:,} after speed/damage filter → "
        f"{rows_after_filter:,} after turn filter "
        f"({rows_before_filter - rows_after_filter:,} dropped)"
    )

    X_raw = df[FEATURE_COLS].values.astype(np.float32)
    y_cont = df[["steer", "accel", "brake"]].values.astype(np.float32)
    gear_raw = df["gear"].values
    y_gear = np.clip(
        np.round(gear_raw.astype(np.float32)).astype(np.int64),
        0,
        N_GEAR_CLASSES - 1,
    )
    session_ids = df["_session"].values
    return X_raw, y_cont, y_gear, session_ids


class EarlyStopping:
    def __init__(self, patience: int = 15, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.counter = 0

    def step(self, val_loss: float) -> bool:
        """Returns True if training should stop."""
        if val_loss < self.best - self.min_delta:
            self.best = val_loss
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def pretrain_bc(
    sessions_dir: str = "sessions",
    epochs: int = 200,
    lr: float = 1e-3,
    save_path: str = "actor_bc.pt",
    scaler_path: str = "actor_scaler.pkl",
    val_fraction: float = 0.08,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ── Data ────────────────────────────────────────────────────────────────
    X_raw, y_cont, y_gear, session_ids = load_data(
        sessions_dir, turn_sessions_ratio=0.1
    )

    # Session-level train/val split — prevents leakage between correlated frames
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(splitter.split(X_raw, groups=session_ids))

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_raw[train_idx]).astype(np.float32)
    X_val = scaler.transform(X_raw[val_idx]).astype(np.float32)
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved → {scaler_path}")

    def make_tensors(idx, X):
        return (
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y_cont[idx], dtype=torch.float32),
            torch.tensor(y_gear[idx], dtype=torch.long),
        )

    # Move tensors to CPU first; per-batch transfer avoids OOM on large logs
    train_ds = torch.utils.data.TensorDataset(*make_tensors(train_idx, X_train))
    val_ds = torch.utils.data.TensorDataset(*make_tensors(val_idx, X_val))

    # Oversample braking frames to counter class imbalance
    brake_col = y_cont[train_idx, 2]
    weights = np.where(brake_col > 0.05, 3.0, 1.0)  # 3× weight for braking
    sampler = torch.utils.data.WeightedRandomSampler(
        weights=torch.tensor(weights, dtype=torch.float32),
        num_samples=len(train_ds),
        replacement=True,
    )

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=1024, sampler=sampler
    )
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=512, shuffle=False)

    # ── Model ────────────────────────────────────────────────────────────────
    model = ActorMLP(n_in=N_IN).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val_loss = float("inf")

    early_stop = EarlyStopping(patience=15, min_delta=1e-4)

    # ── Loop ─────────────────────────────────────────────────────────────────
    for epoch in range(epochs):
        # ── Train ──
        model.train()
        train_loss = 0.0
        for xb, yb_cont, yb_gear in train_loader:
            xb = xb.to(DEVICE)
            yb_cont = yb_cont.to(DEVICE)
            yb_gear = yb_gear.to(DEVICE)

            steer_p, accel_p, brake_p, gear_l = model(xb)
            loss = compute_loss(
                steer_p,
                accel_p,
                brake_p,
                gear_l,
                yb_cont[:, 0:1],
                yb_cont[:, 1:2],
                yb_cont[:, 2:3],
                yb_gear,
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            train_loss += loss.item()

        # ── Validate ──
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb_cont, yb_gear in val_loader:
                xb = xb.to(DEVICE)
                yb_cont = yb_cont.to(DEVICE)
                yb_gear = yb_gear.to(DEVICE)
                steer_p, accel_p, brake_p, gear_l = model(xb)
                val_loss += compute_loss(
                    steer_p,
                    accel_p,
                    brake_p,
                    gear_l,
                    yb_cont[:, 0:1],
                    yb_cont[:, 1:2],
                    yb_cont[:, 2:3],
                    yb_gear,
                ).item()

        sched.step()

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)

        if epoch % 10 == 0:
            print(f"  epoch {epoch:3d} | train={avg_train:.5f} | val={avg_val:.5f}")

        # Save best checkpoint
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), save_path)

        if early_stop.step(avg_val):
            print(
                f"Early stopping at epoch {epoch} (no improvement for {early_stop.patience} epochs)"
            )
            break

    print(f"Best val loss: {best_val_loss:.5f} — model saved → {save_path}")

    # ── Sanity check ─────────────────────────────────────────────────────────
    model.load_state_dict(torch.load(save_path, map_location=DEVICE, weights_only=True))
    model.eval()

    sample_idx = np.random.choice(len(X_raw), size=5, replace=False)
    sample_preds = model.predict_numpy(X_raw[sample_idx], scaler)
    print("\nSample predictions [steer, accel, brake, gear]:")
    print(sample_preds)
    print("Sample targets:")
    print(np.column_stack([y_cont[sample_idx], y_gear[sample_idx]]))

    return model, scaler


if __name__ == "__main__":
    pretrain_bc()
