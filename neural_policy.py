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

# Track embedding constants
TRACK_LENGTH_M = 3610  # Corkscrew lap length in metres
SECTOR_SIZE_M = 5.0  # one embedding vector per 5 m
NUM_SECTORS = int(TRACK_LENGTH_M / SECTOR_SIZE_M) + 1  # 723
EMBED_DIM = 32

# Data-filtering thresholds
MIN_SPEED_X = -0.1
MAX_DAMAGE = 1000

# Per-head loss weights
W_STEER = 1.0
W_ACCEL = 1.0
W_BRAKE = 1.0
W_GEAR = 1.0

TURN_SESSIONS_RATIO = 0.0


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class ActorMLP(nn.Module):
    """
    Behavioural-cloning actor for TORCS — Corkscrew specialist.

    Inputs
    ------
    x          : (B, N_IN)   scaled telemetry features (distFromStart removed)
    sector_id  : (B,)        int64 — floor(distFromStart / SECTOR_SIZE_M)

    Outputs
    -------
    steer       : Tanh    → [-1, 1]
    accel       : Sigmoid → [0, 1]
    brake       : Sigmoid → [0, 1]
    gear_logits : (B, N_GEAR_CLASSES)  — argmax at inference
    """

    def __init__(self, n_in: int = N_IN, hidden: int = 256):
        super().__init__()

        # Sector embedding — one learned vector per 5 m of track
        self.track_embedding = nn.Embedding(NUM_SECTORS, EMBED_DIM)

        # Backbone takes telemetry + embedding concatenated
        backbone_in = n_in + EMBED_DIM
        self.backbone = nn.Sequential(
            nn.Linear(backbone_in, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
        )

        # Separate head per output
        self.head_steer = nn.Sequential(nn.Linear(hidden // 2, 1), nn.Tanh())
        self.head_accel = nn.Sequential(nn.Linear(hidden // 2, 1), nn.Sigmoid())
        self.head_brake = nn.Sequential(nn.Linear(hidden // 2, 1), nn.Sigmoid())
        self.head_gear = nn.Linear(hidden // 2, N_GEAR_CLASSES)

    def forward(self, x: torch.Tensor, sector_id: torch.Tensor):
        """
        Parameters
        ----------
        x         : (B, N_IN)  float32
        sector_id : (B,)       int64

        Returns
        -------
        steer, accel, brake : (B, 1)
        gear_logits         : (B, N_GEAR_CLASSES)
        """
        emb = self.track_embedding(sector_id)  # (B, EMBED_DIM)
        h = self.backbone(torch.cat([x, emb], dim=1))
        return (
            self.head_steer(h),
            self.head_accel(h),
            self.head_brake(h),
            self.head_gear(h),
        )

    @torch.no_grad()
    def predict_numpy(
        self,
        x_np: np.ndarray,
        sector_id_np: np.ndarray,
        scaler: StandardScaler,
    ) -> np.ndarray:
        """
        Scale → infer → return [steer, accel, brake, gear] as numpy array.
        """
        x_scaled = scaler.transform(x_np).astype(np.float32)
        x = torch.tensor(x_scaled).to(DEVICE)
        sb = torch.tensor(sector_id_np, dtype=torch.long).to(DEVICE)

        steer, accel, brake, gear_logits = self.forward(x, sb)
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
) -> tuple[torch.Tensor, dict]:
    """
    Weighted multi-head loss.
      steer : MSE  (signed continuous output)
      accel : BCE  (Sigmoid output, near-binary in practice)
      brake : BCE  (Sigmoid output, near-binary in practice)
      gear  : CrossEntropy
    """
    mse = nn.functional.mse_loss
    bce = nn.functional.binary_cross_entropy
    ce = nn.functional.cross_entropy

    l_steer = mse(steer_pred, steer_t)
    l_accel = bce(accel_pred, accel_t)
    l_brake = bce(brake_pred, brake_t)
    l_gear = ce(gear_logits, gear_t)

    loss = W_STEER * l_steer + W_ACCEL * l_accel + W_BRAKE * l_brake + W_GEAR * l_gear
    components = {
        "steer": l_steer.item(),
        "accel": l_accel.item(),
        "brake": l_brake.item(),
        "gear": l_gear.item(),
    }
    return loss, components


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data(sessions_dir: str = "sessions", turn_sessions_ratio: float = 0.0):
    """
    Load all manual_log.csv files.

    Returns
    -------
    X_raw, y_continuous, y_gear, sector_ids, session_ids
    """
    session_files = sorted(glob.glob(f"{sessions_dir}/*/manual_log.csv"))
    if not session_files:
        raise FileNotFoundError(f"No CSVs found under '{sessions_dir}/'")

    n_turn_sessions = round(len(session_files) * turn_sessions_ratio)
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

    # Sector IDs — clipped to valid embedding range
    sector_ids = (df["distFromStart"] / SECTOR_SIZE_M).astype(int)
    sector_ids = sector_ids.clip(0, NUM_SECTORS - 1).values.astype(np.int64)

    session_ids = df["_session"].values
    return X_raw, y_cont, y_gear, sector_ids, session_ids


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------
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
    val_fraction: float = 0.07,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ── Data ────────────────────────────────────────────────────────────────
    X_raw, y_cont, y_gear, sector_ids, session_ids = load_data(
        sessions_dir, turn_sessions_ratio=TURN_SESSIONS_RATIO
    )

    # Session-level train/val split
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
            torch.tensor(sector_ids[idx], dtype=torch.long),
        )

    train_ds = torch.utils.data.TensorDataset(*make_tensors(train_idx, X_train))
    val_ds = torch.utils.data.TensorDataset(*make_tensors(val_idx, X_val))

    # Oversample braking frames
    steer_col = np.abs(y_cont[train_idx, 0])
    brake_col = y_cont[train_idx, 2]
    weights = np.where(brake_col > 0.05, 2.0, np.where(steer_col > 0.15, 2.5, 1.0))
    sampler = torch.utils.data.WeightedRandomSampler(
        weights=torch.tensor(weights, dtype=torch.float32),
        num_samples=len(train_ds),
        replacement=True,
    )

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=1024,  # sampler=sampler
    )
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=512, shuffle=False)

    # ── Model ────────────────────────────────────────────────────────────────
    model = ActorMLP(n_in=N_IN).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    early_stop = EarlyStopping(patience=15, min_delta=1e-4)
    best_val_loss = float("inf")

    # ── Loop ─────────────────────────────────────────────────────────────────
    for epoch in range(epochs):
        # ── Train ──
        model.train()
        train_loss = 0.0
        train_comp: dict[str, float] = {}

        for xb, yb_cont, yb_gear, sb in train_loader:
            xb = xb.to(DEVICE)
            yb_cont = yb_cont.to(DEVICE)
            yb_gear = yb_gear.to(DEVICE)
            sb = sb.to(DEVICE)

            steer_p, accel_p, brake_p, gear_l = model(xb, sb)
            loss, comp = compute_loss(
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
            for k, v in comp.items():
                train_comp[k] = train_comp.get(k, 0.0) + v

        # ── Validate ──
        model.eval()
        val_loss = 0.0
        val_comp: dict[str, float] = {}

        with torch.no_grad():
            for xb, yb_cont, yb_gear, sb in val_loader:
                xb = xb.to(DEVICE)
                yb_cont = yb_cont.to(DEVICE)
                yb_gear = yb_gear.to(DEVICE)
                sb = sb.to(DEVICE)

                steer_p, accel_p, brake_p, gear_l = model(xb, sb)
                loss, comp = compute_loss(
                    steer_p,
                    accel_p,
                    brake_p,
                    gear_l,
                    yb_cont[:, 0:1],
                    yb_cont[:, 1:2],
                    yb_cont[:, 2:3],
                    yb_gear,
                )
                val_loss += loss.item()
                for k, v in comp.items():
                    val_comp[k] = val_comp.get(k, 0.0) + v

        sched.step()

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        n_tr, n_val = len(train_loader), len(val_loader)

        if epoch % 10 == 0:
            print(
                f"epoch {epoch:3d} | "
                f"train={avg_train:.4f} "
                f"(st={train_comp['steer'] / n_tr:.4f} "
                f"ac={train_comp['accel'] / n_tr:.4f} "
                f"br={train_comp['brake'] / n_tr:.4f} "
                f"gr={train_comp['gear'] / n_tr:.4f}) | "
                f"val={avg_val:.4f} "
                f"(st={val_comp['steer'] / n_val:.4f} "
                f"ac={val_comp['accel'] / n_val:.4f} "
                f"br={val_comp['brake'] / n_val:.4f} "
                f"gr={val_comp['gear'] / n_val:.4f})"
            )

        # Save best checkpoint
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), save_path)

        if early_stop.step(avg_val):
            print(
                f"Early stopping at epoch {epoch} "
                f"(no improvement for {early_stop.patience} epochs)"
            )
            break

    print(f"Best val loss: {best_val_loss:.5f} — model saved → {save_path}")

    # ── Sanity check ─────────────────────────────────────────────────────────
    model.load_state_dict(torch.load(save_path, map_location=DEVICE, weights_only=True))
    model.eval()

    sample_idx = np.random.choice(len(X_raw), size=5, replace=False)
    sample_sids = sector_ids[sample_idx]
    sample_preds = model.predict_numpy(X_raw[sample_idx], sample_sids, scaler)

    print("\nSample predictions [steer, accel, brake, gear]:")
    print(sample_preds)
    print("Sample targets:")
    print(np.column_stack([y_cont[sample_idx], y_gear[sample_idx]]))

    return model, scaler


if __name__ == "__main__":
    pretrain_bc()
