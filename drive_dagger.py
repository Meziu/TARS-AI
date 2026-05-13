"""
drive_dagger.py — DAgger data collection.

Model drives by default.
Hold any arrow key to take over with human input.
Every frame is logged regardless of who is driving.
Use the sector filter at end of session to keep only the
sectors where the model made errors (e.g. last turn approach).

Add the saved session to your sessions/ folder and retrain normally.
"""

import os
import shutil
import time
from datetime import datetime

import joblib
import numpy as np
import snakeoil3_jm2 as snakeoil3
import torch
from neural_policy import DEVICE, NUM_SECTORS, ActorMLP
from pynput.keyboard import Key, Listener
from train_data import (
    N_FOCUS,
    N_TRACK,
    SECTORS,
    is_in_selection,
    parse_selection,
    print_sectors,
)


# ── Reuse your existing build_feature ────────────────────────────────────────
def build_feature(S):
    wheel_spin = list(S.get("wheelSpinVel", [0.0] * 4))
    wheel_spin += [0.0] * (4 - len(wheel_spin))
    scalars = [
        float(S.get("speedX", 0)),
        float(S.get("speedY", 0)),
        float(S.get("trackPos", 0)),
        float(S.get("distFromStart", S.get("distRaced", 0))),
        float(S.get("angle", 0)),
    ]
    track = list(S.get("track", []))
    track += [0.0] * (N_TRACK - len(track))
    track = track[:N_TRACK]
    return np.array(scalars + track, dtype=np.float32).reshape(1, -1)


# ── Lightweight human takeover controller ────────────────────────────────────
class TakeoverController:
    """
    Only activates when the human presses a key.
    Mirrors the smoothing logic from ArcadeController so
    the recorded actions look like normal human driving data.
    """

    def __init__(self):
        self.keys = set()
        self.steer = 0.0
        self.accel = 0.0
        self.brake = 0.0
        self.gear = 1

        self._listener = Listener(on_press=self._press, on_release=self._release)
        self._listener.start()

    def _press(self, key):
        self.keys.add(key)
        if hasattr(key, "char") and key.char:
            c = key.char.lower()
            if c == "w":
                self.gear = min(6, self.gear + 1)
            elif c == "s":
                self.gear = max(-1, self.gear - 1)

    def _release(self, key):
        self.keys.discard(key)

    @property
    def human_active(self) -> bool:
        """True if any driving key is currently held."""
        return bool(self.keys & {Key.up, Key.down, Key.left, Key.right})

    def update(self, speed: float) -> dict:
        target_accel = 1.0 if Key.up in self.keys else 0.0
        target_brake = 1.0 if Key.down in self.keys else 0.0
        self.accel += (target_accel - self.accel) * 0.25
        self.brake += (target_brake - self.brake) * 0.35

        steer_input = 0.0
        if Key.left in self.keys:
            steer_input += 0.65
        if Key.right in self.keys:
            steer_input -= 0.65
        max_steer = max(0.25, 1.0 - speed / 220.0)
        steer_input *= max_steer

        if abs(steer_input) < 0.05:
            steer_target = 0.0  # auto-centre handled below if needed
        else:
            steer_target = steer_input

        delta = np.clip(steer_target - self.steer, -0.12, 0.12)
        self.steer = float(np.clip(self.steer + delta, -1.0, 1.0))
        if abs(self.steer) < 0.015:
            self.steer = 0.0

        return {
            "steer": self.steer,
            "accel": float(np.clip(self.accel, 0, 1)),
            "brake": float(np.clip(self.brake, 0, 1)),
            "gear": self.gear,
        }


# ── CSV helpers (same format as manual_log.csv) ──────────────────────────────
CSV_HEADER = (
    "time,mode,steer,accel,brake,gear,speedX,speedY,speedZ,"
    "frontLeftSpin,frontRightSpin,rearLeftSpin,rearRightSpin,"
    "trackPos,distFromStart,angle,rpm,damage,"
    + ",".join(f"track_{i}" for i in range(19))
    + ","
    + ",".join(f"focus_{i}" for i in range(5))
    + "\n"
)


def make_csv_row(S, action, mode: str) -> str:
    """mode is 'H' (human) or 'M' (model) — stored as a comment prefix,
    but the row format stays identical to manual_log.csv so training
    code needs zero changes."""
    track = list(S.get("track", [0] * 19)) + [0] * 19
    focus = list(S.get("focus", [0] * 5)) + [0] * 5
    ws = list(S.get("wheelSpinVel", [0] * 4)) + [0] * 4
    return (
        f"{S.get('curLapTime')},{mode},"
        f"{action['steer']},{action['accel']},{action['brake']},{action['gear']},"
        f"{S.get('speedX', 0)},{S.get('speedY', 0)},{S.get('speedZ', 0)},"
        f"{ws[0]},{ws[1]},{ws[2]},{ws[3]},"
        f"{S.get('trackPos', 0)},{S.get('distFromStart', 0)},"
        f"{S.get('angle', 0)},{S.get('rpm', 0)},{S.get('damage', 0)},"
        + ",".join(str(x) for x in track[:19])
        + ","
        + ",".join(str(x) for x in focus[:5])
        + "\n"
    )


def filter_csv_by_sectors(csv_path: str, session_dir: str) -> None:
    """Identical to the one in arcade_controller.py."""
    print_sectors()
    print("Filter recorded DAgger data by sector.")
    print("  Tip: keep ONLY the sectors where the model made errors.\n")
    raw = input("Select sectors: ").strip().lower()

    if raw in ("n", "0"):
        shutil.rmtree(session_dir)
        print(f"  ✗ Session eliminated.\n")
        return

    sel = parse_selection(raw)

    with open(csv_path, "r") as f:
        lines = f.readlines()

    header = lines[0]
    cols = header.strip().split(",")
    dist_i = cols.index("distFromStart")

    kept = [
        ln
        for ln in lines[1:]
        if len(sel) and is_in_selection(float(ln.split(",")[dist_i]), sel)
    ]

    with open(csv_path, "w") as f:
        f.writelines([header] + kept)

    print(f"  ✓ {len(kept)}/{len(lines) - 1} rows kept.\n")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    scaler = joblib.load("actor_scaler.pkl")
    model = ActorMLP().to(DEVICE)
    model.load_state_dict(torch.load("actor_bc.pt", map_location=DEVICE))
    model.eval()

    human = TakeoverController()

    print("DAgger driver ready.")
    print("  Model drives autonomously.")
    print("  Hold arrow keys to take over — your input will be recorded.")
    print("  W/S = gear up/down (active in both modes)\n")

    while True:
        # ── Connect ──────────────────────────────────────────────────────────
        client = None
        while client is None:
            try:
                client = snakeoil3.Client(p=3001, vision=True)
                print("Connected.")
            except Exception:
                time.sleep(2)

        # ── Session setup ────────────────────────────────────────────────────
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        session_dir = os.path.join("sessions", f"dagger_{ts}")
        os.makedirs(session_dir, exist_ok=True)
        csv_path = os.path.join(session_dir, "manual_log.csv")

        csv_buffer = []
        step = 0
        human_steps = 0

        with open(csv_path, "w") as csv_file:
            csv_file.write(CSV_HEADER)

            while True:
                client.get_servers_input()
                S = client.S.d

                # ── Session ended ─────────────────────────────────────────
                if client.so is None:
                    csv_file.writelines(csv_buffer)
                    csv_file.flush()
                    total = step or 1
                    print(
                        f"\nSession ended — {step} frames total, "
                        f"{human_steps} human ({100 * human_steps // total}%), "
                        f"{step - human_steps} model ({100 * (step - human_steps) // total}%)"
                    )
                    print(f"Saved: {csv_path}")
                    filter_csv_by_sectors(csv_path, session_dir)
                    break

                # ── Compute model action ──────────────────────────────────
                dist = float(S.get("distFromStart", S.get("distRaced", 0)))
                sector_id = np.array([int(dist / 5.0)], dtype=np.int64).clip(
                    0, NUM_SECTORS - 1
                )
                raw_feat = build_feature(S)
                model_out = model.predict_numpy(raw_feat, sector_id, scaler)[0]

                model_action = {
                    "steer": float(np.clip(model_out[0], -1, 1)),
                    "accel": float(np.clip(model_out[1], 0, 1)),
                    "brake": float(np.clip(model_out[2], 0, 1)),
                    "gear": int(np.clip(round(model_out[3]), 0, 6)),
                }

                # ── Choose action: human overrides if any key held ────────
                speed = float(S.get("speedX", 0))
                if human.human_active:
                    action = human.update(speed)
                    # keep gear in sync so W/S works in model mode too
                    model_action["gear"] = human.gear
                    mode = "H"
                    human_steps += 1
                else:
                    # keep human gear slider in sync with model gear
                    human.gear = model_action["gear"]
                    action = model_action
                    mode = "M"

                # ── Send action to TORCS ──────────────────────────────────
                client.R.d["steer"] = action["steer"]
                client.R.d["accel"] = action["accel"]
                client.R.d["brake"] = action["brake"]
                client.R.d["gear"] = action["gear"]
                client.respond_to_server()

                # ── Log frame ────────────────────────────────────────────
                csv_buffer.append(make_csv_row(S, action, mode))
                step += 1

                if step % 500 == 0:
                    csv_file.writelines(csv_buffer)
                    csv_buffer.clear()


if __name__ == "__main__":
    main()
