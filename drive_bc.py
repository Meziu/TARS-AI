import time

import joblib
import numpy as np
import snakeoil3_jm2 as snakeoil3
import torch
from neural_policy import DEVICE, NUM_SECTORS, ActorMLP
from train_data import N_FOCUS, N_TRACK


def build_feature(S):
    # Wheel spin comes as a list in snakeoil, not individual keys
    wheel_spin = list(S.get("wheelSpinVel", [0.0, 0.0, 0.0, 0.0]))
    wheel_spin += [0.0] * (4 - len(wheel_spin))  # pad if short

    scalars = [
        float(S.get("speedX", 0)),
        float(S.get("speedY", 0)),
        # float(S.get("speedZ", 0)),
        # float(S.get("rpm", 0)),
        # float(wheel_spin[0]),  # frontLeft
        # float(wheel_spin[1]),  # frontRight
        # float(wheel_spin[2]),  # rearLeft
        # float(wheel_spin[3]),  # rearRight
        float(S.get("trackPos", 0)),
        float(S.get("distFromStart", S.get("distRaced", 0))),  # key varies by version
        float(S.get("angle", 0)),
    ]

    track = list(S.get("track", []))
    track += [0.0] * (N_TRACK - len(track))
    track = track[:N_TRACK]

    focus = list(S.get("focus", []))
    focus += [0.0] * (N_FOCUS - len(focus))
    focus = focus[:N_FOCUS]

    return np.array(scalars + track, dtype=np.float32).reshape(1, -1)


def main():
    scaler = joblib.load("actor_scaler.pkl")
    model = ActorMLP().to(DEVICE)
    model.load_state_dict(torch.load("actor_bc.pt", map_location=DEVICE))
    model.eval()
    while True:
        client = None
        while client is None:
            try:
                client = snakeoil3.Client(p=3001, vision=True)
            except Exception:
                time.sleep(2)
        print("Connected — pure BC driving")
        step = 0
        while True:
            client.get_servers_input()
            S = client.S.d
            if client.so is None:
                break

            dist = float(S.get("distFromStart", S.get("distRaced", 0)))
            sector_id = np.array([int(dist / 5.0)], dtype=np.int64).clip(
                0, NUM_SECTORS - 1
            )

            raw = build_feature(S)
            out = model.predict_numpy(raw, sector_id, scaler)[0]

            steer = float(np.clip(out[0], -1, 1))
            accel = float(np.clip(out[1], 0, 1))
            brake = float(np.clip(out[2], 0, 1))
            gear = int(np.clip(round(out[3]), 0, 6))

            R = client.R.d
            R["steer"] = steer
            R["accel"] = accel
            R["brake"] = brake
            R["gear"] = gear
            R["clutch"] = 0.0
            R["meta"] = 0
            client.respond_to_server()
            if step % 30 == 0:
                print(
                    f"step={step:05d} | steer={steer:+.2f} accel={accel:.2f} "
                    f"brake={brake:.2f} gear={gear} spd={S.get('speedX', 0):.1f}"
                )
            step += 1


if __name__ == "__main__":
    main()
