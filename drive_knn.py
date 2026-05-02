import time

import joblib
import numpy as np
import snakeoil3_jm2 as snakeoil3
from train_data import MODEL_PATH, N_FOCUS, N_TRACK, SCALAR_COLS


def build_feature(S):
    scalars = [float(S.get(k, 0)) for k in SCALAR_COLS]

    track = list(S.get("track", []))
    focus = list(S.get("focus", []))

    # Pad to fixed length in case server sends fewer values
    track += [0.0] * (N_TRACK - len(track))
    focus += [0.0] * (N_FOCUS - len(focus))

    # Trim in case server sends more
    track = track[:N_TRACK]
    focus = focus[:N_FOCUS]

    # No focus
    return np.array(scalars + track, dtype=float).reshape(1, -1)


def main():
    print(f"Loading model from '{MODEL_PATH}'...")
    model = joblib.load(MODEL_PATH)
    print("Model loaded. Waiting for TORCS...")

    while True:
        # --- Connection retry loop ---
        client = None
        while client is None:
            try:
                client = snakeoil3.Client(p=3001, vision=True)
            except Exception as e:
                print(f"TORCS not ready ({e}), retrying in 2 s...")
                time.sleep(2)

        print("Connected — KNN is driving!")
        step = 0

        # --- Drive loop ---
        while True:
            client.get_servers_input()

            if client.so is None:
                print("Session ended.")
                break

            S = client.S.d
            X = build_feature(S)

            steer, accel, brake, gear = model.predict(X)[0]

            # Avoid complete stops (which aren't recoverable)
            if client.S.d.get("speedX", 0.0) < 50:
                accel = float(np.clip(accel, 0.2, 1.0))
            else:
                accel = float(np.clip(accel, 0.0, 1.0))

            R = client.R.d
            R["steer"] = float(np.clip(steer, -1.0, 1.0))
            R["accel"] = float(np.clip(accel, 0.0, 1.0))
            R["brake"] = float(np.clip(brake, 0.0, 1.0))
            R["gear"] = int(np.clip(round(gear), -1, 6))
            R["clutch"] = 0.0
            R["meta"] = 0

            client.respond_to_server()

            if step % 50 == 0:
                print(
                    f"{step:05d} | "
                    f"steer={R['steer']:+.2f} "
                    f"accel={R['accel']:.2f} "
                    f"brake={R['brake']:.2f} "
                    f"gear={R['gear']} "
                    f"spd={S.get('speedX', 0):.1f}"
                )

            step += 1

        print("Reconnecting in 3 s...\n")
        time.sleep(3)


if __name__ == "__main__":
    main()
