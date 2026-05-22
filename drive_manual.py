import os
import shutil
import time
from datetime import datetime

import numpy as np
import snakeoil3_jm2 as snakeoil3
from minimap.coords_to_img import draw_trajectory
from pynput.keyboard import Key, Listener
from train_data import SECTORS, is_in_selection, parse_selection, print_sectors

centerline = np.load("minimap/centerline.npy")


class ArcadeController:
    def __init__(self):
        self.keys = set()

        self.state = {
            "steer": 0.0,
            "accel": 0.0,
            "brake": 0.0,
            "gear": 1,
        }

        self.listener = Listener(
            on_press=self.press,
            on_release=self.release,
        )
        self.listener.start()

    # ---------------------------------
    # KEYBOARD INPUT
    # ---------------------------------
    def press(self, key):
        if key in self.keys:
            return

        self.keys.add(key)

        if hasattr(key, "char") and key.char:
            c = key.char.lower()

            if c == "w":
                self.state["gear"] = min(6, self.state["gear"] + 1)

            elif c == "s":
                self.state["gear"] = max(-1, self.state["gear"] - 1)

    def release(self, key):
        self.keys.discard(key)

    # ---------------------------------
    # MAIN CONTROL UPDATE
    # ---------------------------------
    def update(self, sensors):
        speed = float(sensors.get("speedX", 0.0))
        angle = float(sensors.get("angle", 0.0))

        # clamp weird torcs values
        angle = max(-1.0, min(1.0, angle))

        # ----------------------------
        # THROTTLE
        # ----------------------------
        target_accel = 1.0 if Key.up in self.keys else 0.0
        self.state["accel"] += (target_accel - self.state["accel"]) * 0.25

        # ----------------------------
        # BRAKE
        # ----------------------------
        target_brake = 1.0 if Key.down in self.keys else 0.0
        self.state["brake"] += (target_brake - self.state["brake"]) * 0.35

        # ----------------------------
        # MANUAL STEERING INPUT
        # ----------------------------
        steer_input = 0.0

        if Key.left in self.keys:
            steer_input += 0.65

        if Key.right in self.keys:
            steer_input -= 0.65

        # less steering at high speed
        max_steer = max(0.25, 1.0 - speed / 220.0)
        steer_input *= max_steer

        # ----------------------------
        # AUTO STABILITY ONLY WHEN
        # PLAYER IS NOT STEERING
        # ----------------------------
        if abs(steer_input) < 0.05:
            if abs(angle) > 0.02:
                steer_target = -angle * 0.12
            else:
                steer_target = 0.0
        else:
            steer_target = steer_input

        # ----------------------------
        # RATE LIMITER
        # prevents -1 <-> +0.4 oscillation
        # ----------------------------
        current = self.state["steer"]
        delta = steer_target - current

        max_step = 0.12

        if delta > max_step:
            delta = max_step
        elif delta < -max_step:
            delta = -max_step

        current += delta

        # deadzone
        if abs(current) < 0.015:
            current = 0.0

        # clamp
        self.state["steer"] = max(-1.0, min(1.0, current))
        self.state["accel"] = max(0.0, min(1.0, self.state["accel"]))
        self.state["brake"] = max(0.0, min(1.0, self.state["brake"]))


def filter_csv_by_sectors(csv_path: str, session_dir: str) -> None:
    print_sectors()
    print("Filter recorded data by sector.")
    print("  Eg: 1        → only sector 1")
    print("      2-5      → from 2 to 5")
    print("      1,3,7-9  → combine")
    print("      *        → all")
    print("      n / 0    → eliminate session")

    raw = input("Select sectors: ").strip().lower()

    if raw in ("n", "0"):
        shutil.rmtree(session_dir)
        print(f"  ✗ Session eliminated: {session_dir}\n")
        return

    sel = parse_selection(raw)
    print_sectors(sel) if len(sel) else print("  — No sector, CSV deleted.\n")

    with open(csv_path, "r") as f:
        lines = f.readlines()

    header = lines[0]
    cols = header.strip().split(",")
    dist_idx = cols.index("distFromStart")

    kept = [
        line
        for line in lines[1:]
        if len(sel) and is_in_selection(float(line.split(",")[dist_idx]), sel)
    ]

    with open(csv_path, "w") as f:
        f.writelines([header] + kept)

    print(f"  ✓ CSV filtered: {len(kept)}/{len(lines) - 1} rows kept.\n")


def main():
    print("Arcade controller ready — Arrows = drive | W/S = gears")

    while True:
        controller = ArcadeController()
        run_session(controller)
        print("Reconnecting…\n")


def run_session(controller):
    print("Waiting for TORCS server…")
    client = None
    while client is None:
        try:
            client = snakeoil3.Client(p=3001, vision=True)
        except Exception:
            print("TORCS not ready, retrying in 2 s…")
            time.sleep(2)

    os.makedirs("sessions", exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    session_dir = os.path.join("sessions", ts)
    os.makedirs(session_dir, exist_ok=True)

    csv_path = os.path.join(session_dir, "manual_log.csv")

    telemetry = []
    csv_buffer = []
    step = 0

    prev_sector_time = 0.0

    with open(csv_path, "w") as csv_file:
        csv_file.write(
            "time,steer,accel,brake,gear,speedX,speedY,speedZ,frontLeftSpin,frontRightSpin,rearLeftSpin,rearRightSpin,trackPos,distFromStart,angle,rpm,damage,"
            + ",".join(f"track_{i}" for i in range(19))
            + ","
            + ",".join(f"focus_{i}" for i in range(5))
            + "\n"
        )

        sector = -1
        while True:
            client.get_servers_input()
            S = client.S.d
            controller.update(S)

            if client.so is None:
                print(f"Session ended. Final time: {S.get('curLapTime')}")
                csv_file.writelines(csv_buffer)
                csv_file.flush()

                print(f"\nSession saved in: {csv_path}")
                filter_csv_by_sectors(csv_path, session_dir)
                draw_trajectory(
                    telemetry,
                    "minimap/corkscrew_map.png",
                    raw_points=centerline,
                )
                return

            a = controller.state

            R = client.R.d
            R["steer"] = a["steer"]
            R["accel"] = a["accel"]
            R["brake"] = a["brake"]
            R["gear"] = a["gear"]
            R["clutch"] = 0.0
            R["meta"] = 0
            client.respond_to_server()

            # if step % 20 == 0:
            #    print(
            #        f"{step:05d} | steer={a['steer']:+.2f} accel={a['accel']:.2f} "
            #        f"brake={a['brake']:.2f} gear={a['gear']} spd={S.get('speedX', 0):.1f}"
            #    )

            # al superamento di un settore
            if S.get("distFromStart", 0.0) > 0 and S.get("distFromStart", 0.0) < 100:
                prev_sector_time = 0.0
                sector = 0
            if S.get("distFromStart", 0.0) > SECTORS[sector][1]:
                print(
                    f"{SECTORS[sector][2]} in: {S.get('curLapTime', 0.0) - prev_sector_time:.3f}"
                )
                prev_sector_time = S.get("curLapTime", 0.0)
                sector += 1

            track = S.get("track", [0] * 19)
            focus = S.get("focus", [0] * 5)

            # Pad in case server sends fewer values
            track = list(track) + [0] * (19 - len(track))
            focus = list(focus) + [0] * (5 - len(focus))
            wheel_spin = list(S.get("wheelSpinVel", [])) + [0] * 4

            csv_buffer.append(
                f"{S.get('curLapTime')},{a['steer']},{a['accel']},{a['brake']},{a['gear']},"
                f"{S.get('speedX', 0)},{S.get('speedY', 0)},{S.get('speedZ', 0)},"
                f"{wheel_spin[0]},{wheel_spin[1]},{wheel_spin[2]},{wheel_spin[3]},"
                f"{S.get('trackPos', 0)},{S.get('distFromStart', 0)},"
                f"{S.get('angle', 0)},{S.get('rpm', 0)},{S.get('damage', 0)},"
                + ",".join(str(x) for x in track)
                + ","
                + ",".join(str(x) for x in focus)
                + "\n"
            )

            telemetry.append(
                (
                    S.get("distFromStart", 0.0),
                    S.get("trackPos", 0.0),
                    S.get("speedX", 0.0),
                )
            )

            if step % 100 == 0 and step > 0:
                csv_file.writelines(csv_buffer)
                csv_buffer.clear()
                csv_file.flush()

            step += 1


if __name__ == "__main__":
    main()
