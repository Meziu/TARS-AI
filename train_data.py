import shutil

import numpy as np

MODEL_PATH = "knn_driver.pkl"

N_TRACK = 19
N_FOCUS = 5

TRACK_COLS = [f"track_{i}" for i in range(N_TRACK)]
FOCUS_COLS = [f"focus_{i}" for i in range(N_FOCUS)]
SCALAR_COLS = [
    "speedX",
    "speedY",
    # "speedZ",
    # "rpm",
    # "frontLeftSpin",
    # "frontRightSpin",
    # "rearLeftSpin",
    # "rearRightSpin",
    "trackPos",
    "distFromStart",
    "angle",
]

FEATURE_COLS = SCALAR_COLS + TRACK_COLS
TARGET_COLS = ["steer", "accel", "brake", "gear"]

CSV_HEADER = (
    "time,steer,accel,brake,gear,speedX,speedY,speedZ,frontLeftSpin,frontRightSpin,rearLeftSpin,rearRightSpin,trackPos,distFromStart,angle,rpm,damage,"
    + ",".join(f"track_{i}" for i in range(19))
    + ","
    + ",".join(f"focus_{i}" for i in range(5))
    + "\n"
)

#   [start_m, end_m, nome]
SECTORS = [
    (0, 390, "Rettilineo 1"),
    (390, 560, "Curva 1"),
    (560, 720, "Rettilineo 2"),
    (720, 820, "Curva 2"),
    (820, 980, "Rettilineo 3"),
    (980, 1080, "Curva 3"),
    (1080, 1460, "Rettilineo 4"),
    (1460, 1650, "Curva 4"),
    (1650, 1900, "Rettilineo 5"),
    (1900, 1970, "Curva 5"),
    (1970, 2400, "Rettilineo 6"),
    (2400, 2540, "Serpentina S"),
    (2540, 2650, "Rettilineo 7"),
    (2650, 2800, "Curva 6"),
    (2800, 2930, "Rettilineo 8"),
    (2930, 3010, "Curva 7"),
    (3010, 3210, "Rettilineo 9"),
    (3210, 3300, "Curva 8"),
    (3300, 3610, "Rettilineo 10"),
]

dtype = np.dtype(
    [
        ("id", np.int32),
        ("start_m", np.float32),
        ("end_m", np.float32),
        ("length_m", np.float32),
    ]
)

sectors = np.empty(len(SECTORS), dtype=dtype)
names = []
for i, (s, e, name) in enumerate(SECTORS):
    sectors[i] = (i + 1, s, e, e - s)
    names.append(name)
names = np.array(names)


def print_sectors(ids=None):
    mask = (
        np.ones(len(sectors), dtype=bool)
        if ids is None
        else np.isin(sectors["id"], ids)
    )
    rows = sectors[mask]
    rnames = names[mask]
    print("\n" + "─" * 58)
    print(f"  {'ID':>3}  {'Da':>6}  {'A':>6}  {'Lung':>6}  Nome")
    print("─" * 58)
    for r, n in zip(rows, rnames):
        print(
            f"  {r['id']:>3}  {r['start_m']:>5.0f}m  {r['end_m']:>5.0f}m"
            f"  {r['length_m']:>5.0f}m  {n}"
        )
    print("─" * 58)
    print(f"  Totale: {rows['length_m'].sum():.0f} m  —  {mask.sum()} settori\n")


def parse_selection(raw: str) -> np.ndarray:
    """
    Formati accettati (combinabili con virgola):
      *  /  all   → tutti
      3          → singolo
      2-5        → range inclusivo
    """
    raw = raw.strip().lower()
    if raw in ("*", "all", "tutti"):
        return sectors["id"].copy()
    selected = set()
    for token in raw.split(","):
        token = token.strip()
        if "-" in token:
            a, b = token.split("-", 1)
            selected.update(range(int(a), int(b) + 1))
        else:
            selected.add(int(token))
    arr = np.array(sorted(selected), dtype=np.int32)
    return arr[np.isin(arr, sectors["id"])]


def is_in_selection(value_m: float, ids: np.ndarray) -> bool:
    """
    Restituisce True se `value_m` ricade in almeno uno
    dei settori indicati da `ids`.
    """
    mask = np.isin(sectors["id"], ids)
    return bool(
        np.any(
            (value_m >= sectors["start_m"][mask]) & (value_m < sectors["end_m"][mask])
        )
    )


def is_in_turn(value_m: float) -> bool:
    ids = np.array([2, 4, 6, 8, 10, 12, 14, 16, 18])

    return is_in_selection(value_m, ids)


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
