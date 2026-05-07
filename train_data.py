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
    "rpm",
    # "frontLeftSpin",
    # "frontRightSpin",
    # "rearLeftSpin",
    # "rearRightSpin",
    "trackPos",
    "distFromStart",
    "angle",
]

FEATURE_COLS = SCALAR_COLS + TRACK_COLS + FOCUS_COLS
TARGET_COLS = ["steer", "accel", "brake", "gear"]

# ──────────────────────────────────────────────
# 1. Settori del circuito
# ──────────────────────────────────────────────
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


# ──────────────────────────────────────────────
# 2. Stampa
# ──────────────────────────────────────────────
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


# ──────────────────────────────────────────────
# 3. Parsing selezione
# ──────────────────────────────────────────────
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
