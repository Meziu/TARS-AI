MODEL_PATH = "knn_driver.pkl"

N_TRACK = 19
N_FOCUS = 5

TRACK_COLS = [f"track_{i}" for i in range(19)]
FOCUS_COLS = [f"focus_{i}" for i in range(5)]
SCALAR_COLS = ["speedX", "trackPos", "distFromStart", "angle"]

FEATURE_COLS = SCALAR_COLS + TRACK_COLS
TARGET_COLS = ["steer", "accel", "brake", "gear"]
