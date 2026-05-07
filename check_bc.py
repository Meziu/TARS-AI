# check_bc.py
import glob

import joblib
import numpy as np
import pandas as pd
import torch
from neural_policy import DEVICE, ActorMLP
from train_data import FEATURE_COLS, TARGET_COLS

scaler = joblib.load("actor_scaler.pkl")
model = ActorMLP().to(DEVICE)
model.load_state_dict(torch.load("actor_bc.pt", map_location=DEVICE))
model.eval()

frames = []
for f in glob.glob("sessions/*/manual_log.csv"):
    frames.append(pd.read_csv(f))
df = pd.concat(frames).sample(10)

X = scaler.transform(df[FEATURE_COLS].values.astype("float32"))
X_t = torch.tensor(X, dtype=torch.float32).to(DEVICE)

with torch.no_grad():
    steer, accel, brake, gear_logits = model(X_t)
    gear = gear_logits.argmax(dim=1, keepdim=True).float()
    preds = torch.cat([steer, accel, brake, gear], dim=1).cpu().numpy()

print(f"{'':12} {'steer':>7} {'accel':>7} {'brake':>7} {'gear':>7}")
print("─" * 50)
for i, (pred, (_, row)) in enumerate(zip(preds, df.iterrows())):
    truth = [row[c] for c in TARGET_COLS]
    print(f"pred  {i:3d}:  {pred[0]:+.3f}  {pred[1]:.3f}  {pred[2]:.3f}  {pred[3]:.2f}")
    print(
        f"truth {i:3d}:  {truth[0]:+.3f}  {truth[1]:.3f}  {truth[2]:.3f}  {truth[3]:.2f}"
    )
    print()
