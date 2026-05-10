"""
best_configs.py — top 3 Optuna results ready to paste into neural_policy.py

HOW TO USE
----------
1. Copy a CONFIG block's constants into neural_policy.py (replace the existing ones at the top)
2. Run: python neural_policy.py   (or your training entry point)
3. Drive a lap, record the symptom sheet below
4. Use the TUNING GUIDE at the bottom to decide what to change next

══════════════════════════════════════════════════════════════════════════════
 CONFIG A — Trial 59  |  Best val_loss: 0.0639  (RECOMMENDED FIRST TEST)
══════════════════════════════════════════════════════════════════════════════
Character: most balanced weights, largest embed_dim, moderate dropout.
Start here.
"""

CONFIG_A = dict(
    hidden=128,
    embed_dim=64,  # largest embed — best sector discrimination
    dropout=0.10,
    lr=3.34e-4,
    weight_decay=9.93e-5,
    batch_size=1024,
    w_steer=0.6,
    w_accel=0.6,
    w_brake=0.4,
    w_gear=0.7,
    use_sampler=False,
    patience=23,
)

CONFIG_A2 = dict(
    hidden=128,
    embed_dim=64,
    dropout=0.10,
    lr=3.34e-4,
    weight_decay=9.93e-5,
    batch_size=1024,
    w_steer=0.95,
    w_accel=0.6,
    w_brake=0.3,
    w_gear=0.7,
    use_sampler=False,
    patience=23,
)

"""
══════════════════════════════════════════════════════════════════════════════
 CONFIG B — Trial 57  |  val_loss: 0.0728
══════════════════════════════════════════════════════════════════════════════
Character: slightly higher gear weight vs. accel/brake, lower LR.
Tends to produce smoother, more conservative gear choices.
Use if A has jerky gear changes or wrong gear on corner entry.
"""

CONFIG_B = dict(
    hidden=128,
    embed_dim=64,
    dropout=0.10,
    lr=1.64e-4,  # half of A's LR — trains slower but more stable
    weight_decay=9.61e-5,
    batch_size=1024,
    w_steer=0.5,
    w_accel=0.5,
    w_brake=0.5,  # brake equal to steer here
    w_gear=0.7,
    use_sampler=False,
    patience=21,
)

"""
══════════════════════════════════════════════════════════════════════════════
 CONFIG C — Trial 43  |  val_loss: 0.0787
══════════════════════════════════════════════════════════════════════════════
Character: higher steer weight (0.8), smaller embed_dim (16), less dropout.
Use if A understeer (turns too wide) — higher w_steer penalises steer
error more, producing sharper cornering. Also use if A crashes due to
not turning enough, not due to turning at the wrong time.
"""

CONFIG_C = dict(
    hidden=128,
    embed_dim=16,  # minimal embedding — faster, less overfitting to sectors
    dropout=0.05,
    lr=5.59e-4,
    weight_decay=3.23e-4,
    batch_size=1024,
    w_steer=0.8,  # highest steer weight of the three
    w_accel=0.8,
    w_brake=0.5,
    w_gear=0.5,  # lowest gear weight — gear changes freely
    use_sampler=False,
    patience=24,
)


# ══════════════════════════════════════════════════════════════════════════════
#  TESTING PLAN
# ══════════════════════════════════════════════════════════════════════════════
#
#  PREPARATION
#  -----------
#  Before driving, retrain each config with MORE EPOCHS than the tuning run.
#  The sweep used 40 epochs with cosine annealing and early stopping, but:
#  - 40 epochs is barely enough for config A's LR of 3.34e-4 to anneal properly
#  - Run 100-150 epochs; early stopping with patience=23 will catch over-training
#  - T_max in CosineAnnealingLR should match your epoch budget, not be fixed at 1024
#
#  WHAT TO RECORD PER LAP
#  ----------------------
#  For each config, drive at least 2 laps and note:
#
#  [ ] 1. Does the car complete the lap?
#  [ ] 2. Sector-by-sector quality:
#         - Sector 1 (first straight): speed, angle, stability
#         - Sector 2 (first curve set): corner entry, apex, exit
#         - Sector 3 (corkscrew): the critical section — entry, mid-corkscrew
#         - Sector 4 (long back straight): speed, steering drift
#         - Sector 5 (final chicane): braking point, gear, exit
#  [ ] 3. Best lap time (if completing)
#  [ ] 4. Average speed on straight
#  [ ] 5. Specific failure point if crashing (sector + frame description)
#
#  ══════════════════════════════════════════════════════════════════════════
#  SYMPTOM → DIAGNOSIS → FIX TABLE
#  ══════════════════════════════════════════════════════════════════════════
#
#  SYMPTOM: Drifts / crashes on long straight (original bug)
#  DIAGNOSIS: Steer bias from session memorisation, OR sector embedding not
#             distinguishing "high speed straight" from "corner approach"
#  FIX OPTIONS (in order of ease):
#    1. Try Config C (higher w_steer — penalises any steer error more)
#    2. Add a speed-normalised feature: speedX / maxSpeedX so the model
#       can condition on "I am moving very fast, steer near zero"
#    3. Check if a specific session is biasing the model: inspect which
#       sessions end up in val vs train and whether any have unusual
#       track positions
#
#  SYMPTOM: Understeer — turns too wide, clips outer curb
#  DIAGNOSIS: w_steer too low; model not penalised enough for steer error
#  FIX: Move toward Config C (w_steer=0.8) or manually increase w_steer
#       to 1.0–1.2 in your best base config. Do NOT exceed 1.5 or gear
#       dominance returns.
#
#  SYMPTOM: Oversteer — turns too sharp, loses rear on corner exit
#  DIAGNOSIS: w_steer slightly too high, or use_sampler was on and
#             over-represented sharp-turn frames
#  FIX: Lower w_steer toward 0.4–0.5. Confirm use_sampler=False.
#
#  SYMPTOM: Brakes too early (loses time but doesn't crash)
#  DIAGNOSIS: w_brake too high relative to w_accel
#  FIX: Lower w_brake to 0.2–0.3 or raise w_accel to 0.8. The best trials
#       had w_brake consistently at 0.4–0.5, never high.
#
#  SYMPTOM: Brakes too late or not at all (crashes into corners)
#  DIAGNOSIS: w_brake too low, or braking frames underrepresented
#  FIX: Re-enable use_sampler (it specifically overweights brake>0.05 frames)
#       AND raise w_brake to 0.6–0.8. This is the one case where use_sampler
#       may help despite its global cost.
#
#  SYMPTOM: Gear too low on straights (high RPM, low top speed)
#  DIAGNOSIS: w_gear too low; model not penalised for gear errors, defaults
#             to mean gear (probably 3-4)
#  FIX: Raise w_gear to 1.0–1.2. Do NOT go back to 1.7 — that caused early
#       stopping to fire on gear loss before steer improved.
#
#  SYMPTOM: Gear too high on corner entry (engine braking issues)
#  DIAGNOSIS: w_gear too low, model holds high gear through corners
#  FIX: Same as above — raise w_gear to 1.0. The gear head needs more signal.
#
#  SYMPTOM: Correct line, good gear, but too slow overall
#  DIAGNOSIS: w_accel too low; model not rewarded for full throttle
#  FIX: Raise w_accel to 0.8–1.0. Check that accel val loss component is
#       similar to steer and gear (they should be within 2–3× of each other).
#
#  SYMPTOM: Good through corners but crashes specifically at corkscrew
#  DIAGNOSIS: Sector embedding may not have enough resolution at the
#             corkscrew sectors; or the corkscrew sessions are outliers in
#             val split
#  FIX: Try Config A (embed_dim=64) if you were on C (embed_dim=16).
#       Also check: how many of your 154 sessions include clean corkscrew
#       laps? Fewer than ~10 clean corkscrew demos means the model hasn't
#       seen enough examples regardless of architecture.
#
#  SYMPTOM: Inconsistent — sometimes works, sometimes crashes same corner
#  DIAGNOSIS: The model has learned a bimodal distribution for that sector;
#             small input differences tip it into the wrong mode
#  FIX: This is a data problem first. Inspect your session logs for that
#       sector — if some sessions approach the corner at very different
#       speeds (human error in demos), the model has ambiguous signal.
#       Filter sessions where the corner entry speed is an outlier.
#
#  ══════════════════════════════════════════════════════════════════════════
#  SYSTEMATIC TESTING ORDER
#  ══════════════════════════════════════════════════════════════════════════
#
#  STEP 1: Run Config A for 2 laps. Record symptoms.
#          → If completes with minor issues: go to STEP 2 (fine-tune A)
#          → If crashes on straight: try Config C
#          → If crashes in corners: try Config B
#
#  STEP 2: Fine-tune Config A based on symptoms (one change at a time):
#          - Steer too wide  → w_steer: 0.6 → 0.8
#          - Steer too sharp → w_steer: 0.6 → 0.4
#          - Too slow        → w_accel: 0.6 → 0.8
#          - Late braking    → w_brake: 0.4 → 0.6, re-enable use_sampler
#          - Wrong gears     → w_gear:  0.7 → 1.0
#          Only change ONE weight per training run.
#
#  STEP 3: Once you have a completing config, extend epochs to 200-300.
#          At 40 epochs the cosine schedule barely completes one cycle —
#          the model hasn't fully converged. Use the same patience value.
#
#  STEP 4: Run 5 laps with the best config, record lap times.
#          If variance is high (>5 seconds between laps): data quality issue.
#          If variance is low but times are slow: model has converged to a
#          safe-but-slow policy — consider adding a lap-time reward signal
#          or increasing w_steer to push more aggressive cornering.
#
#  ══════════════════════════════════════════════════════════════════════════
#  WHAT TO LEARN FROM TEST RESULTS FOR NEXT TRAINING ROUND
#  ══════════════════════════════════════════════════════════════════════════
#
#  AFTER EACH LAP, LOG:
#  sector_times = {1: s, 2: s, 3: s, 4: s, 5: s}
#  failure_sector = N or None
#  gear_profile = "correct" | "one-low" | "one-high" | "erratic"
#  steer_character = "neutral" | "understeer" | "oversteer"
#  brake_character = "early" | "correct" | "late" | "missing"
#
#  From 5+ laps of data you can:
#  1. Identify which SECTOR needs more demo data (the one with worst times
#     or most crashes) → add targeted sessions for that section only
#  2. Identify which HEAD is the bottleneck (by matching symptoms to the
#     loss component table in compute_loss) → adjust that weight next run
#  3. If all sectors are OK except the corkscrew: the sector embedding
#     for sectors ~[300, 450] (distFromStart / 5) needs more resolution —
#     consider halving SECTOR_SIZE_M to 2.5 m in that range, which would
#     require a custom embedding lookup rather than uniform spacing
