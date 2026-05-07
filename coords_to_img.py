def draw_trajectory(
    telemetry,
    image_path,
    raw_points,
    TORCS_TRACK_LENGTH=3610,
    TRACK_WIDTH_PIXELS=3,
    save_path="trajectory.png",
    smooth_centerline=True,
    smooth_trajectory=2,
):
    import matplotlib.cm as cm
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy.interpolate import splev, splprep

    # =========================
    # 1. BUILD CENTERLINE
    # =========================
    raw_points = np.array(raw_points)

    if smooth_centerline:
        tck, _ = splprep([raw_points[:, 0], raw_points[:, 1]], s=5)
        u = np.linspace(0, 1, 1000)
        centerline = np.array(splev(u, tck)).T
    else:
        centerline = raw_points

    # cumulative distances
    deltas = np.diff(centerline, axis=0)
    seg_lengths = np.linalg.norm(deltas, axis=1)
    cum_dist = np.concatenate([[0], np.cumsum(seg_lengths)])
    polyline_length = cum_dist[-1]

    # =========================
    # 2. MAPPING FUNCTIONS
    # =========================
    def get_center_point(dist):
        scaled_dist = dist * (polyline_length / TORCS_TRACK_LENGTH)
        scaled_dist = scaled_dist % polyline_length

        idx = np.searchsorted(cum_dist, scaled_dist) - 1
        idx = np.clip(idx, 0, len(cum_dist) - 2)

        seg_len = cum_dist[idx + 1] - cum_dist[idx]
        if seg_len == 0:
            return centerline[idx], idx

        t = (scaled_dist - cum_dist[idx]) / seg_len

        p0 = centerline[idx]
        p1 = centerline[idx + 1]

        return (1 - t) * p0 + t * p1, idx

    def get_normal(idx):
        p0 = centerline[idx]
        p1 = centerline[idx + 1]

        tangent = p1 - p0
        norm = np.linalg.norm(tangent)
        if norm == 0:
            return np.array([0.0, 0.0])

        tangent = tangent / norm
        return np.array([-tangent[1], tangent[0]])

    def map_to_image(dist, trackPos):
        point, idx = get_center_point(dist)
        normal = get_normal(idx)
        return point + normal * (trackPos * TRACK_WIDTH_PIXELS)

    # =========================
    # 3. MAP TELEMETRY
    # =========================
    mapped = []
    speeds = []

    for d, tp, spd in telemetry:
        x, y = map_to_image(d, tp)
        mapped.append((x, y))
        speeds.append(spd)

    mapped = np.array(mapped)
    speeds = np.array(speeds)

    # remove NaN / inf
    mask = np.isfinite(mapped).all(axis=1)
    mapped = mapped[mask]
    speeds = speeds[mask]

    # --- FORCE REMOVE ZERO-DISTANCE POINTS ---
    diffs = np.linalg.norm(np.diff(mapped, axis=0), axis=1)

    keep = np.ones(len(mapped), dtype=bool)

    # keep only points that actually move
    keep[1:] = diffs > 1e-6  # tighter than before

    mapped = mapped[keep]
    speeds = speeds[keep]

    print("Mapped points:", len(mapped))
    print("Unique points:", len(np.unique(mapped, axis=0)))
    print("Any NaN:", np.isnan(mapped).any())

    if len(mapped) < 4:
        raise ValueError(f"Not enough usable points for spline: {len(mapped)}")

    # =========================
    # 4. SMOOTH TRAJECTORY
    # =========================
    from scipy.interpolate import make_interp_spline

    mapped = np.array(mapped)
    speeds = np.array(speeds)

    deltas = np.linalg.norm(np.diff(mapped, axis=0), axis=1)
    t = np.concatenate([[0], np.cumsum(deltas)])

    # REMOVE duplicate t values (critical for spline)
    t, unique_idx = np.unique(t, return_index=True)

    mapped = mapped[unique_idx]
    speeds = speeds[unique_idx]

    t = t / t[-1]

    # resample parameter
    t_fine = np.linspace(0, 1, len(mapped) * 5)

    # stable spline interpolation (per axis)
    sx = make_interp_spline(t, mapped[:, 0], k=3)(t_fine)
    sy = make_interp_spline(t, mapped[:, 1], k=3)(t_fine)

    smooth = np.stack([sx, sy], axis=1)

    # speed interpolation
    speed_smooth = np.interp(t_fine, t, speeds)

    # =========================
    # 5. COLOR MAPPING
    # =========================
    vmin, vmax = speeds.min(), speeds.max()
    cmap = cm.get_cmap("turbo")

    def speed_to_color(v):
        t = (v - vmin) / (vmax - vmin + 1e-6)
        r, g, b, _ = cmap(t)
        return (int(r * 255), int(g * 255), int(b * 255))

    # =========================
    # 6. DRAW
    # =========================
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    for i in range(len(smooth) - 1):
        p1 = tuple(smooth[i])
        p2 = tuple(smooth[i + 1])
        color = speed_to_color(speed_smooth[i])
        draw.line([p1, p2], fill=color, width=3)

    if save_path:
        img.save(save_path)

    return img
