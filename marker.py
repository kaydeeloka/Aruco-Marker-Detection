import cv2
import numpy as np
import os

IMAGES = [
    ("output/Aruco1_perspective.jpg", "result_aruco1"),
    ("output/Aruco2_perspective.jpg", "result_aruco2"),
    ("output/Aruco3_perspective.jpg", "result_aruco3"),
    ("output/Aruco4_perspective.jpg", "result_aruco4"),
    ("output/Aruco5_perspective.jpg", "result_aruco5"),
]
OUTPUT_DIR = "aruco"

MATCH_THRESHOLD = 0.45
NMS_IOU_THRESH = 0.25
MAX_MATCHES = 80

ENABLE_GRID_COMPLETION = True
EXPECTED_GRID_ROWS = 4
EXPECTED_GRID_COLS = 7
GRID_COMPLETION_MATCH_THRESHOLD = 0.30

GRID_TOL_RATIO = 0.45
MIN_CLUSTER_SIZE = 2


def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    return cv2.imread(path, flags)


def imwrite_unicode(path, img, params=None):
    return cv2.imwrite(path, img, params or [])


def normalize_for_matching(gray):
    bg = cv2.GaussianBlur(gray, (0, 0), 45)
    norm = cv2.divide(gray, bg, scale=128)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(norm)


def detect_aruco_seed(gray):
    aruco = cv2.aruco
    dictionary_names = [
        "DICT_4X4_50",
        "DICT_5X5_100",
        "DICT_6X6_250",
        "DICT_4X4_100",
        "DICT_5X5_50",
        "DICT_ARUCO_ORIGINAL",
    ]

    # Downscale large images so detection is fast; scale corners back afterwards
    h, w = gray.shape[:2]
    max_dim = 1600
    scale = min(1.0, max_dim / max(h, w))
    small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    variants = [small, cv2.equalizeHist(small), clahe.apply(small)]

    params = aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 71
    params.adaptiveThreshWinSizeStep = 10
    params.minMarkerPerimeterRate = 0.01
    params.maxMarkerPerimeterRate = 0.5

    for name in dictionary_names:
        if not hasattr(aruco, name):
            continue

        dictionary = aruco.getPredefinedDictionary(getattr(aruco, name))
        detector = aruco.ArucoDetector(dictionary, params)

        for variant in variants:
            corners, ids, _ = detector.detectMarkers(variant)
            if ids is None:
                continue

            best = None
            for corner, marker_id in zip(corners, ids.flatten()):
                pts = (corner.reshape(-1, 2) / scale).astype(np.float32)
                area = cv2.contourArea(pts)
                if best is None or area > best["area"]:
                    best = {
                        "corners": pts,
                        "center": tuple(np.mean(pts, axis=0)),
                        "area": float(area),
                        "id": int(marker_id),
                        "dict": name,
                    }
            if best is not None:
                return best

    return None


def crop_template(norm, seed):
    pts = seed["corners"]
    x, y, w, h = cv2.boundingRect(pts.astype(np.int32))

    side = int(round(max(w, h)))
    cx, cy = np.mean(pts, axis=0)
    side = max(40, side)

    x1 = int(round(cx - side / 2))
    y1 = int(round(cy - side / 2))
    x2 = x1 + side
    y2 = y1 + side

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(norm.shape[1], x2)
    y2 = min(norm.shape[0], y2)

    template = norm[y1:y2, x1:x2].copy()
    return template, max(template.shape[:2])


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter

    if union <= 0:
        return 0.0

    return inter / union


def template_candidates(norm, template, threshold):
    h, w = template.shape[:2]
    result = cv2.matchTemplate(norm, template, cv2.TM_CCOEFF_NORMED)
    work = result.copy()
    candidates = []

    while len(candidates) < MAX_MATCHES:
        _, max_val, _, max_loc = cv2.minMaxLoc(work)

        if max_val < threshold:
            break

        x, y = max_loc
        candidates.append({
            "bbox": (x, y, x + w, y + h),
            "center": (x + w / 2.0, y + h / 2.0),
            "score": float(max_val),
            "source": "template",
        })

        cv2.rectangle(
            work,
            (max(0, x - w // 2), max(0, y - h // 2)),
            (min(work.shape[1] - 1, x + w // 2), min(work.shape[0] - 1, y + h // 2)),
            -1,
            -1,
        )

    return candidates


def merge_candidates(candidates):
    candidates = sorted(candidates, key=lambda c: c["score"], reverse=True)
    merged = []

    for cand in candidates:
        duplicated = False

        for prev in merged:
            if box_iou(cand["bbox"], prev["bbox"]) > NMS_IOU_THRESH:
                duplicated = True
                break

        if not duplicated:
            merged.append(cand)

    return merged


def cluster_1d(values, tol):
    clusters = []

    for idx, value in sorted(enumerate(values), key=lambda p: p[1]):
        placed = False

        for cluster in clusters:
            center = np.mean([values[i] for i in cluster])

            if abs(value - center) <= tol:
                cluster.append(idx)
                placed = True
                break

        if not placed:
            clusters.append([idx])

    return clusters


def grid_filter(candidates, marker_side):
    if not candidates:
        return []

    tol = max(35.0, marker_side * GRID_TOL_RATIO)

    xs = [c["center"][0] for c in candidates]
    ys = [c["center"][1] for c in candidates]

    x_clusters = cluster_1d(xs, tol)
    y_clusters = cluster_1d(ys, tol)

    good_x = {
        i
        for cluster in x_clusters
        if len(cluster) >= MIN_CLUSTER_SIZE
        for i in cluster
    }

    good_y = {
        i
        for cluster in y_clusters
        if len(cluster) >= MIN_CLUSTER_SIZE
        for i in cluster
    }

    kept = []

    for i, cand in enumerate(candidates):
        high_conf = cand["score"] >= 0.55
        on_grid = i in good_x or i in good_y

        if high_conf or on_grid:
            kept.append(cand)

    return sorted(kept, key=lambda c: (c["center"][1], c["center"][0]))


def complete_grid(objects, weak_candidates, marker_side):
    if not ENABLE_GRID_COMPLETION or not objects:
        return objects

    row_tol = max(80.0, marker_side * 0.75)
    col_tol = max(90.0, marker_side * 0.75)

    strong_centers = np.array([o["center"] for o in objects], dtype=np.float32)
    row_clusters = cluster_1d(strong_centers[:, 1].tolist(), row_tol)

    if len(row_clusters) >= EXPECTED_GRID_ROWS:
        ranked_rows = sorted(row_clusters, key=lambda c: len(c), reverse=True)[:EXPECTED_GRID_ROWS]
        rows = sorted(
            float(np.mean([strong_centers[i, 1] for i in cluster]))
            for cluster in ranked_rows
        )
    else:
        y_min = float(np.min(strong_centers[:, 1]))
        y_max = float(np.max(strong_centers[:, 1]))
        rows = np.linspace(y_min, y_max, EXPECTED_GRID_ROWS).tolist()

    row_near = []

    for cand in weak_candidates:
        cx, cy = cand["center"]

        if min(abs(cy - row) for row in rows) <= row_tol:
            row_near.append(cand)

    col_points = [cand["center"][0] for cand in row_near]
    col_points += [obj["center"][0] for obj in objects]

    col_clusters = cluster_1d(col_points, col_tol)

    col_values = []

    for cluster in col_clusters:
        values = [col_points[i] for i in cluster]
        col_values.append(float(np.median(values)))

    col_values = sorted(col_values)

    # Tight snap tolerance = 45% of the minimum inter-column gap, so a marker
    # can only be assigned to its nearest column and never bleeds into an adjacent one.
    if len(col_values) >= 2:
        gaps = [col_values[i + 1] - col_values[i] for i in range(len(col_values) - 1)]
        snap_tol = min(gaps) * 0.45
    else:
        snap_tol = col_tol

    if len(col_values) >= EXPECTED_GRID_COLS:
        scored_cols = []

        for col in col_values:
            support_rows = set()

            for cand in row_near:
                cx, cy = cand["center"]

                if abs(cx - col) <= snap_tol:
                    row_idx = int(np.argmin([abs(cy - row) for row in rows]))
                    support_rows.add(row_idx)

            for obj in objects:
                cx, cy = obj["center"]

                if abs(cx - col) <= snap_tol:
                    row_idx = int(np.argmin([abs(cy - row) for row in rows]))
                    support_rows.add(row_idx)

            scored_cols.append((len(support_rows), col))

        cols = sorted(
            col
            for _, col in sorted(scored_cols, reverse=True)[:EXPECTED_GRID_COLS]
        )
    else:
        x_min = float(np.min(strong_centers[:, 0]))
        x_max = float(np.max(strong_centers[:, 0]))
        cols = np.linspace(x_min, x_max, EXPECTED_GRID_COLS).tolist()

    completed = []
    used = set()

    side = int(round(marker_side))
    half = side / 2.0

    for row in rows:
        for col in cols:
            best_idx = None
            best_dist = 1e9

            for idx, obj in enumerate(objects):
                if idx in used:
                    continue

                cx, cy = obj["center"]
                dist = np.hypot(cx - col, cy - row)

                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx

            if best_idx is not None and best_dist <= max(row_tol, col_tol):
                used.add(best_idx)
                completed.append(objects[best_idx])
            else:
                completed.append({
                    "bbox": (
                        int(round(col - half)),
                        int(round(row - half)),
                        int(round(col + half)),
                        int(round(row + half)),
                    ),
                    "center": (float(col), float(row)),
                    "score": 0.0,
                    "source": "grid_fill",
                })

    completed = sorted(completed, key=lambda c: (c["center"][1], c["center"][0]))
    return completed


def draw_results(img, objects):
    out = img.copy()

    for idx, obj in enumerate(objects, start=1):
        x1, y1, x2, y2 = map(int, obj["bbox"])
        cx, cy = obj["center"]

        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.circle(out, (int(round(cx)), int(round(cy))), 5, (0, 255, 255), -1)
        cv2.putText(
            out,
            str(idx),
            (x1, max(0, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
        )

    return out


def save_csv(path, objects):
    with open(path, "w", encoding="utf-8") as f:
        f.write("id,center_x,center_y,bbox_x,bbox_y,bbox_w,bbox_h,score,source\n")

        for idx, obj in enumerate(objects, start=1):
            x1, y1, x2, y2 = obj["bbox"]
            cx, cy = obj["center"]

            f.write(
                f"{idx},{cx:.1f},{cy:.1f},"
                f"{x1},{y1},{x2 - x1},{y2 - y1},"
                f"{obj['score']:.3f},{obj['source']}\n"
            )


def process_image(input_path, result_name):
    img = imread_unicode(input_path)

    if img is None:
        print(f"  [ERROR] image load failed: {input_path}")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    norm = normalize_for_matching(gray)

    seed = detect_aruco_seed(gray)

    if seed is None:
        print("  [ERROR] no seed marker found")
        return

    template, marker_side = crop_template(norm, seed)

    strong_candidates = template_candidates(norm, template, MATCH_THRESHOLD)
    weak_candidates = template_candidates(norm, template, GRID_COMPLETION_MATCH_THRESHOLD)

    merged = merge_candidates(strong_candidates)
    objects = grid_filter(merged, marker_side)
    objects = complete_grid(objects, weak_candidates, marker_side)

    overlay = draw_results(img, objects)

    overlay_path = os.path.join(OUTPUT_DIR, f"{result_name}.jpg")
    csv_path     = os.path.join(OUTPUT_DIR, f"{result_name}_centers.csv")

    imwrite_unicode(overlay_path, overlay, [cv2.IMWRITE_JPEG_QUALITY, 95])
    save_csv(csv_path, objects)

    print(f"  Seed: dict={seed.get('dict')} id={seed.get('id')}")
    print(f"  Marker side: {marker_side}px")
    print(f"  Strong candidates: {len(strong_candidates)}, Weak: {len(weak_candidates)}")
    print(f"  Detected grid markers: {len(objects)}")
    print(f"  Overlay : {overlay_path}")
    print(f"  CSV     : {csv_path}")
    for i, obj in enumerate(objects, start=1):
        cx, cy = obj["center"]
        print(f"  {i:02d}: center=({cx:.1f}, {cy:.1f}), score={obj['score']:.3f}, source={obj['source']}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for input_path, result_name in IMAGES:
        print(f"\n{'=' * 55}")
        print(f"Processing : {input_path}  ->  {result_name}")
        process_image(input_path, result_name)
    print(f"\n{'=' * 55}")
    print("Done.")


if __name__ == "__main__":
    main()
