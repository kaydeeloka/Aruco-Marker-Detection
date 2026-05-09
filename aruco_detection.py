import cv2
import numpy as np
import os

# ── Configuration ──────────────────────────────────────────────────────────────
OUTPUT_DIR = "aruco"

MATCH_THRESHOLD             = 0.45
NMS_IOU_THRESH              = 0.25
MAX_MATCHES                 = 80
ENABLE_GRID_COMPLETION      = True
GRID_COMPLETION_MATCH_THRESHOLD = 0.30
GRID_TOL_RATIO              = 0.45
MIN_CLUSTER_SIZE            = 2

# (input_path, result_name, grid_rows, grid_cols)
IMAGES = [
    ("Aruco1.jpg", "result_aruco1", 4, 7),
    ("Aruco2.jpg", "result_aruco2", 4, 7),
    ("Aruco3.jpg", "result_aruco3", 4, 7),
    ("Aruco4.jpg", "result_aruco4", 4, 7),
    ("Aruco5.jpg", "result_aruco5", 4, 7),
]

# ── Preprocessing ──────────────────────────────────────────────────────────────
def normalize_for_matching(gray):
    bg = cv2.GaussianBlur(gray, (0, 0), 45)
    norm = cv2.divide(gray, bg, scale=128)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(norm)


def preprocess_aruco1(img):
    h, w = img.shape[:2]
    src = np.float32([[232, 545], [3737, 512], [3746, 2307], [552, 2854]])
    dst = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    warped   = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h))
    gray     = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, 9, 75, 75)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(denoised)
    kernel   = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]]) * 0.5
    return cv2.filter2D(enhanced, -1, kernel)


def preprocess_aruco2(img):
    h, w = img.shape[:2]
    M    = cv2.getRotationMatrix2D((w//2, h//2), 4, 1.0)
    img  = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT)
    gray     = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, 9, 75, 75)
    enhanced = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8, 8)).apply(denoised)
    kernel   = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    return cv2.filter2D(enhanced, -1, kernel)


def preprocess_aruco3(img):
    h, w = img.shape[:2]
    src  = np.float32([[0, 66], [3999, 88], [3999, 2508], [0, 2999]])
    dst  = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    warped   = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h))
    gray     = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    kernel   = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    return cv2.filter2D(enhanced, -1, kernel)


def preprocess_aruco4(img):
    h, w = img.shape[:2]
    src  = np.float32([[0, 0], [3900, 350], [3500, 3550], [450, 3900]])
    dst  = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    warped  = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h))
    gray_w  = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray_w, 1, 255, cv2.THRESH_BINARY)
    bx, by, bw, bh = cv2.boundingRect(binary)
    cropped  = warped[by:by+bh, bx:bx+bw]
    upscaled = cv2.resize(cropped, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LANCZOS4)
    gray_up  = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray_up, 7, 50, 50)
    enhanced = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(denoised)
    blur     = cv2.GaussianBlur(enhanced, (0, 0), 3)
    return cv2.addWeighted(enhanced, 1.5, blur, -0.5, 0)


def preprocess_aruco5(img):
    h, w  = img.shape[:2]
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edged = cv2.Canny(cv2.GaussianBlur(gray, (7, 7), 0), 30, 150)
    cnts, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    warped  = img
    for c in sorted(cnts, key=cv2.contourArea, reverse=True):
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4:
            pts  = approx.reshape(4, 2).astype("float32")
            s    = pts.sum(axis=1)
            diff = np.diff(pts, axis=1)
            rect = np.float32([pts[np.argmin(s)], pts[np.argmin(diff)],
                               pts[np.argmax(s)], pts[np.argmax(diff)]])
            bx, by, bw, bh = cv2.boundingRect(approx)
            dst  = np.float32([[bx, by], [bx+bw, by], [bx+bw, by+bh], [bx, by+bh]])
            warped = cv2.warpPerspective(img, cv2.getPerspectiveTransform(rect, dst), (w, h))
            break
    gray_w = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(clipLimit=4.0, tileGridSize=(12, 12)).apply(gray_w)


PREPROCESS_FN = {
    "Aruco1": preprocess_aruco1,
    "Aruco2": preprocess_aruco2,
    "Aruco3": preprocess_aruco3,
    "Aruco4": preprocess_aruco4,
    "Aruco5": preprocess_aruco5,
}

# ── Seed detection ─────────────────────────────────────────────────────────────
def detect_aruco_seed(gray):
    aruco_mod = cv2.aruco
    dict_names = [
        "DICT_4X4_50", "DICT_5X5_100", "DICT_6X6_250",
        "DICT_4X4_100", "DICT_5X5_50", "DICT_ARUCO_ORIGINAL",
    ]
    h, w  = gray.shape[:2]
    scale = min(1.0, 1600 / max(h, w))
    small = cv2.resize(gray, (int(w*scale), int(h*scale)),
                       interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    variants = [small, cv2.equalizeHist(small), clahe.apply(small)]

    params = aruco_mod.DetectorParameters()
    params.adaptiveThreshWinSizeMin  = 3
    params.adaptiveThreshWinSizeMax  = 71
    params.adaptiveThreshWinSizeStep = 10
    params.minMarkerPerimeterRate    = 0.01
    params.maxMarkerPerimeterRate    = 0.5

    for name in dict_names:
        if not hasattr(aruco_mod, name):
            continue
        detector = aruco_mod.ArucoDetector(
            aruco_mod.getPredefinedDictionary(getattr(aruco_mod, name)), params)
        for variant in variants:
            corners, ids, _ = detector.detectMarkers(variant)
            if ids is None:
                continue
            best = None
            for corner, mid in zip(corners, ids.flatten()):
                pts  = (corner.reshape(-1, 2) / scale).astype(np.float32)
                area = cv2.contourArea(pts)
                if best is None or area > best["area"]:
                    best = {"corners": pts, "center": tuple(np.mean(pts, axis=0)),
                            "area": float(area), "id": int(mid), "dict": name}
            if best is not None:
                return best
    return None

# ── Template matching ──────────────────────────────────────────────────────────
def crop_template(norm, seed):
    pts  = seed["corners"]
    x, y, w, h = cv2.boundingRect(pts.astype(np.int32))
    side = max(40, int(round(max(w, h))))
    cx, cy = np.mean(pts, axis=0)
    x1 = max(0, int(round(cx - side/2)))
    y1 = max(0, int(round(cy - side/2)))
    x2 = min(norm.shape[1], x1 + side)
    y2 = min(norm.shape[0], y1 + side)
    template = norm[y1:y2, x1:x2].copy()
    return template, max(template.shape[:2])


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter = max(0, min(ax2,bx2)-max(ax1,bx1)) * max(0, min(ay2,by2)-max(ay1,by1))
    union = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter / union if union > 0 else 0.0


def template_candidates(norm, template, threshold):
    h, w  = template.shape[:2]
    work  = cv2.matchTemplate(norm, template, cv2.TM_CCOEFF_NORMED).copy()
    cands = []
    while len(cands) < MAX_MATCHES:
        _, max_val, _, (x, y) = cv2.minMaxLoc(work)
        if max_val < threshold:
            break
        cands.append({"bbox": (x, y, x+w, y+h),
                      "center": (x+w/2.0, y+h/2.0),
                      "score": float(max_val), "source": "template"})
        cv2.rectangle(work,
                      (max(0, x-w//2), max(0, y-h//2)),
                      (min(work.shape[1]-1, x+w//2), min(work.shape[0]-1, y+h//2)),
                      -1, -1)
    return cands


def merge_candidates(candidates):
    out = []
    for c in sorted(candidates, key=lambda c: c["score"], reverse=True):
        if not any(box_iou(c["bbox"], p["bbox"]) > NMS_IOU_THRESH for p in out):
            out.append(c)
    return out

# ── Grid filtering & completion ────────────────────────────────────────────────
def cluster_1d(values, tol):
    clusters = []
    for idx, val in sorted(enumerate(values), key=lambda p: p[1]):
        placed = False
        for cl in clusters:
            if abs(val - np.mean([values[i] for i in cl])) <= tol:
                cl.append(idx); placed = True; break
        if not placed:
            clusters.append([idx])
    return clusters


def grid_filter(candidates, marker_side):
    if not candidates:
        return []
    tol   = max(35.0, marker_side * GRID_TOL_RATIO)
    xs    = [c["center"][0] for c in candidates]
    ys    = [c["center"][1] for c in candidates]
    good_x = {i for cl in cluster_1d(xs, tol) if len(cl) >= MIN_CLUSTER_SIZE for i in cl}
    good_y = {i for cl in cluster_1d(ys, tol) if len(cl) >= MIN_CLUSTER_SIZE for i in cl}
    kept  = [c for i, c in enumerate(candidates)
             if c["score"] >= 0.55 or i in good_x or i in good_y]
    return sorted(kept, key=lambda c: (c["center"][1], c["center"][0]))


def complete_grid(objects, weak, marker_side, grid_rows, grid_cols):
    if not ENABLE_GRID_COMPLETION or not objects:
        return objects

    row_tol = max(80.0, marker_side * 0.75)
    col_tol = max(90.0, marker_side * 0.75)
    centers = np.array([o["center"] for o in objects], dtype=np.float32)

    row_cls = cluster_1d(centers[:, 1].tolist(), row_tol)
    if len(row_cls) >= grid_rows:
        top = sorted(row_cls, key=len, reverse=True)[:grid_rows]
        rows = sorted(float(np.mean([centers[i, 1] for i in cl])) for cl in top)
    else:
        rows = np.linspace(centers[:, 1].min(), centers[:, 1].max(), grid_rows).tolist()

    row_near = [c for c in weak
                if min(abs(c["center"][1] - r) for r in rows) <= row_tol]
    col_pts  = [c["center"][0] for c in row_near] + [o["center"][0] for o in objects]
    col_vals = sorted(float(np.median([col_pts[i] for i in cl]))
                      for cl in cluster_1d(col_pts, col_tol))

    snap_tol = (min(col_vals[i+1]-col_vals[i] for i in range(len(col_vals)-1)) * 0.45
                if len(col_vals) >= 2 else col_tol)

    if len(col_vals) >= grid_cols:
        scored = []
        for col in col_vals:
            hits = set()
            for c in row_near + objects:
                if abs(c["center"][0] - col) <= snap_tol:
                    hits.add(int(np.argmin([abs(c["center"][1] - r) for r in rows])))
            scored.append((len(hits), col))
        cols = sorted(col for _, col in sorted(scored, reverse=True)[:grid_cols])
    else:
        cols = np.linspace(centers[:, 0].min(), centers[:, 0].max(), grid_cols).tolist()

    half = marker_side / 2.0
    completed, used = [], set()
    for row in rows:
        for col in cols:
            best_idx, best_dist = None, 1e9
            for idx, obj in enumerate(objects):
                if idx in used:
                    continue
                d = np.hypot(obj["center"][0]-col, obj["center"][1]-row)
                if d < best_dist:
                    best_dist, best_idx = d, idx
            if best_idx is not None and best_dist <= max(row_tol, col_tol):
                used.add(best_idx)
                completed.append(objects[best_idx])
            else:
                completed.append({"bbox": (int(col-half), int(row-half),
                                           int(col+half), int(row+half)),
                                  "center": (float(col), float(row)),
                                  "score": 0.0, "source": "grid_fill"})
    return sorted(completed, key=lambda c: (c["center"][1], c["center"][0]))

# ── Output ─────────────────────────────────────────────────────────────────────
def draw_results(img, objects):
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for idx, obj in enumerate(objects, start=1):
        x1, y1, x2, y2 = map(int, obj["bbox"])
        cx, cy = int(obj["center"][0]), int(obj["center"][1])
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.circle(out, (cx, cy), 5, (0, 255, 255), -1)
        cv2.putText(out, str(idx), (x1, max(0, y1-8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
    return out


def save_csv(path, objects):
    with open(path, "w", encoding="utf-8") as f:
        f.write("id,center_x,center_y,bbox_x,bbox_y,bbox_w,bbox_h,score,source\n")
        for idx, obj in enumerate(objects, start=1):
            x1, y1, x2, y2 = obj["bbox"]
            cx, cy = obj["center"]
            f.write(f"{idx},{cx:.1f},{cy:.1f},"
                    f"{x1},{y1},{x2-x1},{y2-y1},"
                    f"{obj['score']:.3f},{obj['source']}\n")

# ── Per-image pipeline ─────────────────────────────────────────────────────────
def process_image(input_path, result_name, grid_rows, grid_cols):
    img = cv2.imread(input_path)
    if img is None:
        print(f"  [ERROR] Cannot load: {input_path}")
        return

    # ── Step 1: Preprocess & save perspective image ───────────────────────────
    base = os.path.splitext(os.path.basename(input_path))[0]
    key  = next((k for k in PREPROCESS_FN if k in base), "Aruco3")

    enhanced    = PREPROCESS_FN[key](img)          # perspective-corrected grayscale
    perspective = normalize_for_matching(enhanced)  # first normalisation → saved to disk

    os.makedirs("output", exist_ok=True)
    perspective_path = os.path.join("output", f"{base}_perspective.jpg")
    cv2.imwrite(perspective_path, perspective)
    print(f"  Perspective saved : {perspective_path}")

    # ── Step 2: Detect ArUco markers on the perspective image ────────────────
    # Replicate marker1.py exactly: seed detection on once-normalised image,
    # template matching on twice-normalised image.
    norm = normalize_for_matching(perspective)

    seed = detect_aruco_seed(perspective)
    if seed is None:
        print("  [ERROR] No seed marker found")
        return

    template, marker_side = crop_template(norm, seed)
    strong  = template_candidates(norm, template, MATCH_THRESHOLD)
    weak    = template_candidates(norm, template, GRID_COMPLETION_MATCH_THRESHOLD)
    merged  = merge_candidates(strong)
    objects = grid_filter(merged, marker_side)
    objects = complete_grid(objects, weak, marker_side, grid_rows, grid_cols)

    overlay = draw_results(perspective, objects)  # draw on perspective image

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(OUTPUT_DIR, f"{result_name}.jpg"),
                overlay, [cv2.IMWRITE_JPEG_QUALITY, 95])
    save_csv(os.path.join(OUTPUT_DIR, f"{result_name}_centers.csv"), objects)

    print(f"  Seed       : dict={seed['dict']}  id={seed['id']}")
    print(f"  Marker px  : {marker_side}")
    print(f"  Candidates : {len(strong)} strong / {len(weak)} weak")
    print(f"  Detected   : {len(objects)} markers")
    for i, obj in enumerate(objects, 1):
        cx, cy = obj["center"]
        print(f"  {i:02d}: ({cx:.0f}, {cy:.0f})  "
              f"score={obj['score']:.3f}  [{obj['source']}]")

# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    for input_path, result_name, grid_rows, grid_cols in IMAGES:
        print(f"\n{'=' * 55}")
        print(f"Image  : {input_path}  ->  {result_name}")
        process_image(input_path, result_name, grid_rows, grid_cols)
    print(f"\n{'=' * 55}")
    print("Done. Results saved to the 'aruco' folder.")


if __name__ == "__main__":
    main()
