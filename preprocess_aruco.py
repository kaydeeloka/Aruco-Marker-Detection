import cv2
import numpy as np
import os


def normalize_for_matching(gray):
    bg = cv2.GaussianBlur(gray, (0, 0), 45)
    norm = cv2.divide(gray, bg, scale=128)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(norm)

def preprocess_aruco1(img):
    """
    FIXED: Uses manual screen corners for perspective correction,
    similar to preprocess_aruco3 and preprocess_aruco4.
    """
    height, width = img.shape[:2]

    # --- STEP 1: MANUAL PERSPECTIVE CORRECTION ---
    manual_screen_corners = np.array([
        [232,  545],    # Top-Left (x, y)
        [3737, 512],   # Top-Right (x, y)
        [3746, 2307], # Bottom-Right (x, y)
        [552,  2854]   # Bottom-Left (x, y)
    ], dtype="float32")

    # Map to bounding box to avoid the 'zoom-in' effect
    dst = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(manual_screen_corners, dst)
    warped = cv2.warpPerspective(img, M, (width, height))

    # --- STEP 2: NOISE REDUCTION & CONTRAST (On the straightened image) ---
    gray_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

    # Bilateral filter removes 'screen grain' (moiré patterns) while keeping marker edges sharp
    denoised = cv2.bilateralFilter(gray_warped, 9, 75, 75)

    # CLAHE balances the light if there is a 'glare' on one side of the laptop
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # --- STEP 3: MILD SHARPENING ---
    kernel = np.array([[-1, -1, -1], 
                       [-1,  9, -1], 
                       [-1, -1, -1]]) * 0.5
    enhanced = cv2.filter2D(enhanced, -1, kernel)

    return enhanced

def preprocess_aruco2(img):
    """
    Aruco2: Handles moiré patterns. 
    Returns only the enhanced image.
    """
    (h, w) = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, 4, 1.0)
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, 9, 75, 75)
    clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    enhanced = cv2.filter2D(enhanced, -1, kernel)
    return enhanced

def preprocess_aruco3(img):
    """
    Perspective rectification to fix the off-axis projection
    using manual screen corners and zooming out to include the entire computer screen.
    """
    height, width = img.shape[:2]

    # --- STEP 1: MANUAL PERSPECTIVE CORRECTION WITH CROPPING ---
    manual_screen_corners = np.array([
        [0,  66],    # Top-Left (x, y) closer to outer bezel
        [3999, 88],   # Top-Right (x, y)
        [3999, 2508], # Bottom-Right (x, y)
        [0,  2999]   # Bottom-Left (x, y)
    ], dtype="float32")

    # Adjust the destination points to include the entire screen
    dst = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(manual_screen_corners, dst)
    warped = cv2.warpPerspective(img, M, (width, height))

    # --- STEP 2: CONTRAST ENHANCEMENT ---
    gray_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray_warped)

    # --- STEP 3: SHARPENING ---
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    enhanced = cv2.filter2D(enhanced, -1, kernel)

    return enhanced

def preprocess_aruco4(img):
    """
    FIXED ArUco4: Straightens angle FIRST, then upscales and boosts edges.
    Optimized for small/distant markers.
    """
    height, width = img.shape[:2]

    # --- 1. PERSPECTIVE CORRECTION (Do this first on raw data) ---
    manual_screen_corners = np.array([
        [0,  0],    # Top-Left (x, y) closer to outer bezel
        [3900, 350],   # Top-Right (x, y)
        [3500, 3550], # Bottom-Right (x, y) aligned to the corner
        [450,  3900]   # Bottom-Left (x, y)
    ], dtype="float32")

    # Adjust the destination points to include the entire screen
    dst = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(manual_screen_corners, dst)
    warped = cv2.warpPerspective(img, M, (width, height))

    # Remove black background by cropping to the valid region
    gray_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray_warped, 1, 255, cv2.THRESH_BINARY)
    x, y, w, h = cv2.boundingRect(binary)
    cropped = warped[y:y+h, x:x+w]

    # --- 2. UPSCALING & ENHANCEMENT (On the straightened image) ---
    # Upscale by 2x to make small markers larger for the detector
    upscaled = cv2.resize(cropped, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LANCZOS4)
    gray_up = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)

    # Bilateral filter to remove sensor noise without blurring marker edges
    denoised = cv2.bilateralFilter(gray_up, 7, 50, 50)

    # CLAHE with a higher clip limit for distant, low-contrast markers
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # --- 3. EDGE BOOST (Sharpening) ---
    # Using a soft unsharp mask instead of raw Laplacian to reduce grain
    gaussian_blur = cv2.GaussianBlur(enhanced, (0, 0), 3)
    enhanced = cv2.addWeighted(enhanced, 1.5, gaussian_blur, -0.5, 0)

    return enhanced

def preprocess_aruco5(img):
    """Perspective rectification with bit-sharpening."""
    height, width = img.shape[:2]
    gray_raw = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray_raw, (7, 7), 0)
    edged = cv2.Canny(blurred, 30, 150)
    cnts, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
    warped = img
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            pts = approx.reshape(4, 2)
            rect = np.zeros((4, 2), dtype="float32")
            s = pts.sum(axis=1)
            rect[0], rect[2] = pts[np.argmin(s)], pts[np.argmax(s)]
            diff = np.diff(pts, axis=1)
            rect[1], rect[3] = pts[np.argmin(diff)], pts[np.argmax(diff)]
            x, y, w, h = cv2.boundingRect(approx)
            dst = np.array([[x, y], [x+w, y], [x+w, y+h], [x, y+h]], dtype="float32")
            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(img, M, (width, height))
            break
    gray_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(12, 12))
    enhanced = clahe.apply(gray_warped)
    return enhanced

def process_all_images(image_list):
    # Create output folder if it doesn't exist
    output_folder = "output"
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for filename in image_list:
        if not os.path.exists(filename):
            print(f"Skipping: {filename} (Not found)")
            continue
        img = cv2.imread(filename)
        print(f"Processing: {filename}...")

        if "Aruco1" in filename:
            enhanced = preprocess_aruco1(img)
        elif "Aruco2" in filename:
            enhanced = preprocess_aruco2(img)
        elif "Aruco3" in filename:
            enhanced = preprocess_aruco3(img)
        elif "Aruco4" in filename:
            enhanced = preprocess_aruco4(img)
        elif "Aruco5" in filename:
            enhanced = preprocess_aruco5(img)
        else:
            enhanced = preprocess_aruco3(img)

        enhanced = normalize_for_matching(enhanced)

        base = os.path.splitext(os.path.basename(filename))[0]
        output_path = os.path.join(output_folder, f"{base}_perspective.jpg")
        cv2.imwrite(output_path, enhanced)
        print(f"Saved: {output_path}")

if __name__ == "__main__":
    images = ["Aruco1.jpg", "Aruco2.jpg", "Aruco3.jpg", "Aruco4.jpg", "Aruco5.jpg"]
    process_all_images(images)