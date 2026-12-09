"""
Day 1 - Computer Vision : Practical Activities + Robot Image Analyzer
"""

# ===================== IMPORT LIBRARIES =====================
import os
import sys

try:
    import cv2                      # OpenCV: image reading, processing, display
except ImportError:
    sys.exit("Run in terminal:  pip install opencv-python numpy")
import numpy as np                  # NumPy: images are stored as NumPy arrays


# ===================== ATTACH YOUR IMAGE HERE =====================
IMAGE_PATH = r"D:\6months_physical_ai_training\M3_Day1_Computer_Vision(7_12_26)\city_street2.png.jpeg"   # full path, keep the r


# ---------------- SETTINGS (experiment with these) ----------------
BLUR_KERNEL = (15, 15)         # odd numbers: (5,5) (9,9) (15,15); bigger = more blur
CANNY_LOW, CANNY_HIGH = 50, 150  # Canny thresholds; lower values = more edges
RESIZE_SCALE = 0.5             # 0.5 = half size
OBSTACLE_THRESHOLD = 6.0       # edge-density % above which a zone is blocked
ROI_TOP = 0.6                  # path-ahead region starts at 60% of height
SHOW_ORIGINAL_TOO = True       # 6th slot of the grid: original image (False = blank)


# ===================== OUTPUT FOLDER =====================
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)   # creates 'outputs' next to this script


# ===================== HELPER FUNCTIONS =====================
def save(name, im):
    # Save an image into the outputs folder
    cv2.imwrite(os.path.join(OUT, name), im)


def fit(im, max_w=450, max_h=330):
    # Shrink an image so it fits on the screen (never enlarges)
    s = min(max_w / im.shape[1], max_h / im.shape[0], 1.0)
    return cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s))) if s < 1 else im


def tile(im, text):
    """400x300 tile with a title bar (gray images are converted to BGR)."""
    if im.ndim == 2:                                   # gray has 1 channel; convert to 3 so tiles can be stacked
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    im = cv2.resize(im, (400, 300))
    cv2.rectangle(im, (0, 0), (400, 24), (0, 0, 0), -1)   # black title bar
    cv2.putText(im, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return im


def shape_name(contour):
    # Name a shape by counting the corners of its simplified outline
    approx = cv2.approxPolyDP(contour, 0.04 * cv2.arcLength(contour, True), True)
    n = len(approx)
    if n == 3:
        return "triangle"
    if n == 4:
        _, _, bw, bh = cv2.boundingRect(approx)
        return "square" if 0.9 <= bw / max(bh, 1) <= 1.1 else "rectangle"
    return "circle/round" if n > 6 else "polygon"


# ===================== PRACTICAL ACTIVITIES =====================
print("=" * 60)
print("PART A - PRACTICAL ACTIVITIES")
print("=" * 60)

# ---------------- 1. READ THE IMAGE ----------------
img = cv2.imread(IMAGE_PATH)       # returns a NumPy array in B, G, R order (None if file not found)
if img is None:
    sys.exit(f"Cannot read image. Check the path and file extension:\n{IMAGE_PATH}")

# ---------------- 2. DIMENSIONS AND CHANNELS ----------------
h, w, c = img.shape                # shape = (height, width, channels)
print(f"Width        : {w} px")
print(f"Height       : {h} px")
print(f"Channels     : {c} (Blue, Green, Red)")
print(f"Total pixels : {w * h}")
print(f"Data type    : {img.dtype}")
print(f"Shape        : {img.shape}")

# ----------------  PROCESSING STEPS ----------------
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)                       # Gray = 0.299R+0.587G+0.114B (3 channels -> 1)
resized = cv2.resize(img, (int(w * RESIZE_SCALE), int(h * RESIZE_SCALE)),
                     interpolation=cv2.INTER_AREA)                 # INTER_AREA is best for shrinking; size = (width, height)
cropped = img[int(h * 0.25):int(h * 0.75), int(w * 0.25):int(w * 0.75)]   # img[y1:y2, x1:x2] (rows first, then columns)
blurred = cv2.GaussianBlur(img, BLUR_KERNEL, 0)                    # smooths the image and removes noise
edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), CANNY_LOW, CANNY_HIGH)   # blur the gray image first, then Canny
edge_pct = 100 * cv2.countNonZero(edges) / (w * h)                 # percentage of pixels that are edges

print(f"Grayscale    : shape {gray.shape} (1 channel)")
print(f"Resized      : {resized.shape[1]}x{resized.shape[0]}")
print(f"Cropped      : {cropped.shape[1]}x{cropped.shape[0]}")
print(f"Edge pixels  : {cv2.countNonZero(edges)} ({edge_pct:.1f}% of image)")

# ---------------- SAVE THE PROCESSED IMAGES ----------------
five = [("1. Grayscale", gray), ("2. Resized", resized), ("3. Cropped", cropped),
        ("4. Gaussian Blur", blurred), ("5. Canny Edges", edges)]
save("0_original.png", img)
for title, im in five:
    save(title.replace(". ", "_").replace(" ", "_").lower() + ".png", im)


# ---------------- EXPERIMENTS (for the report) ----------------
# Compare 3 blur kernels and 3 Canny threshold pairs; note what changes in each
g5 = cv2.GaussianBlur(gray, (5, 5), 0)
row1 = [tile(cv2.GaussianBlur(img, k, 0), f"Blur {k}") for k in [(5, 5), (9, 9), (15, 15)]]
row2 = []
for lo, hi in [(30, 100), (50, 150), (100, 200)]:
    e = cv2.Canny(g5, lo, hi)
    print(f"Canny {lo}/{hi}: {100 * cv2.countNonZero(e) / e.size:.1f}% edge pixels")
    row2.append(tile(e, f"Canny {lo}/{hi}"))
save("experiments.png", np.vstack([np.hstack(row1), np.hstack(row2)]))


# ---------------- DISPLAY 5 IMAGES IN ONE SCREEN ----------------
# Show the 5 processed images together in ONE window (3 x 2 grid)
tiles = [tile(im, t) for t, im in five]
tiles.append(tile(img, "Original (reference)") if SHOW_ORIGINAL_TOO
             else np.zeros((300, 400, 3), np.uint8))               # 6th slot: original, or blank
grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])     # 3 columns x 2 rows
save("all_5_images_one_screen.png", grid)
try:
    cv2.imshow("5 Processed Images - Grayscale | Resized | Cropped | Blur | Edges", grid)
    print("\nOne window open. Click on it and press any key to continue.")
    cv2.waitKey(0)                 # wait until a key is pressed in the image window
    cv2.destroyAllWindows()
except cv2.error:
    print("(No display available - the grid image is saved in the outputs folder.)")

# ============== INTELLIGENT ROBOT IMAGE ANALYZER ================
print("\n" + "=" * 60)
print("PART B - INTELLIGENT ROBOT IMAGE ANALYZER")
print("=" * 60)

# ---------------- STEP 1 AND 2: PREPROCESS AND EDGES ----------------
small = cv2.resize(img, (640, int(h * 640 / w)), interpolation=cv2.INTER_AREA)   # standard 640 px width
small_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
small_edges = cv2.Canny(cv2.GaussianBlur(small_gray, (5, 5), 0), CANNY_LOW, CANNY_HIGH)
H, W = small_edges.shape


# ---------------- STEP 3: OBJECT DETECTION (CONTOURS) ----------------
# Objects: contours of the edge map
closed = cv2.morphologyEx(small_edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=2)  # joins gaps in outlines
contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
objects = [k for k in contours if 800 < cv2.contourArea(k) < 0.2 * W * H]   # ignore specks and giant blobs


# ---------------- STEP 4: COLOUR DETECTION (HSV) ----------------
# HSV separates colour (hue) from brightness, so it is more reliable than BGR
hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
ranges = {
    "red": [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (180, 255, 255))],   # red wraps around hue 0/180
    "green": [((40, 70, 70), (80, 255, 255))],
    "blue": [((100, 120, 70), (130, 255, 255))],
    "yellow": [((20, 100, 100), (35, 255, 255))],
}
colours = {}
for cname, rs in ranges.items():
    m = np.zeros((H, W), np.uint8)
    for lo, hi in rs:
        m |= cv2.inRange(hsv, np.array(lo), np.array(hi))     # white where the pixel is inside the colour range
    colours[cname] = round(100 * cv2.countNonZero(m) / (W * H), 1)   # % of the image with this colour


# ---------------- STEP 5: FACE DETECTION (HAAR CASCADE) ----------------
# Faces (Haar cascade that ships with OpenCV)
face_model = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
faces = [] if face_model.empty() else face_model.detectMultiScale(small_gray, 1.1, 5, minSize=(40, 40))


# ---------------- STEP 6: NAVIGATION DECISION ----------------
# Look only at the bottom part (the ground), split into left / centre / right,
# and measure how many pixels are edges (more edges = more likely an obstacle)
y0, third = int(H * ROI_TOP), W // 3
roi = small_edges[y0:, :]
zones = {"left": roi[:, :third], "centre": roi[:, third:2 * third], "right": roi[:, 2 * third:]}
density = {z: 100 * cv2.countNonZero(a) / a.size for z, a in zones.items()}


if density["centre"] < OBSTACLE_THRESHOLD:
    decision = "GO FORWARD"
elif density["left"] < density["right"] and density["left"] < OBSTACLE_THRESHOLD:
    decision = "TURN LEFT"
elif density["right"] < OBSTACLE_THRESHOLD:
    decision = "TURN RIGHT"
else:
    decision = "STOP"


# ---------------- STEP 7: DRAW THE RESULT ----------------
# Draw the result: free zones green, blocked zones red
overlay = small.copy()
for i, z in enumerate(["left", "centre", "right"]):
    col = (0, 0, 255) if density[z] >= OBSTACLE_THRESHOLD else (0, 200, 0)   # red = blocked, green = free
    cv2.rectangle(overlay, (i * third, y0), ((i + 1) * third if i < 2 else W, H), col, -1)
annotated = cv2.addWeighted(overlay, 0.25, small, 0.75, 0)         # semi-transparent zone colours
for k in objects:
    x, y, bw, bh = cv2.boundingRect(k)
    cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
    cv2.putText(annotated, shape_name(k), (x, max(y - 5, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
for (x, y, fw, fh) in faces:
    cv2.rectangle(annotated, (x, y), (x + fw, y + fh), (255, 0, 0), 2)
banner = (0, 255, 0) if decision == "GO FORWARD" else (0, 0, 255) if decision == "STOP" else (0, 165, 255)
cv2.rectangle(annotated, (0, 0), (W, 32), (0, 0, 0), -1)
cv2.putText(annotated, f"Decision: {decision}", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.8, banner, 2)


# ---------------- PRINT RESULTS ----------------
dens_r = {z: round(v, 1) for z, v in density.items()}
print(f"Objects detected   : {len(objects)}")
print(f"Faces detected     : {len(faces)}")
print(f"Colour coverage %  : {colours}")
print(f"Edge density %     : {dens_r}")
print(f"Obstacle threshold : {OBSTACLE_THRESHOLD}%")
print(f"ROBOT DECISION     : {decision}")


# ===================== SAVE RESULTS AND REPORT =====================
comparison = np.hstack([small, cv2.cvtColor(small_edges, cv2.COLOR_GRAY2BGR), annotated])   # original | edges | annotated
save("robot_edges.png", small_edges)
save("robot_annotated.png", annotated)
save("robot_comparison.png", comparison)


with open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8") as f:
    f.write(f"Image: {os.path.basename(IMAGE_PATH)} ({w}x{h}, {c} channels)\n"
            f"Edge pixels: {edge_pct:.1f}%\nObjects: {len(objects)}\nFaces: {len(faces)}\n"
            f"Colours %: {colours}\nZone edge density %: {dens_r}\nDecision: {decision}\n")


# ===================== SHOW ROBOT ANALYZER WINDOW =====================
try:
    cv2.imshow("Robot Analyzer: original | edges | annotated", fit(comparison, 1300, 420))
    print("\nRobot window open. Click on it and press any key to finish.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
except cv2.error:
    pass

print("Done. Saved files:", sorted(os.listdir(OUT)))