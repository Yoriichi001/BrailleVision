print("step1")
from preprocessing.pipeline import preprocess_image
from detection.blob_detector import detect_braille_dots
from detection.grid_analyzer import analyze_grid
from braille_map.lookup_table import BRAILLE_MAP
import numpy as np
print("step2")
img = preprocess_image("sample_images/braille_hello.jpg")
print("step3")
keypoints = detect_braille_dots(img)

print("step4")
print("=== DOT COORDINATES ===")
pts = sorted([(round(kp.pt[0],1), round(kp.pt[1],1)) for kp in keypoints])
for p in pts:
    print(f"  x={p[0]}  y={p[1]}")

cells = analyze_grid(keypoints)
print("Cells:", len(cells))
for i, cell in enumerate(cells):
    p = "".join(map(str, cell))
    c = BRAILLE_MAP.get(p, "?")
    print("Cell", i+1, ":", p, "->", c)
