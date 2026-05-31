import cv2
import numpy as np

def apply_threshold(gray):
    std_dev = np.std(gray)
    print(f"[threshold] Image contrast std_dev: {std_dev:.1f}")

    if std_dev > 20:  # lowered from 60 — digital images have std ~30
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        return thresh
    else:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
        return cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            15, 4
        )