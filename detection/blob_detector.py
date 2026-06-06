import cv2
import numpy as np

def detect_braille_dots(image):
    h, w = image.shape[:2]

    if w < 400:
        scale = 800 / w
        image = cv2.resize(image, (int(w * scale), int(h * scale)),
                          interpolation=cv2.INTER_CUBIC)
        print(f"[blob_detector] Upscaled to {image.shape[1]}x{image.shape[0]}")
    elif w > 1000:
        scale = 1000 / w
        image = cv2.resize(image, (int(w * scale), int(h * scale)))
        print(f"[blob_detector] Downscaled to {image.shape[1]}x{image.shape[0]}")

    # auto detect whether to invert
    # if image is mostly dark (after threshold) — dots are white, need inversion
    # if image is mostly light — dots are dark, no inversion needed
    mean = np.mean(image)
    if mean < 127:
        # mostly dark background — white dots — invert so dots become dark
        detect_image = cv2.bitwise_not(image)
        print("[blob_detector] Inverting for light dots")
    else:
        # mostly light background — dark dots — detect directly
        detect_image = image
        print("[blob_detector] No inversion for dark dots")

    params = cv2.SimpleBlobDetector_Params()

    params.filterByArea = True
    params.minArea = 50
    params.maxArea = 2000

    params.filterByCircularity = True
    params.minCircularity = 0.3

    params.filterByConvexity = True
    params.minConvexity = 0.6

    params.filterByInertia = False

    detector = cv2.SimpleBlobDetector_create(params)
    keypoints = detector.detect(detect_image)

    print(f"[blob_detector] Dots found: {len(keypoints)}")
    return keypoints