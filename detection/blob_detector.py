import cv2
import numpy as np

def detect_braille_dots(image):
    h, w = image.shape[:2]
    
    # for tiny digital images, upscale instead of downscale
    if w < 400:
        scale = 800 / w
        image = cv2.resize(image, (int(w * scale), int(h * scale)), 
                          interpolation=cv2.INTER_CUBIC)
        print(f"[blob_detector] Upscaled to {image.shape[1]}x{image.shape[0]}")
    elif w > 1000:
        scale = 1000 / w
        image = cv2.resize(image, (int(w * scale), int(h * scale)))
        print(f"[blob_detector] Downscaled to {image.shape[1]}x{image.shape[0]}")

    inverted = cv2.bitwise_not(image)

    params = cv2.SimpleBlobDetector_Params()

    params.filterByArea = True
    params.minArea = 10       # much smaller for digital images
    params.maxArea = 2000

    params.filterByCircularity = True
    params.minCircularity = 0.2

    params.filterByConvexity = False
    params.filterByInertia = False

    detector = cv2.SimpleBlobDetector_create(params)
    keypoints = detector.detect(inverted)

    print(f"[blob_detector] Dots found: {len(keypoints)}")
    return keypoints