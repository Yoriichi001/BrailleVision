import cv2
from preprocessing.grayscale import convert_to_grayscale
from preprocessing.threshold import apply_threshold
from preprocessing.morph import apply_morphology
from preprocessing.perspective import correct_perspective

def preprocess_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print(f"[pipeline] Failed to load image: {image_path}")
        return None
    return _run_pipeline(image)

def preprocess_image_from_frame(frame):
    return _run_pipeline(frame)

def _run_pipeline(image):
    corrected  = correct_perspective(image)
    gray       = convert_to_grayscale(corrected)
    thresholded = apply_threshold(gray)
    morphed    = apply_morphology(thresholded)
    return morphed