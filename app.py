import os
from preprocessing.pipeline import preprocess_image
from detection.blob_detector import detect_braille_dots
from detection.grid_analyzer import analyze_grid
from braille_map.decoder import decode_braille
from output.tts_engine import speak_text

IMAGE_PATH = "sample_images/braille_hello.jpg"

def main():
    if not os.path.exists(IMAGE_PATH):
        print(f"[app] Error: Image not found at '{IMAGE_PATH}'")
        return

    print("[app] Starting BrailleVision pipeline...")

    processed = preprocess_image(IMAGE_PATH)
    if processed is None:
        print("[app] Error: Preprocessing failed.")
        return

    keypoints = detect_braille_dots(processed)
    if not keypoints:
        print("[app] Warning: No dots detected. Check image quality.")
        return

    cells = analyze_grid(keypoints)
    if not cells:
        print("[app] Warning: Could not build character grid.")
        return

    text = decode_braille(cells)
    print(f"\n===========================")
    print(f"  Decoded Text: {text}")
    print(f"===========================\n")

    speak_text(text)

if __name__ == "__main__":
    main()