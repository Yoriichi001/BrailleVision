import os
from preprocessing.pipeline import preprocess_image
from detection.blob_detector import detect_braille_dots
from detection.grid_analyzer import analyze_grid
from braille_map.decoder import decode_braille
from output.tts_engine import speak_text
from output.camera import open_camera

IMAGE_PATH = "sample_images/braille_hello.jpg"
# IMAGE_PATH = "sample_images\\braille_bye.jpg"

def run_image_mode():
    if not os.path.exists(IMAGE_PATH):
        print(f"[app] Error: Image not found at '{IMAGE_PATH}'")
        return

    print("[app] Starting BrailleVision Image Mode...")
    processed = preprocess_image(IMAGE_PATH)
    if processed is None:
        print("[app] Error: Preprocessing failed.")
        return

    keypoints = detect_braille_dots(processed)
    if not keypoints:
        print("[app] Warning: No dots detected.")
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

def main():
    print("\n==== BrailleVision ====")
    print("1 — Image Mode")
    print("2 — Live Camera Mode")
    choice = input("Choose (1 or 2): ").strip()

    if choice == "1":
        run_image_mode()
    elif choice == "2":
        open_camera()
    else:
        print("Invalid choice. Enter 1 or 2.")

if __name__ == "__main__":
    main()