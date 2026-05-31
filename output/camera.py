import cv2
from preprocessing.pipeline import preprocess_image_from_frame
from detection.blob_detector import detect_braille_dots
from detection.grid_analyzer import analyze_grid
from braille_map.decoder import decode_braille
from output.tts_engine import speak_text

def open_camera():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[camera] Cannot open camera.")
        return

    print("[camera] Press SPACE to scan | Q to quit")
    last_text = ""

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.putText(frame, "SPACE = scan | Q = quit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)

        if last_text:
            cv2.putText(frame, f"Last: {last_text}",
                        (10, 65), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 200, 255), 2)

        cv2.imshow("BrailleVision", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord(' '):
            processed = preprocess_image_from_frame(frame)
            keypoints = detect_braille_dots(processed)
            cells = analyze_grid(keypoints)
            text = decode_braille(cells)
            print(f"[camera] Scanned: {text}")
            last_text = text
            speak_text(text)

    cap.release()
    cv2.destroyAllWindows()