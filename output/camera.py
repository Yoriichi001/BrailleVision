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
    print("[camera] IMPORTANT: Click on the camera window first before pressing keys")
    last_text = ""

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]

        # define scanning zone — center 60% of frame
        x1 = int(w * 0.2)
        x2 = int(w * 0.8)
        y1 = int(h * 0.2)
        y2 = int(h * 0.8)

        display = frame.copy()

        # draw green rectangle showing scan zone
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(display, "Place Braille inside box",
                    (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)
        cv2.putText(display, "SPACE=scan  Q=quit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)

        if last_text:
            cv2.putText(display, f"Result: {last_text}",
                        (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 200, 255), 2)

        cv2.imshow("BrailleVision — Click here first!", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == ord('Q'):
            print("[camera] Quitting...")
            break
        elif key == 32:
            print("[camera] Scanning frame...")

            # crop to scan zone only
            roi = frame[y1:y2, x1:x2]

            processed = preprocess_image_from_frame(roi)
            keypoints = detect_braille_dots(processed)

            if not keypoints:
                print("[camera] No dots detected in frame.")
                last_text = "No dots found"
            else:
                cells = analyze_grid(keypoints)
                text = decode_braille(cells)
                print(f"[camera] Scanned: {text}")
                last_text = text
                speak_text(text)

    cap.release()
    cv2.destroyAllWindows()
