import numpy as np

def extract_cells(image, keypoints, cell_size=None):
    """
    Given the preprocessed image and detected keypoints,
    returns a list of (x, y, cell_image) tuples — one per Braille cell.
    Used for visual debugging: draw each detected cell on screen.
    """
    if not keypoints:
        return []

    points = np.array([[kp.pt[0], kp.pt[1]] for kp in keypoints])

    if cell_size is None:
        sizes = [kp.size for kp in keypoints]
        cell_size = int(np.median(sizes) * 4) if sizes else 30

    cells = []
    for kp in keypoints:
        x, y = int(kp.pt[0]), int(kp.pt[1])
        half = cell_size // 2
        x1 = max(0, x - half)
        y1 = max(0, y - half)
        x2 = min(image.shape[1], x + half)
        y2 = min(image.shape[0], y + half)
        cell_crop = image[y1:y2, x1:x2]
        cells.append((x, y, cell_crop))

    return cells