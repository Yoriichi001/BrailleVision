import numpy as np
from scipy.spatial import cKDTree

def analyze_grid(keypoints):
    if not keypoints:
        print("[grid_analyzer] No keypoints received.")
        return []

    points = np.array([[kp.pt[0], kp.pt[1]] for kp in keypoints])

    # estimate spacing
    tree = cKDTree(points)
    dists, _ = tree.query(points, k=2)
    median_spacing = np.median(dists[:, 1])
    print(f"[grid_analyzer] Estimated dot spacing: {median_spacing:.1f}px")

    # Braille cell dimensions based on standard proportions
    col_spacing = median_spacing * 1.0    # was 0.55
    row_spacing = median_spacing * 0.85
    cell_width  = median_spacing * 2.75   # was 1.6
    row_tol      = row_spacing   * 0.45
    col_tol      = col_spacing   * 0.6

    # split into braille lines by large Y gaps
    y_sorted = np.sort(points[:, 1])
    y_diffs  = np.diff(y_sorted)
    line_threshold = median_spacing * 1.8

    splits = [0]
    for i, d in enumerate(y_diffs):
        if d > line_threshold:
            splits.append(i + 1)
    splits.append(len(y_sorted))

    braille_lines = []
    for i in range(len(splits) - 1):
        y_range = y_sorted[splits[i]:splits[i+1]]
        if len(y_range) < 1:
            continue
        mask = (points[:, 1] >= y_range[0] - 5) & (points[:, 1] <= y_range[-1] + 5)
        braille_lines.append(points[mask])

    print(f"[grid_analyzer] Braille lines detected: {len(braille_lines)}")

    all_cells = []

    for line_points in braille_lines:
        if len(line_points) < 2:
            continue

        # find 3 row centers by clustering Y
        y_vals = sorted(line_points[:, 1])
        row_clusters = [[y_vals[0]]]
        for y in y_vals[1:]:
            if y - row_clusters[-1][-1] > row_spacing * 0.6:
                row_clusters.append([])
            row_clusters[-1].append(y)

        # merge too-close clusters
        merged = [row_clusters[0]]
        for rc in row_clusters[1:]:
            if abs(np.mean(rc) - np.mean(merged[-1])) < row_spacing * 0.5:
                merged[-1].extend(rc)
            else:
                merged.append(rc)
        row_centers = [np.mean(r) for r in merged[:3]]
        print(f"[grid_analyzer] Dot rows found: {len(row_centers)}")

        # fixed grid: start at leftmost dot, step by cell_width
        x_min = line_points[:, 0].min()
        x_max = line_points[:, 0].max()

        char_x = x_min
        char_count = 0

        while char_x <= x_max + cell_width * 0.5:
            x_left  = char_x
            x_right = char_x + col_spacing

            cell = []
            for row_center in row_centers:
                left_hit = any(
                    abs(p[0] - x_left)    < col_tol and
                    abs(p[1] - row_center) < row_tol
                    for p in line_points
                )
                right_hit = any(
                    abs(p[0] - x_right)   < col_tol and
                    abs(p[1] - row_center) < row_tol
                    for p in line_points
                )
                cell.append(1 if left_hit else 0)
                cell.append(1 if right_hit else 0)

            while len(cell) < 6:
                cell.extend([0, 0])

            # only keep non-empty cells
            if any(cell):
                # fix bit order [tl,tr,ml,mr,bl,br] → [tl,ml,bl,tr,mr,br]
                cell = [cell[0], cell[2], cell[4], cell[1], cell[3], cell[5]]
                all_cells.append(cell[:6])
                char_count += 1

            char_x += cell_width

    print(f"[grid_analyzer] Cells extracted: {len(all_cells)}")
    return all_cells