# -*- coding: utf-8 -*-
"""
Demo Ridge - Task 7
Render a ridge from depth 0mm to 100mm and 100mm to 0mm using projector dots.

Step 1: Validate points by comparing depth transition vectors with neighbors
Step 2: Render the ridge animation
"""

import numpy as np
import cv2
import os
import argparse
from screeninfo import get_monitors

# Constants
LCD_WINDOW_WIDTH = 765
LCD_WINDOW_HEIGHT = 640
GAUSSIAN_SIGMA = 1.5

# Display centers for img1-img4
IM_CENTERS = [(885, 385), (885, 1235), (1745, 385), (1745, 1235)]

# Depth levels (in mm, corresponding to file suffixes)
DEPTH_LEVELS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]


def load_camera_dots(csv_path):
    """Load camera dot positions from CSV file."""
    dots = []
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split(',')
                if len(parts) >= 2:
                    try:
                        x = float(parts[0])
                        y = float(parts[1])
                        dots.append((x, y))
                    except ValueError:
                        dots.append((0.0, 0.0))
    return dots


def load_projector_dots(csv_path):
    """Load projector dot positions from CSV file."""
    dots = []
    with open(csv_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split(',')
                if len(parts) >= 2:
                    x = float(parts[0])
                    y = float(parts[1])
                    dots.append((x, y))
    return dots


def load_roi_mask(mask_path):
    """Load ROI mask image."""
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"Warning: Could not load ROI mask from {mask_path}")
        return None
    return mask


def is_point_in_roi(x, y, roi_mask, margin=20):
    """Check if a point is within ROI."""
    if roi_mask is None:
        return True
    h, w = roi_mask.shape
    if not (0 <= x < w and 0 <= y < h):
        return False
    return roi_mask[int(y), int(x)] > 128


def find_k_nearest_neighbors(idx, cam_coords, valid_mask, k=5):
    """Find k nearest valid neighbors for a point in camera space."""
    valid_indices = np.where(valid_mask)[0]
    if len(valid_indices) < k:
        return valid_indices

    coord = cam_coords[idx]
    dists = np.linalg.norm(cam_coords[valid_indices] - coord, axis=1)
    nn_indices = np.argsort(dists)[:k]
    return valid_indices[nn_indices]


def compute_depth_transition_vectors(proj_coords_all_depths, num_points):
    """
    Compute projector coordinate difference vectors between adjacent depths.
    Returns: list of arrays, each array is (num_points, 2) for vectors at that depth transition
    """
    transition_vectors = []
    for d_idx in range(len(DEPTH_LEVELS) - 1):
        vectors = np.zeros((num_points, 2), dtype=np.float64)
        for idx in range(num_points):
            p1 = proj_coords_all_depths[d_idx][idx]
            p2 = proj_coords_all_depths[d_idx + 1][idx]
            if p1[0] >= 0 and p2[0] >= 0:
                vectors[idx] = p2 - p1
            else:
                vectors[idx] = [np.nan, np.nan]
        transition_vectors.append(vectors)
    return transition_vectors


def validate_point_by_neighbors(idx, d_idx, transition_vectors, cam_coords,
                                 valid_mask_for_depth, k=5, threshold=3.0):
    """
    Validate a point's depth transition vector by comparing with k nearest neighbors.

    Returns: (is_valid, error_info)
    """
    vec = transition_vectors[d_idx][idx]
    if np.isnan(vec[0]):
        return False, {'type': 'missing', 'depth_idx': d_idx}

    # Find k nearest neighbors that have valid vectors at this depth
    neighbors = find_k_nearest_neighbors(idx, cam_coords, valid_mask_for_depth, k)

    if len(neighbors) < 3:
        return True, None  # Not enough neighbors, assume valid

    # Get neighbor vectors
    neighbor_vecs = []
    for n_idx in neighbors:
        n_vec = transition_vectors[d_idx][n_idx]
        if not np.isnan(n_vec[0]):
            neighbor_vecs.append(n_vec)

    if len(neighbor_vecs) < 3:
        return True, None  # Not enough valid neighbor vectors

    neighbor_vecs = np.array(neighbor_vecs)

    # Calculate mean and std of neighbor vectors
    mean_vec = np.mean(neighbor_vecs, axis=0)
    std_vec = np.std(neighbor_vecs, axis=0)
    std_magnitude = np.linalg.norm(std_vec)

    # Calculate difference from mean
    diff = vec - mean_vec
    diff_magnitude = np.linalg.norm(diff)

    # Check if significantly different (using z-score like threshold)
    if std_magnitude > 0.1:
        z_score = diff_magnitude / std_magnitude
        if z_score > threshold:
            return False, {
                'type': 'outlier',
                'depth_idx': d_idx,
                'vec': vec,
                'mean_vec': mean_vec,
                'z_score': z_score,
                'diff': diff
            }

    return True, None


def predict_position_from_neighbors(idx, cam_coords, proj_coords, valid_mask):
    """
    Predict projector position for a point using 3 nearest valid neighbors.
    """
    valid_indices = np.where(valid_mask)[0]
    if len(valid_indices) < 3:
        return None

    coord = cam_coords[idx]
    dists = np.linalg.norm(cam_coords[valid_indices] - coord, axis=1)
    nn_indices = np.argsort(dists)[:3]
    neighbors = valid_indices[nn_indices]

    neighbor_proj = proj_coords[neighbors]
    neighbor_cam = cam_coords[neighbors]

    # Interpolation using affine transformation
    vector_cam_a = neighbor_cam[0] - neighbor_cam[1]
    vector_cam_b = neighbor_cam[0] - neighbor_cam[2]
    vector_proj_a = neighbor_proj[0] - neighbor_proj[1]
    vector_proj_b = neighbor_proj[0] - neighbor_proj[2]

    vector_cam_o = coord - neighbor_cam[0]

    A = np.stack([vector_cam_a, vector_cam_b], axis=1)

    try:
        coeffs = np.linalg.lstsq(A, vector_cam_o, rcond=None)[0]
        vector_proj_o = coeffs[0] * vector_proj_a + coeffs[1] * vector_proj_b

        # Clamp large vectors
        if np.linalg.norm(vector_proj_o) > 50:
            vector_proj_o = vector_proj_o / np.linalg.norm(vector_proj_o) * 10

        return neighbor_proj[0] + vector_proj_o
    except:
        return np.mean(neighbor_proj, axis=0)


def render_gaussian_point(img, center_x, center_y, sigma=1.0, intensity=255):
    """Render a Gaussian subpixel point on the image."""
    h, w = img.shape[:2]
    cx_int = int(round(center_x))
    cy_int = int(round(center_y))

    for i in range(-2, 3):
        for j in range(-2, 3):
            px = cx_int + j
            py = cy_int + i

            if 0 <= px < w and 0 <= py < h:
                dist_x = px - center_x
                dist_y = py - center_y
                dist_sq = dist_x ** 2 + dist_y ** 2
                weight = np.exp(-dist_sq / (2 * sigma ** 2))
                pixel_value = int(intensity * weight)
                img[py, px] = max(img[py, px], pixel_value)


def monochrome_to_rgb(image):
    """Convert monochrome display image (height*3) to RGB format for display."""
    h, w = image.shape
    result = np.empty((h // 3, w, 3), dtype=np.uint8)
    result[:, :, 0] = image[::3, :]
    result[:, :, 1] = image[1::3, :]
    result[:, :, 2] = image[2::3, :]
    return result


class DisplayManager:
    """Manages projector display."""
    def __init__(self, monitor):
        self.monitor = monitor
        self.display_width = monitor.width
        self.display_height = monitor.height
        self.mono_height = self.display_height * 3
        self.lcd_image = np.zeros((LCD_WINDOW_HEIGHT, LCD_WINDOW_WIDTH), dtype=np.uint8)

        cv2.namedWindow("Projector", cv2.WINDOW_NORMAL)
        cv2.moveWindow("Projector", monitor.x, monitor.y)
        cv2.setWindowProperty("Projector", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def display_lcd_image(self, lcd_image, selected_img=0):
        """Display LCD image on projector with 90 degree clockwise rotation."""
        mono_display = np.zeros((self.mono_height, self.display_width), dtype=np.uint8)
        rotated = cv2.rotate(lcd_image, cv2.ROTATE_90_CLOCKWISE)
        h, w = rotated.shape

        center_x, center_y = IM_CENTERS[selected_img]
        pos_x = center_x - w // 2
        pos_y = center_y - h // 2

        if 0 <= pos_x and pos_x + w <= self.display_width and 0 <= pos_y and pos_y + h <= self.mono_height:
            mono_display[pos_y:pos_y + h, pos_x:pos_x + w] = rotated
        else:
            src_x1 = max(0, -pos_x)
            src_y1 = max(0, -pos_y)
            src_x2 = min(w, self.display_width - pos_x)
            src_y2 = min(h, self.mono_height - pos_y)

            dst_x1 = max(0, pos_x)
            dst_y1 = max(0, pos_y)
            dst_x2 = min(self.display_width, pos_x + w)
            dst_y2 = min(self.mono_height, pos_y + h)

            if dst_x2 > dst_x1 and dst_y2 > dst_y1:
                mono_display[dst_y1:dst_y2, dst_x1:dst_x2] = rotated[src_y1:src_y2, src_x1:src_x2]

        display_image = monochrome_to_rgb(mono_display)
        cv2.imshow("Projector", display_image)
        cv2.waitKey(1)

    def display_image(self, img, selected_img=0):
        """Display a pre-rendered image."""
        self.lcd_image = img.copy()
        self.display_lcd_image(self.lcd_image, selected_img)


def visualize_validation_results(cam_coords, invalid_info_by_depth, roi_mask, output_dir, in_roi):
    """Visualize validation results."""
    print("\n--- Visualizing Validation Results ---")

    # Create camera space visualization
    h, w = roi_mask.shape if roi_mask is not None else (2048, 2448)
    cam_vis = np.zeros((h, w, 3), dtype=np.uint8)

    # Draw ROI boundary
    if roi_mask is not None:
        contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(cam_vis, contours, -1, (50, 50, 50), 2)

    # Color by depth transition
    colors_by_depth = [
        (255, 0, 0),    # 0-10: Blue
        (255, 128, 0),  # 10-20
        (255, 255, 0),  # 20-30: Cyan
        (128, 255, 0),  # 30-40
        (0, 255, 0),    # 40-50: Green
        (0, 255, 128),  # 50-60
        (0, 255, 255),  # 60-70: Yellow
        (0, 128, 255),  # 70-80
        (0, 0, 255),    # 80-90: Red
        (128, 0, 255),  # 90-100: Purple
    ]

    # Statistics
    error_by_depth = {i: {'outlier': 0, 'missing': 0} for i in range(len(DEPTH_LEVELS) - 1)}
    z_scores = []

    for d_idx, invalid_dict in enumerate(invalid_info_by_depth):
        for idx, info in invalid_dict.items():
            cx, cy = cam_coords[idx]
            color = colors_by_depth[d_idx % len(colors_by_depth)]
            cv2.circle(cam_vis, (int(cx), int(cy)), 3, color, -1)

            error_by_depth[d_idx][info['type']] += 1
            if info['type'] == 'outlier' and 'z_score' in info:
                z_scores.append(info['z_score'])

    # Print statistics
    print("\nError Statistics by Depth Transition:")
    total_outliers = 0
    total_missing = 0
    for d_idx in range(len(DEPTH_LEVELS) - 1):
        d1, d2 = DEPTH_LEVELS[d_idx], DEPTH_LEVELS[d_idx + 1]
        outliers = error_by_depth[d_idx]['outlier']
        missing = error_by_depth[d_idx]['missing']
        total_outliers += outliers
        total_missing += missing
        if outliers > 0 or missing > 0:
            print(f"  {d1:3d}mm -> {d2:3d}mm: {outliers} outliers, {missing} missing")

    print(f"\nTotal: {total_outliers} outliers, {total_missing} missing")

    if len(z_scores) > 0:
        print(f"\nZ-score statistics for outliers:")
        print(f"  Mean: {np.mean(z_scores):.2f}")
        print(f"  Max: {np.max(z_scores):.2f}")
        print(f"  Min: {np.min(z_scores):.2f}")

    # Add legend
    legend_y = 50
    for i, (d1, d2) in enumerate(zip(DEPTH_LEVELS[:-1], DEPTH_LEVELS[1:])):
        color = colors_by_depth[i % len(colors_by_depth)]
        total = error_by_depth[i]['outlier'] + error_by_depth[i]['missing']
        cv2.rectangle(cam_vis, (20, legend_y + i * 25), (40, legend_y + i * 25 + 20), color, -1)
        cv2.putText(cam_vis, f"{d1}-{d2}mm: {total}",
                   (50, legend_y + i * 25 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cam_vis_path = os.path.join(output_dir, "invalid_points_camera.png")
    cv2.imwrite(cam_vis_path, cam_vis)
    print(f"\nSaved camera visualization: {cam_vis_path}")

    # Z-score histogram
    if len(z_scores) > 0:
        hist_img = np.zeros((400, 600, 3), dtype=np.uint8)
        bins = np.arange(3, 15, 0.5)
        hist, _ = np.histogram(z_scores, bins=bins)
        max_count = max(hist) if max(hist) > 0 else 1

        bar_width = 20
        for i, count in enumerate(hist):
            bar_height = int(count / max_count * 300)
            x1 = 50 + i * bar_width
            x2 = x1 + bar_width - 2
            y1 = 350 - bar_height
            y2 = 350
            cv2.rectangle(hist_img, (x1, y1), (x2, y2), (0, 255, 0), -1)

        cv2.putText(hist_img, "Z-score Distribution of Outliers", (150, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(hist_img, f"Total: {len(z_scores)}, Mean: {np.mean(z_scores):.2f}",
                   (150, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        hist_path = os.path.join(output_dir, "zscore_histogram.png")
        cv2.imwrite(hist_path, hist_img)
        print(f"Saved z-score histogram: {hist_path}")

    return {'total_outliers': total_outliers, 'total_missing': total_missing}


def main():
    parser = argparse.ArgumentParser("Demo Ridge - Render depth ridge on projector")
    parser.add_argument('--cam_dots', type=str, default="point_info/01_remap_depth000.csv",
                        help="Camera dots CSV (base depth 0)")
    parser.add_argument('--proj_dir', type=str, default="output_projector_points",
                        help="Directory containing projector dots CSVs")
    parser.add_argument('--roi', type=str, default="configs/roi_mask.png",
                        help="ROI mask PNG file")
    parser.add_argument('--outdir', type=str, default="debug/demo_ridge",
                        help="Output directory for intermediate results")
    parser.add_argument('--selected_img', type=int, default=0, choices=[0, 1, 2, 3],
                        help="Selected image position (0=img1, 1=img2, etc.)")
    parser.add_argument('--threshold', type=float, default=3.0,
                        help="Z-score threshold for outlier detection")
    args = parser.parse_args()

    base_dir = os.path.dirname(__file__)
    cam_dots_path = os.path.join(base_dir, args.cam_dots)
    proj_dir = os.path.join(base_dir, args.proj_dir)
    roi_path = os.path.join(base_dir, args.roi)
    output_dir = os.path.join(base_dir, args.outdir)
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("Demo Ridge - Task 7")
    print("=" * 60)

    # Load camera dots (depth 0)
    print("\nLoading camera dots...")
    cam_dots = load_camera_dots(cam_dots_path)
    cam_coords = np.array(cam_dots, dtype=np.float64)
    num_points = len(cam_dots)
    print(f"  Loaded {num_points} camera dots")

    # Load ROI mask
    roi_mask = load_roi_mask(roi_path)
    if roi_mask is not None:
        print(f"  Loaded ROI mask: {roi_mask.shape}")

    # Load projector dots for all depths
    print("\nLoading projector dots for all depths...")
    proj_coords_all_depths = []

    for depth in DEPTH_LEVELS:
        depth_str = f"{depth:03d}"
        proj_path = os.path.join(proj_dir, f"01_remap_depth{depth_str}.csv")
        if os.path.exists(proj_path):
            proj_dots = load_projector_dots(proj_path)
            proj_coords_all_depths.append(np.array(proj_dots, dtype=np.float64))
            print(f"  Depth {depth:3d}mm: {len(proj_dots)} points")
        else:
            print(f"  Depth {depth:3d}mm: FILE NOT FOUND - {proj_path}")
            proj_coords_all_depths.append(np.full((num_points, 2), -1.0))

    # ========== STEP 1: Validate points by comparing with neighbors ==========
    print("\n" + "=" * 60)
    print("STEP 1: Validate Points by Neighbor Comparison")
    print("=" * 60)

    # Check which points are in ROI
    in_roi = np.array([is_point_in_roi(x, y, roi_mask) for x, y in cam_dots])
    print(f"\nPoints in ROI: {np.sum(in_roi)}")

    # Compute depth transition vectors
    print("\nComputing depth transition vectors...")
    transition_vectors = compute_depth_transition_vectors(proj_coords_all_depths, num_points)

    # Validate each point at each depth transition
    print(f"\nValidating points (z-score threshold = {args.threshold})...")

    # Track validity per depth transition
    valid_at_depth = []  # List of boolean arrays, one per depth transition
    invalid_info_by_depth = []  # List of dicts, one per depth transition

    for d_idx in range(len(DEPTH_LEVELS) - 1):
        d1, d2 = DEPTH_LEVELS[d_idx], DEPTH_LEVELS[d_idx + 1]

        # Initial valid mask: in ROI and has non-nan vector
        valid_mask = np.zeros(num_points, dtype=bool)
        missing_count = 0
        invalid_info = {}

        for idx in range(num_points):
            if in_roi[idx]:
                vec = transition_vectors[d_idx][idx]
                if not np.isnan(vec[0]):
                    valid_mask[idx] = True
                else:
                    # Track missing points
                    missing_count += 1
                    invalid_info[idx] = {'type': 'missing', 'depth_idx': d_idx}

        # Iteratively validate by comparing with neighbors
        changed = True
        iteration = 0

        while changed and iteration < 3:
            changed = False
            iteration += 1
            new_invalid = []

            for idx in range(num_points):
                if not valid_mask[idx] or not in_roi[idx]:
                    continue

                is_valid, error_info = validate_point_by_neighbors(
                    idx, d_idx, transition_vectors, cam_coords,
                    valid_mask, k=5, threshold=args.threshold
                )

                if not is_valid:
                    new_invalid.append(idx)
                    invalid_info[idx] = error_info

            for idx in new_invalid:
                valid_mask[idx] = False
                changed = True

        valid_at_depth.append(valid_mask)
        invalid_info_by_depth.append(invalid_info)

        valid_count = np.sum(valid_mask & in_roi)
        outlier_count = len([k for k, v in invalid_info.items() if v['type'] == 'outlier'])
        print(f"  {d1:3d}mm -> {d2:3d}mm: {valid_count} valid, {missing_count} missing, {outlier_count} outliers")

    # Overall validity: valid at ALL depth transitions
    overall_valid = np.ones(num_points, dtype=bool)
    for valid_mask in valid_at_depth:
        overall_valid &= valid_mask
    overall_valid &= in_roi

    print(f"\nOverall valid points (valid at all depths): {np.sum(overall_valid)}")
    print(f"Points needing correction: {np.sum(in_roi) - np.sum(overall_valid)}")

    # Visualize results
    visualize_validation_results(cam_coords, invalid_info_by_depth, roi_mask, output_dir, in_roi)

    # Save validity status
    status_path = os.path.join(output_dir, "point_validity.csv")
    with open(status_path, 'w') as f:
        f.write("idx,cam_x,cam_y,in_roi,overall_valid,invalid_depths\n")
        for idx in range(num_points):
            cx, cy = cam_dots[idx]
            invalid_depths = []
            for d_idx, invalid_dict in enumerate(invalid_info_by_depth):
                if idx in invalid_dict:
                    invalid_depths.append(str(DEPTH_LEVELS[d_idx]))
            invalid_str = ";".join(invalid_depths) if invalid_depths else "none"
            f.write(f"{idx},{cx:.2f},{cy:.2f},{int(in_roi[idx])},{int(overall_valid[idx])},{invalid_str}\n")
    print(f"\nSaved validity status to: {status_path}")

    # Correct invalid points using nearest valid neighbors
    print("\nCorrecting invalid points using nearest neighbors...")
    corrected_proj_coords = []

    for d_idx, depth in enumerate(DEPTH_LEVELS):
        corrected = proj_coords_all_depths[d_idx].copy()
        corrected_count = 0

        for idx in range(num_points):
            if not in_roi[idx]:
                continue
            if overall_valid[idx]:
                continue  # Already valid

            # Predict position using valid neighbors
            predicted = predict_position_from_neighbors(
                idx, cam_coords, proj_coords_all_depths[d_idx], overall_valid
            )
            if predicted is not None:
                corrected[idx] = predicted
                corrected_count += 1

        corrected_proj_coords.append(corrected)
        if corrected_count > 0:
            print(f"  Depth {depth:3d}mm: corrected {corrected_count} points")

    # Save corrected coordinates
    for d_idx, depth in enumerate(DEPTH_LEVELS):
        corrected_path = os.path.join(output_dir, f"corrected_depth{depth:03d}.csv")
        np.savetxt(corrected_path, corrected_proj_coords[d_idx], delimiter=',', fmt='%.6f')
    print(f"\nSaved corrected coordinates to: {output_dir}/corrected_depth*.csv")

    # ========== STEP 2: Render the ridge ==========
    print("\n" + "=" * 60)
    print("STEP 2: Render the Ridge (Static Image)")
    print("=" * 60)

    # Find x-range of ROI points
    roi_x_coords = cam_coords[in_roi, 0]
    min_x = np.min(roi_x_coords)
    max_x = np.max(roi_x_coords)
    print(f"\nROI x-range: {min_x:.1f} to {max_x:.1f}")

    # Define 4 depth profiles
    def get_depth_mm(x_ratio, profile_idx):
        if profile_idx == 0:
            # Profile 1: flat 0mm
            return 0
        elif profile_idx == 1:
            # Profile 2: left=0, center=100, right=0 (triangle)
            if x_ratio < 0.5:
                return x_ratio * 2 * 100
            else:
                return (1.0 - x_ratio) * 2 * 100
        elif profile_idx == 2:
            # Profile 3: left=0, center=100, right=100
            if x_ratio < 0.5:
                return x_ratio * 2 * 100
            else:
                return 100
        elif profile_idx == 3:
            # Profile 4: left=0, center=0, right=100
            if x_ratio < 0.5:
                return 0
            else:
                return (x_ratio - 0.5) * 2 * 100
        return 0

    profile_names = [
        "1: Flat 0mm",
        "2: Left(0) -> Center(100) -> Right(0)",
        "3: Left(0) -> Center(100) -> Right(100)",
        "4: Left(0) -> Center(0) -> Right(100)",
        "5: Raw depth 10mm (from CSV)"
    ]

    # Load raw 10mm projector dots for profile 5
    raw_10mm_path = os.path.join(proj_dir, "01_remap_depth000.csv")
    raw_10mm_dots = load_projector_dots(raw_10mm_path) if os.path.exists(raw_10mm_path) else []
    print(f"Loaded {len(raw_10mm_dots)} raw dots from depth 10mm CSV")

    def render_profile(profile_idx):
        lcd_image = np.zeros((LCD_WINDOW_HEIGHT, LCD_WINDOW_WIDTH), dtype=np.uint8)

        if profile_idx == 4:
            # Profile 5: render raw 10mm CSV directly
            for idx, (px, py) in enumerate(raw_10mm_dots):
                if idx < len(in_roi) and not in_roi[idx]:
                    continue
                if px >= 0 and 0 <= px < LCD_WINDOW_WIDTH and 0 <= py < LCD_WINDOW_HEIGHT:
                    render_gaussian_point(lcd_image, px, py, sigma=GAUSSIAN_SIGMA, intensity=255)
        else:
            for idx in range(num_points):
                if not in_roi[idx]:
                    continue

                cx, cy = cam_coords[idx]
                x_ratio = (cx - min_x) / (max_x - min_x) if max_x > min_x else 0.5
                depth_mm = get_depth_mm(x_ratio, profile_idx)

                # Interpolate projector position
                lower_idx = int(depth_mm / 10)
                upper_idx = min(lower_idx + 1, len(DEPTH_LEVELS) - 1)
                lower_idx = min(lower_idx, len(DEPTH_LEVELS) - 1)

                t = (depth_mm - DEPTH_LEVELS[lower_idx]) / 10.0 if upper_idx > lower_idx else 0
                t = np.clip(t, 0, 1)

                p_lower = corrected_proj_coords[lower_idx][idx]
                p_upper = corrected_proj_coords[upper_idx][idx]

                if p_lower[0] >= 0 and p_upper[0] >= 0:
                    px = p_lower[0] * (1 - t) + p_upper[0] * t
                    py = p_lower[1] * (1 - t) + p_upper[1] * t

                    if 0 <= px < LCD_WINDOW_WIDTH and 0 <= py < LCD_WINDOW_HEIGHT:
                        render_gaussian_point(lcd_image, px, py, sigma=GAUSSIAN_SIGMA, intensity=255)
        return lcd_image

    # Setup display
    print("\n--- Setting up Display ---")
    monitors = get_monitors()
    display_id = 1 if len(monitors) > 1 else 0
    for i, m in enumerate(monitors):
        if m.width == 2560 and m.height == 540:
            display_id = i
            break
    monitor = monitors[display_id]
    print(f"Using display {display_id}: {monitor.width}x{monitor.height}")

    display_mgr = DisplayManager(monitor)

    # Create preview window
    cv2.namedWindow("Ridge Preview", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Ridge Preview", 765, 640)

    print("\nRendering 5 profiles...")
    print("Press 'f' for next, 'b' for previous, 'q' to quit")

    current_profile = 0
    while True:
        lcd_image = render_profile(current_profile)

        # Save image
        save_path = os.path.join(output_dir, f"profile_{current_profile + 1}.png")
        cv2.imwrite(save_path, lcd_image)

        # Display on projector
        display_mgr.display_image(lcd_image, args.selected_img)

        # Show preview
        preview = cv2.cvtColor(lcd_image, cv2.COLOR_GRAY2BGR)
        cv2.putText(preview, profile_names[current_profile],
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.imshow("Ridge Preview", preview)

        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('f'):
            current_profile = (current_profile + 1) % 5
        elif key == ord('b'):
            current_profile = (current_profile - 1) % 5

    cv2.destroyAllWindows()
    print(f"\nSaved profile images to: {output_dir}/profile_*.png")
    print("Done!")


if __name__ == "__main__":
    main()
