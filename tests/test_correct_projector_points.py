# -- coding: utf-8 --
"""
Test script for Task 6 - Full test with camera capture and missing point correction
Uses Camera and Display classes from src module.
"""

import argparse
import sys
import os
import time
import numpy as np
import cv2

# Add project paths
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.camera import Camera
from src.display import Display
from src.extract_dots import extract_dots

# Constants
CAMERA_WIDTH = 2448
CAMERA_HEIGHT = 2048
LCD_WINDOW_WIDTH = 765
LCD_WINDOW_HEIGHT = 640
DISPLAY_WIDTH = 1224
DISPLAY_HEIGHT = 1024
NUM_PATCHES_X = 64
NUM_PATCHES_Y = 64

# Camera settings
DEFAULT_EXPOSURE = 20000.0
DEFAULT_GAIN = 23.0

# Gaussian kernel parameters
GAUSSIAN_SIGMA = 1.0

# Iteration parameters
MAX_ITERATIONS = 150
CONVERGENCE_THRESHOLD = 0.5

# ROI boundary margin (exclude points within this distance from ROI edge)
ROI_BOUNDARY_MARGIN = 20

# Detection matching threshold - if no detected dot within this distance from target, consider missing
DETECTION_MATCH_THRESHOLD = 20


def erode_roi(roi_mask, boundary_margin=ROI_BOUNDARY_MARGIN):
    """Erode ROI mask to create a margin from the boundary"""
    kernel_size = boundary_margin * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    eroded_mask = cv2.erode(roi_mask, kernel, iterations=1)
    return eroded_mask


def dilate_roi(roi_mask, boundary_margin=20):
    """Dilate ROI mask to allow detections outside ROI by boundary_margin pixels."""
    kernel_size = boundary_margin * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    dilated_mask = cv2.dilate(roi_mask, kernel, iterations=1)
    return dilated_mask


# ============== Detection Functions ==============
def detect_all_points_in_image(image, roi_mask=None, threshold=50, min_area=100, max_area=400,
                                sigma1=1.5, sigma2=4.0, dog_threshold=None):

    centroids, anno, _ = extract_dots(image, min_area=30, max_area=200, k=1.2)
    if roi_mask is not None:
        filtered_centroids = []
        h, w = roi_mask.shape
        for cx, cy in centroids:
            if 0 <= int(round(cy)) < h and 0 <= int(round(cx)) < w:
                if roi_mask[int(round(cy)), int(round(cx))] > 128:
                    filtered_centroids.append((cx, cy))
    else:
        filtered_centroids = centroids
    return filtered_centroids


# ============== Data Loading Functions ==============
def load_projector_dots(csv_path):
    """Load projector dot positions from CSV file"""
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
    print(f"Loaded {len(dots)} projector dots from {csv_path}")
    return dots


def load_origin_dots(csv_path):
    """Load ground truth camera positions from CSV file as float"""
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
    print(f"Loaded {len(dots)} origin dots from {csv_path}")
    return dots


def load_roi_mask(mask_path):
    """Load ROI mask image"""
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"Warning: Could not load ROI mask from {mask_path}")
        return None
    print(f"Loaded ROI mask: {mask.shape}")
    return mask


# ============== Patch and Batch Functions ==============
def get_patch_boundaries(roi_mask, num_x=NUM_PATCHES_X, num_y=NUM_PATCHES_Y):
    """Get patch boundaries from ROI mask."""
    h, w = roi_mask.shape
    valid_points = np.where(roi_mask > 128)
    if len(valid_points[0]) == 0:
        return []

    min_y, max_y = valid_points[0].min(), valid_points[0].max()
    min_x, max_x = valid_points[1].min(), valid_points[1].max()

    roi_width = max_x - min_x
    roi_height = max_y - min_y
    patch_width = roi_width // num_x
    patch_height = roi_height // num_y

    print(f"\nROI bounds: x=[{min_x}, {max_x}], y=[{min_y}, {max_y}]")
    print(f"ROI size: {roi_width}x{roi_height}")
    print(f"Patch size: {patch_width}x{patch_height}")

    patches = []
    for py in range(num_y):
        for px in range(num_x):
            x1 = min_x + px * patch_width
            y1 = min_y + py * patch_height
            x2 = x1 + patch_width
            y2 = y1 + patch_height
            patches.append((x1, y1, x2, y2))

    return patches


def is_point_in_roi_with_margin(ox, oy, roi_mask, margin=ROI_BOUNDARY_MARGIN):
    """Check if a point is within ROI and not too close to the boundary."""
    h, w = roi_mask.shape

    if not (0 <= ox < w and 0 <= oy < h):
        return False

    if roi_mask[int(oy), int(ox)] <= 128:
        return False

    return True


def filter_valid_points(origin_dots, projector_dots, roi_mask):
    """Filter points that are within the valid ROI (with margin) and have valid projector positions."""
    valid_points = []
    h, w = roi_mask.shape

    for i, (ox, oy) in enumerate(origin_dots):
        if not is_point_in_roi_with_margin(ox, oy, roi_mask):
            continue

        if i >= len(projector_dots):
            continue

        px, py = projector_dots[i]
        if px < 0 or py < 0:
            continue

        valid_points.append((i, ox, oy, px, py))

    print(f"Filtered {len(valid_points)} valid points from {len(origin_dots)} total (with {ROI_BOUNDARY_MARGIN}px margin)")
    return valid_points


def get_missing_target_points(origin_dots, projector_dots, roi_mask, corrected_indices):
    """Find target dots in ROI (with margin) that don't have valid projector positions."""
    missing_points = []

    for i, (ox, oy) in enumerate(origin_dots):
        if not is_point_in_roi_with_margin(ox, oy, roi_mask):
            continue

        if i in corrected_indices:
            continue

        if i < len(projector_dots):
            px, py = projector_dots[i]
            if px >= 0 and py >= 0:
                continue

        missing_points.append((i, ox, oy))

    print(f"Found {len(missing_points)} missing target points in ROI (with {ROI_BOUNDARY_MARGIN}px margin)")
    return missing_points


def assign_points_to_patches(valid_points, patches):
    """Assign each valid point to a patch based on its origin position."""
    patch_points = {i: [] for i in range(len(patches))}

    for point in valid_points:
        idx, ox, oy, px, py = point
        for patch_idx, (x1, y1, x2, y2) in enumerate(patches):
            if x1 <= ox < x2 and y1 <= oy < y2:
                patch_points[patch_idx].append(point)
                break

    non_empty = sum(1 for pts in patch_points.values() if len(pts) > 0)
    total_assigned = sum(len(pts) for pts in patch_points.values())
    print(f"Assigned {total_assigned} points to {non_empty} non-empty patches")

    return patch_points


def create_batches(patch_points, num_x=NUM_PATCHES_X, num_y=NUM_PATCHES_Y):
    """Create batches where each batch has points from non-adjacent patches.

    For an N x N grid (N must be even), each batch contains (N/2) * (N/2) points
    from patches that are spaced apart by at least one patch in both X and Y directions.
    """
    if num_x % 2 != 0 or num_y % 2 != 0:
        raise ValueError(f"NUM_PATCHES_X ({num_x}) and NUM_PATCHES_Y ({num_y}) must be even")

    even_patches = []
    odd_patches = []
    odd_even_patches = []
    even_odd_patches = []

    for py in range(num_y):
        for px in range(num_x):
            patch_idx = py * num_x + px
            if px % 2 == 0 and py % 2 == 0:
                even_patches.append(patch_idx)
            elif px % 2 == 1 and py % 2 == 1:
                odd_patches.append(patch_idx)
            elif px % 2 == 1 and py % 2 == 0:
                odd_even_patches.append(patch_idx)
            else:
                even_odd_patches.append(patch_idx)

    max_even = max((len(patch_points.get(idx, [])) for idx in even_patches), default=0)
    max_odd = max((len(patch_points.get(idx, [])) for idx in odd_patches), default=0)
    max_odd_even = max((len(patch_points.get(idx, [])) for idx in odd_even_patches), default=0)
    max_even_odd = max((len(patch_points.get(idx, [])) for idx in even_odd_patches), default=0)

    batches = []

    for point_num in range(max(max_even, max_odd, max_odd_even, max_even_odd)):
        if point_num < max_even:
            batch = []
            for patch_idx in even_patches:
                pts = patch_points.get(patch_idx, [])
                if point_num < len(pts):
                    batch.append(pts[point_num])
            if batch:
                batches.append(batch)

        if point_num < max_odd:
            batch = []
            for patch_idx in odd_patches:
                pts = patch_points.get(patch_idx, [])
                if point_num < len(pts):
                    batch.append(pts[point_num])
            if batch:
                batches.append(batch)

        if point_num < max_odd_even:
            batch = []
            for patch_idx in odd_even_patches:
                pts = patch_points.get(patch_idx, [])
                if point_num < len(pts):
                    batch.append(pts[point_num])
            if batch:
                batches.append(batch)

        if point_num < max_even_odd:
            batch = []
            for patch_idx in even_odd_patches:
                pts = patch_points.get(patch_idx, [])
                if point_num < len(pts):
                    batch.append(pts[point_num])
            if batch:
                batches.append(batch)

    assert sum(len(batch) for batch in batches) == sum(len(pts) for pts in patch_points.values()), \
        "Total points in batches do not match total valid points"
    expected_per_batch = (num_x // 2) * (num_y // 2)
    print(f"Created {len(batches)} batches")
    print(f"  Even-even patches: {len(even_patches)}, Odd-odd patches: {len(odd_patches)}")
    print(f"  Expected points per batch: {expected_per_batch} (ensuring 1-patch margin between points)")

    return batches


def match_detected_to_targets(detected_points, target_positions, threshold=DETECTION_MATCH_THRESHOLD):
    """
    Match detected points to target positions within threshold distance.
    """
    if detected_points is None or len(detected_points) == 0:
        return {}

    det = np.asarray(detected_points, dtype=np.float32)
    pairs = []

    for idx, (tx, ty) in target_positions.items():
        dx = det[:, 0] - tx
        dy = det[:, 1] - ty
        dist = np.sqrt(dx * dx + dy * dy)
        cand = np.where(dist <= threshold)[0]
        for j in cand:
            pairs.append((float(dist[j]), idx, int(j)))

    pairs.sort(key=lambda t: t[0])
    used_idx, used_j = set(), set()
    assignment = {}

    for dist, idx, j in pairs:
        if idx in used_idx or j in used_j:
            continue
        used_idx.add(idx)
        used_j.add(j)
        assignment[idx] = j

    return assignment


def lock_batch(camera, display, batch, proj_positions, target_positions, selected_img=0,
               max_tries=3, sleep_s=0.08, roi_mask_detect=None, min_match_ratio=0.9):
    """
    Render batch and detect/match points to targets within DETECTION_MATCH_THRESHOLD.
    """
    idx_list = [idx for idx, *_ in batch]
    required_matches = int(len(batch) * min_match_ratio)

    best_assignment = {}
    best_frame = None
    best_detected = None

    for attempt in range(max_tries):
        pts = [(proj_positions[idx][0], proj_positions[idx][1]) for idx in idx_list]
        display.render_points(pts, slot=selected_img, sigma=GAUSSIAN_SIGMA)
        time.sleep(sleep_s)

        frame = camera.grab_frame_gray(timeout_ms=300)
        if frame is None:
            continue

        detected = detect_all_points_in_image(frame, roi_mask=roi_mask_detect)
        if len(detected) == 0:
            continue

        batch_targets = {idx: target_positions[idx] for idx in idx_list}
        assignment = match_detected_to_targets(detected, batch_targets, DETECTION_MATCH_THRESHOLD)

        match_ratio = len(assignment) / len(batch) if len(batch) > 0 else 0
        print(f"  [Lock] Attempt {attempt+1}/{max_tries}: Detected {len(detected)}, Matched {len(assignment)}/{len(batch)} ({match_ratio*100:.1f}%)")

        if len(assignment) > len(best_assignment):
            best_assignment = assignment
            best_frame = frame
            best_detected = detected

        if len(assignment) >= required_matches:
            missing_indices = set(idx_list) - set(assignment.keys())
            return frame, detected, assignment, missing_indices

    if len(best_assignment) >= required_matches:
        missing_indices = set(idx_list) - set(best_assignment.keys())
        return best_frame, best_detected, best_assignment, missing_indices

    print(f"  [Lock] FAILED: Best match {len(best_assignment)}/{len(batch)} < {min_match_ratio*100:.0f}% required")
    return None, None, None, None


def compute_batch_jacobians(camera, display, active_indices, proj_positions, last_detected,
                            converged_positions, selected_img=0, probe_step=1.0, lock_radius=20,
                            sleep_s=0.08, roi_mask_detect=None):
    """
    Estimate Jacobian J_i (2x2) for each active point using central differences.
    """
    if len(active_indices) == 0:
        return {}

    def render_with_offset(dx, dy):
        pts = []
        for idx, (px, py) in converged_positions.items():
            pts.append((px, py))
        for idx in active_indices:
            pts.append((proj_positions[idx][0] + dx, proj_positions[idx][1] + dy))
        display.render_points(pts, slot=selected_img, sigma=GAUSSIAN_SIGMA)
        time.sleep(sleep_s)
        return camera.grab_frame_gray(timeout_ms=300)

    # Probe in 4 directions
    frame_px = render_with_offset(probe_step, 0.0)
    if frame_px is None:
        return None
    det_px = detect_all_points_in_image(frame_px, roi_mask=roi_mask_detect)
    asg_px = match_detected_to_targets(det_px, last_detected, lock_radius)

    frame_nx = render_with_offset(-probe_step, 0.0)
    if frame_nx is None:
        return None
    det_nx = detect_all_points_in_image(frame_nx, roi_mask=roi_mask_detect)
    asg_nx = match_detected_to_targets(det_nx, last_detected, lock_radius)

    frame_py = render_with_offset(0.0, probe_step)
    if frame_py is None:
        return None
    det_py = detect_all_points_in_image(frame_py, roi_mask=roi_mask_detect)
    asg_py = match_detected_to_targets(det_py, last_detected, lock_radius)

    frame_ny = render_with_offset(0.0, -probe_step)
    if frame_ny is None:
        return None
    det_ny = detect_all_points_in_image(frame_ny, roi_mask=roi_mask_detect)
    asg_ny = match_detected_to_targets(det_ny, last_detected, lock_radius)

    jac = {}
    for idx in active_indices:
        # dcam/dlcd_x
        if idx in asg_px and idx in asg_nx:
            cx_p, cy_p = det_px[asg_px[idx]][0], det_px[asg_px[idx]][1]
            cx_n, cy_n = det_nx[asg_nx[idx]][0], det_nx[asg_nx[idx]][1]
            dcam_dx = np.array([(cx_p - cx_n) / (2 * probe_step),
                                (cy_p - cy_n) / (2 * probe_step)], dtype=np.float32)
        elif idx in asg_px:
            cx0, cy0 = last_detected[idx]
            cx_p, cy_p = det_px[asg_px[idx]][0], det_px[asg_px[idx]][1]
            dcam_dx = np.array([(cx_p - cx0) / probe_step, (cy_p - cy0) / probe_step], dtype=np.float32)
        elif idx in asg_nx:
            cx0, cy0 = last_detected[idx]
            cx_n, cy_n = det_nx[asg_nx[idx]][0], det_nx[asg_nx[idx]][1]
            dcam_dx = np.array([(cx0 - cx_n) / probe_step, (cy0 - cy_n) / probe_step], dtype=np.float32)
        else:
            dcam_dx = np.array([1.0, 0.0], dtype=np.float32)

        # dcam/dlcd_y
        if idx in asg_py and idx in asg_ny:
            cx_p, cy_p = det_py[asg_py[idx]][0], det_py[asg_py[idx]][1]
            cx_n, cy_n = det_ny[asg_ny[idx]][0], det_ny[asg_ny[idx]][1]
            dcam_dy = np.array([(cx_p - cx_n) / (2 * probe_step),
                                (cy_p - cy_n) / (2 * probe_step)], dtype=np.float32)
        elif idx in asg_py:
            cx0, cy0 = last_detected[idx]
            cx_p, cy_p = det_py[asg_py[idx]][0], det_py[asg_py[idx]][1]
            dcam_dy = np.array([(cx_p - cx0) / probe_step, (cy_p - cy0) / probe_step], dtype=np.float32)
        elif idx in asg_ny:
            cx0, cy0 = last_detected[idx]
            cx_n, cy_n = det_ny[asg_ny[idx]][0], det_ny[asg_ny[idx]][1]
            dcam_dy = np.array([(cx0 - cx_n) / probe_step, (cy0 - cy_n) / probe_step], dtype=np.float32)
        else:
            dcam_dy = np.array([0.0, 1.0], dtype=np.float32)

        jac[idx] = np.column_stack([dcam_dx, dcam_dy])

    print(f"  [Jacobian] computed for {len(jac)} points")
    return jac


def correct_batch_points(camera, display, batch, all_corrected, selected_img=0,
                         roi_mask_detect=None, min_match_ratio=0.9):
    """
    Batch correction using per-point Jacobian + damped Gauss-Newton (LM).
    """
    # ===== Tunables =====
    MAX_ITER = MAX_ITERATIONS
    MAX_STEP = 3.0
    LAMBDA = 8.0
    ALPHA = 0.3
    SLEEP_S = 0.08
    PROBE_STEP = 1.0
    JACOBIAN_RECOMPUTE_INTERVAL = 10
    EARLY_STOP_THRESHOLD = 0.3

    idx_list = [idx for idx, *_ in batch]

    # Init positions
    proj_positions = {}
    target_positions = {}
    last_detected = {}

    for idx, ox, oy, px, py in batch:
        proj_positions[idx] = [float(px), float(py)]
        target_positions[idx] = (float(ox), float(oy))
        last_detected[idx] = (float(ox), float(oy))

    # ---- Initial detection ----
    frame0, det0, asg0, missing_from_lock = lock_batch(
        camera, display, batch, proj_positions, target_positions,
        selected_img=selected_img, max_tries=3, sleep_s=SLEEP_S,
        roi_mask_detect=roi_mask_detect, min_match_ratio=min_match_ratio
    )

    if frame0 is None:
        print(f"  [Batch] FAILED: Could not achieve {min_match_ratio*100:.0f}% match rate. All points considered missing.")
        missing_indices = set(idx_list)
        return 0, None, [], missing_indices

    matched_indices = set(asg0.keys())
    missing_indices = missing_from_lock if missing_from_lock else set()

    if len(missing_indices) > 0:
        print(f"  [Batch] {len(missing_indices)} points missing (will be estimated in Step 2)")

    for idx in matched_indices:
        j = asg0[idx]
        last_detected[idx] = (float(det0[j][0]), float(det0[j][1]))

    active_indices = set(matched_indices)
    converged_positions = {}

    if len(active_indices) == 0:
        print("  [Batch] No active points to optimize.")
        return 0, None, [], missing_indices

    # ---- Jacobian estimation ----
    print(f"  [Batch] Computing Jacobian for {len(active_indices)} matched points...")
    jac = compute_batch_jacobians(camera, display, list(active_indices), proj_positions, last_detected,
                                  converged_positions, selected_img=selected_img, probe_step=PROBE_STEP,
                                  lock_radius=DETECTION_MATCH_THRESHOLD, sleep_s=SLEEP_S, roi_mask_detect=roi_mask_detect)
    if jac is None or len(jac) == 0:
        print("  [Batch] Jacobian estimation failed.")
        for idx in matched_indices:
            all_corrected[idx] = (proj_positions[idx][0], proj_positions[idx][1])
        return 0, None, []

    final_frame = frame0.copy()
    final_errors = {}

    def render_matched_points():
        """Only render points that are matched (active or converged)."""
        pts = []
        for idx, (px, py) in converged_positions.items():
            pts.append((px, py))
        for idx in active_indices:
            pts.append((proj_positions[idx][0], proj_positions[idx][1]))
        display.render_points(pts, slot=selected_img, sigma=GAUSSIAN_SIGMA)
        time.sleep(SLEEP_S)
        return camera.grab_frame_gray(timeout_ms=300)

    # ---- Optimization loop ----
    for it in range(MAX_ITER):
        if len(active_indices) == 0:
            print(f"    All points converged at iter {it+1}")
            break

        # Recompute Jacobian periodically
        if it > 0 and it % JACOBIAN_RECOMPUTE_INTERVAL == 0:
            print(f"  [Batch] Recomputing Jacobian at iter {it+1}...")
            new_jac = compute_batch_jacobians(camera, display, list(active_indices), proj_positions, last_detected,
                                              converged_positions, selected_img=selected_img, probe_step=PROBE_STEP,
                                              lock_radius=DETECTION_MATCH_THRESHOLD, sleep_s=SLEEP_S, roi_mask_detect=roi_mask_detect)
            if new_jac is not None and len(new_jac) > 0:
                jac.update(new_jac)

        frame = render_matched_points()
        if frame is None:
            print(f"  [Batch] Frame capture failed at iter {it+1}.")
            break

        detected = detect_all_points_in_image(frame, roi_mask=roi_mask_detect)
        if len(detected) == 0:
            continue

        active_targets = {idx: target_positions[idx] for idx in active_indices}
        assignment = match_detected_to_targets(detected, active_targets, DETECTION_MATCH_THRESHOLD)

        if len(assignment) == 0:
            continue

        final_frame = frame.copy()
        max_err = 0.0
        errs_this_iter = []
        newly_converged = []

        for idx in list(active_indices):
            if idx not in assignment:
                continue

            j = assignment[idx]
            dx_cam, dy_cam = float(detected[j][0]), float(detected[j][1])
            tx, ty = target_positions[idx]

            last_detected[idx] = (dx_cam, dy_cam)

            e = np.array([tx - dx_cam, ty - dy_cam], dtype=np.float32)
            err_dist = float(np.linalg.norm(e))
            max_err = max(max_err, err_dist)

            errs_this_iter.append((idx, dx_cam, dy_cam, tx, ty, float(e[0]), float(e[1]), err_dist))

            if err_dist <= EARLY_STOP_THRESHOLD:
                newly_converged.append(idx)
                converged_positions[idx] = (proj_positions[idx][0], proj_positions[idx][1])
                continue

            if idx not in jac:
                continue

            J = jac[idx]
            JTJ = J.T @ J
            A = JTJ + (LAMBDA * np.eye(2, dtype=np.float32))
            b = J.T @ e
            try:
                delta = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                continue

            step_x = float(np.clip(ALPHA * delta[0], -MAX_STEP, MAX_STEP))
            step_y = float(np.clip(ALPHA * delta[1], -MAX_STEP, MAX_STEP))
            proj_positions[idx][0] = float(np.clip(proj_positions[idx][0] + step_x, 0.0, LCD_WINDOW_WIDTH - 1.0))
            proj_positions[idx][1] = float(np.clip(proj_positions[idx][1] + step_y, 0.0, LCD_WINDOW_HEIGHT - 1.0))

        for idx in newly_converged:
            active_indices.discard(idx)
            if idx in jac:
                del jac[idx]

        if len(newly_converged) > 0:
            print(f"    {len(newly_converged)} points converged, {len(active_indices)} still active")

        for err_tuple in errs_this_iter:
            idx = err_tuple[0]
            final_errors[idx] = err_tuple

        if (it % 5) == 0:
            print(f"  iter {it+1:3d}: active={len(active_indices)}/{len(matched_indices)}, max_err={max_err:.3f}")

        if max_err < CONVERGENCE_THRESHOLD and len(active_indices) > 0:
            print(f"    Batch converged at iter {it+1}, max_err={max_err:.3f}px")
            break

    # Store corrected positions only for matched points
    for idx in matched_indices:
        if idx in converged_positions:
            all_corrected[idx] = converged_positions[idx]
        else:
            all_corrected[idx] = (proj_positions[idx][0], proj_positions[idx][1])

    final_errors_list = list(final_errors.values())
    return it + 1, final_frame, final_errors_list, missing_indices


def visualize_error_vectors(frame, errors, batch_num, total_batches):
    """Create visualization image with error vectors drawn."""
    vis_image = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    for idx, detected_x, detected_y, target_x, target_y, error_x, error_y, error_dist in errors:
        cv2.circle(vis_image, (int(detected_x), int(detected_y)), 6, (0, 255, 0), 2)
        cv2.circle(vis_image, (int(target_x), int(target_y)), 6, (0, 0, 255), 2)

        arrow_scale = 3.0
        arrow_end_x = int(detected_x + error_x * arrow_scale)
        arrow_end_y = int(detected_y + error_y * arrow_scale)
        cv2.arrowedLine(vis_image,
                       (int(detected_x), int(detected_y)),
                       (arrow_end_x, arrow_end_y),
                       (0, 255, 255), 2, tipLength=0.3)

        text = f"{error_dist:.1f}"
        cv2.putText(vis_image, text,
                   (int(detected_x) + 8, int(detected_y) - 8),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

    cv2.putText(vis_image, "Green: Detected | Red: Target | Yellow: Error (3x)", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    if len(errors) > 0:
        error_dists = [e[7] for e in errors]
        mean_err = np.mean(error_dists)
        max_err = np.max(error_dists)
        stats_text = f"Batch {batch_num}/{total_batches} | Points: {len(errors)} | Mean: {mean_err:.2f}px | Max: {max_err:.2f}px"
        cv2.putText(vis_image, stats_text, (10, vis_image.shape[0] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    return vis_image


# ============== Output Functions ==============
def save_corrected_csv(output_path, origin_dots, corrected, roi_mask):
    """Save corrected positions to CSV."""
    with open(output_path, 'w') as f:
        for i in range(len(origin_dots)):
            ox, oy = origin_dots[i]
            in_roi = is_point_in_roi_with_margin(ox, oy, roi_mask)

            if not in_roi:
                f.write("-1.000000,-1.000000\n")
            elif i in corrected:
                cx, cy = corrected[i]
                f.write(f"{cx:.6f},{cy:.6f}\n")
            else:
                f.write("-1.000000,-1.000000\n")

    print(f"Saved corrected positions to: {output_path}")


def render_gaussian_point(img, center_x, center_y, sigma=1.0, intensity=255):
    """Render a Gaussian subpixel point on the image"""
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


def render_output_image(output_path, corrected, origin_dots, roi_mask, width=LCD_WINDOW_WIDTH, height=LCD_WINDOW_HEIGHT):
    """Render corrected dots to an image file."""
    img = np.zeros((height, width), dtype=np.uint8)

    valid_count = 0
    for i, (ox, oy) in enumerate(origin_dots):
        if not is_point_in_roi_with_margin(ox, oy, roi_mask):
            continue

        if i in corrected:
            px, py = corrected[i]
            if 0 <= px < width and 0 <= py < height:
                render_gaussian_point(img, px, py, sigma=GAUSSIAN_SIGMA, intensity=255)
                valid_count += 1

    cv2.imwrite(output_path, img)
    print(f"Rendered {valid_count} dots to: {output_path}")
    return img


# ============== Main Function ==============
def main():
    parser = argparse.ArgumentParser("")
    parser.add_argument("--pdots", type=str, required=True, help="The path of projectors dots csv.")
    parser.add_argument("--cdots", type=str, required=True, help="The path of camera dots csv.(Ground truth)." )
    parser.add_argument('--roi', type=str, default="configs/roi_mask.png", help="The path of effective display region.")
    parser.add_argument('--outdir', type=str, default="output_projector_points", help="The output directory.")
    parser.add_argument('--cam_config', type=str, default=None, help="Camera config JSON path.")
    parser.add_argument('--display_config', type=str, default=None, help="Display config JSON path.")
    args = parser.parse_args()

    base_dir = os.path.dirname(__file__)
    # Default paths
    projector_csv = os.path.join(base_dir, args.pdots)
    origin_csv = os.path.join(base_dir, args.cdots)
    roi_mask_path = os.path.join(base_dir,  args.roi)
    output_dir = os.path.join(base_dir, args.outdir)
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("Test Task 6 - Full Correction Test")
    print("=" * 60)

    # Load data
    projector_dots = load_projector_dots(projector_csv)
    origin_dots = load_origin_dots(origin_csv)
    roi_mask_origin = load_roi_mask(roi_mask_path)
    roi_mask_valid = erode_roi(roi_mask_origin, ROI_BOUNDARY_MARGIN + 20)
    roi_mask_losse = dilate_roi(roi_mask_valid, boundary_margin=20)

    if roi_mask_valid is None:
        print("Error: ROI mask is required!")
        return

    # Filter valid points
    valid_points = filter_valid_points(origin_dots, projector_dots, roi_mask_valid)
    if len(valid_points) == 0:
        print("Error: No valid points found!")
        return

    # Get patches and assign points
    patches = get_patch_boundaries(roi_mask_valid, NUM_PATCHES_X, NUM_PATCHES_Y)
    patch_points = assign_points_to_patches(valid_points, patches)
    batches = create_batches(patch_points)

    # Identify missing points
    valid_indices = set(idx for idx, _, _, _, _ in valid_points)
    missing_points = get_missing_target_points(origin_dots, projector_dots, roi_mask_valid, valid_indices)

    print(f"\nTotal batches: {len(batches)}")
    print(f"Valid points: {len(valid_points)}")
    print(f"Missing points: {len(missing_points)}")

    # Setup display using Display class
    print("\n--- Setting up Display ---")
    display = Display(config_path=args.display_config)
    if not display.open():
        print("Error: Display initialization failed")
        return
    print(f"Display opened: {display.width}x{display.height}")

    # Initialize camera using Camera class
    print("\n--- Initializing Camera ---")
    camera = Camera(config_path=args.cam_config, device_index=0)
    if not camera.open():
        print("Error: Camera initialization failed")
        display.close()
        return

    # Set exposure and gain
    camera.set_exposure(DEFAULT_EXPOSURE)
    camera.set_gain(DEFAULT_GAIN)

    if not camera.start_grabbing():
        print("Error: Camera start grabbing failed")
        camera.close()
        display.close()
        return

    # Warm up camera
    print("Warming up camera...")
    for _ in range(5):
        camera.grab_frame_gray(timeout_ms=100)

    # Create camera window
    cv2.namedWindow("Camera", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Camera", DISPLAY_WIDTH, DISPLAY_HEIGHT)

    # ========== STEP 1: Correct valid points batch by batch ==========
    print("\n" + "=" * 60)
    print("STEP 1: Correct Valid Points (Batch by Batch)")
    print("=" * 60)

    # Initialize corrected positions with existing projector positions
    all_corrected = {}
    for idx, ox, oy, px, py in valid_points:
        all_corrected[idx] = (px, py)

    print(f"\nProcessing {len(batches)} batches with {len(valid_points)} total valid points...")

    all_batch_errors = []
    all_missing_indices = set()

    for batch_num, batch in enumerate(batches):
        print(f"\nBatch {batch_num + 1}/{len(batches)} ({len(batch)} points)")

        iterations, final_frame, errors, batch_missing = correct_batch_points(
            camera, display, batch, all_corrected, selected_img=0, roi_mask_detect=roi_mask_losse
        )
        print(f"  Completed in {iterations} iterations")

        if batch_missing:
            all_missing_indices.update(batch_missing)

        if len(errors) > 0:
            error_dists = [e[7] for e in errors]
            mean_err = np.mean(error_dists)
            max_err = np.max(error_dists)
            print(f"  Error: mean={mean_err:.2f}px, max={max_err:.2f}px")
            all_batch_errors.extend(errors)

        if final_frame is not None and len(errors) > 0:
            vis_image = visualize_error_vectors(final_frame, errors, batch_num + 1, len(batches))
            display_vis = cv2.resize(vis_image, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
            cv2.imshow("Camera", display_vis)
            cv2.waitKey(1)
        time.sleep(0.1)

    print(f"\nStep 1 completed!")
    print(f"  Total corrected points: {len(all_corrected)}")
    print(f"  Missing points from Step 1: {len(all_missing_indices)}")

    # Print overall error statistics
    if len(all_batch_errors) > 0:
        all_error_dists = [e[7] for e in all_batch_errors]
        all_error_x = [e[5] for e in all_batch_errors]
        all_error_y = [e[6] for e in all_batch_errors]
        print(f"\n--- Step 1 Error Statistics ---")
        print(f"  Total points with error data: {len(all_batch_errors)}")
        print(f"  Error distance: mean={np.mean(all_error_dists):.3f}px, std={np.std(all_error_dists):.3f}px")
        print(f"  Error X: mean={np.mean(all_error_x):.3f}px, std={np.std(all_error_x):.3f}px")
        print(f"  Error Y: mean={np.mean(all_error_y):.3f}px, std={np.std(all_error_y):.3f}px")
        print(f"  Max error: {np.max(all_error_dists):.3f}px")

        err_lt_03 = sum(1 for e in all_error_dists if e <= 0.3)
        err_lt_05 = sum(1 for e in all_error_dists if e <= 0.5)
        err_lt_10 = sum(1 for e in all_error_dists if e <= 1.0)
        err_gt_10 = sum(1 for e in all_error_dists if e > 1.0)
        print(f"\n  Error Distribution:")
        print(f"    error <= 0.3px: {err_lt_03} ({100*err_lt_03/len(all_error_dists):.1f}%)")
        print(f"    error <= 0.5px: {err_lt_05} ({100*err_lt_05/len(all_error_dists):.1f}%)")
        print(f"    error <= 1.0px: {err_lt_10} ({100*err_lt_10/len(all_error_dists):.1f}%)")
        print(f"    error >  1.0px: {err_gt_10} ({100*err_gt_10/len(all_error_dists):.1f}%)")

        corrected_indices = set(all_corrected.keys())
        error_indices = set(e[0] for e in all_batch_errors)
        missing_error_data = corrected_indices - error_indices
        if len(missing_error_data) > 0:
            print(f"\n  WARNING: {len(missing_error_data)} corrected points have no error data!")

    # Build error lookup dict from Step 1 errors
    error_dict = {}
    for e in all_batch_errors:
        idx, detected_x, detected_y, target_x, target_y, error_x, error_y, error_dist = e
        error_dict[idx] = error_dist

    # Combine missing points from initial list and from Step 1 detection
    missing_indices_combined = set(idx for idx, ox, oy in missing_points)
    missing_indices_combined.update(all_missing_indices)

    # Capture final result and create marked image
    print("\nCapturing Step 1 result...")
    proj_points = [(all_corrected[idx][0], all_corrected[idx][1]) for idx, _, _, _, _ in valid_points if idx in all_corrected]
    display.render_points(proj_points, slot=0, sigma=GAUSSIAN_SIGMA)
    time.sleep(0.3)

    frame = camera.grab_frame_gray(timeout_ms=500)
    if frame is None:
        print("Error: Failed to capture frame")
        camera.close()
        display.close()
        return

    # Create marked image: RED = error <= 1px, GREEN = error > 1px, BLUE = missing/unmatched
    marked_image = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    error_lookup = {}
    for e in all_batch_errors:
        idx, detected_x, detected_y, target_x, target_y, error_x, error_y, error_dist = e
        error_lookup[idx] = error_dist

    high_error_count = 0
    low_error_count = 0
    for idx, ox, oy, px, py in valid_points:
        if idx in missing_indices_combined:
            continue
        error_dist = error_lookup.get(idx, 0.0)
        if error_dist > 1.0:
            cv2.circle(marked_image, (int(ox), int(oy)), 5, (0, 255, 0), 2)
            high_error_count += 1
        else:
            cv2.circle(marked_image, (int(ox), int(oy)), 5, (0, 0, 255), 2)
            low_error_count += 1

    for idx in missing_indices_combined:
        if idx < len(origin_dots):
            ox, oy = origin_dots[idx]
            cv2.circle(marked_image, (int(ox), int(oy)), 5, (255, 0, 0), 2)

    marked_image_path = os.path.join(output_dir, "step1_marked_points.png")
    cv2.imwrite(marked_image_path, marked_image)
    print(f"Saved marked image: {marked_image_path}")
    print(f"  RED circles: {low_error_count} points with error <= 1px")
    print(f"  GREEN circles: {high_error_count} points with error > 1px")
    print(f"  BLUE circles: {len(missing_indices_combined)} missing/unmatched points")

    display_marked = cv2.resize(marked_image, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
    cv2.putText(display_marked, f"RED(err<=1px)={low_error_count} | GREEN(err>1px)={high_error_count} | BLUE(missing)={len(missing_indices_combined)}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    cv2.putText(display_marked, "Press 'c' to continue to Step 2, 'q' to quit",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imshow("Camera", display_marked)

    # Save corrected valid points after Step 1
    valid_csv_path = os.path.join(output_dir, "step1_valid_corrected.csv")
    with open(valid_csv_path, 'w') as f:
        for idx, ox, oy, _, _ in valid_points:
            if idx in all_corrected:
                px, py = all_corrected[idx]
                f.write(f"{idx},{ox:.6f},{oy:.6f},{px:.6f},{py:.6f}\n")
    corrected_count = sum(1 for idx, *_ in valid_points if idx in all_corrected)
    print(f"Saved {corrected_count} corrected valid points to: {valid_csv_path}")

    print("\nPress 'c' to continue to Step 2, 'q' to quit")
    while True:
        key = cv2.waitKey(100) & 0xFF
        if key == ord('q'):
            camera.close()
            display.close()
            cv2.destroyAllWindows()
            return
        elif key == ord('c'):
            break

    # ========== REPEAT STEP 2 & 3: Until all points have error < 0.5px ==========
    FINAL_ERROR_THRESHOLD = 0.5
    MAX_REPEAT_ITERATIONS = 5

    cam_coordinates = np.array([(ox, oy) for ox, oy in origin_dots], dtype=np.float64)

    roi_indices = set()
    for idx, (ox, oy) in enumerate(origin_dots):
        if is_point_in_roi_with_margin(ox, oy, roi_mask_valid):
            roi_indices.add(idx)

    print(f"\nTotal points in ROI: {len(roi_indices)}")

    for repeat_iter in range(MAX_REPEAT_ITERATIONS):
        print("\n" + "=" * 60)
        print(f"ITERATION {repeat_iter + 1}: Estimate & Correct Missing/High-Error Points")
        print("=" * 60)

        error_dict = {}
        for e in all_batch_errors:
            idx, detected_x, detected_y, target_x, target_y, error_x, error_y, error_dist = e
            error_dict[idx] = error_dist

        lcd_coordinates = np.zeros((len(origin_dots), 2), dtype=np.float64)
        dots_status = np.zeros(len(origin_dots), dtype=np.int64)

        for idx, (ox, oy) in enumerate(origin_dots):
            if idx not in roi_indices:
                dots_status[idx] = -10
                lcd_coordinates[idx] = [-1, -1]
            elif idx in all_corrected:
                lcd_coordinates[idx] = all_corrected[idx]
                err = error_dict.get(idx, float('inf'))
                dots_status[idx] = 1 if err <= FINAL_ERROR_THRESHOLD else 0
            else:
                dots_status[idx] = -1
                lcd_coordinates[idx] = [-1, -1]

        good_indices = np.where(dots_status == 1)[0]
        high_error_indices = np.where(dots_status == 0)[0]
        missing_data_indices = np.where(dots_status == -1)[0]
        needs_work = np.where((dots_status == 0) | (dots_status == -1))[0]

        print(f"  Points in ROI: {len(roi_indices)}")
        print(f"  Points corrected (in all_corrected): {sum(1 for idx in roi_indices if idx in all_corrected)}")
        print(f"  Points with error data: {sum(1 for idx in roi_indices if idx in error_dict)}")
        print(f"  Good points (error <= {FINAL_ERROR_THRESHOLD}px): {len(good_indices)}")
        print(f"  High error points (error > {FINAL_ERROR_THRESHOLD}px): {len(high_error_indices)}")
        print(f"  Missing/no-data points: {len(missing_data_indices)}")
        print(f"  Total needing work: {len(needs_work)}")

        if len(needs_work) == 0:
            print(f"\n*** ALL {len(good_indices)} points in ROI have error <= {FINAL_ERROR_THRESHOLD}px! ***")
            break

        if len(good_indices) < 3:
            print("ERROR: Not enough good points for interpolation!")
            break

        # ===== STEP 2: Estimate positions using nearest neighbor interpolation =====
        print(f"\n  [Step 2] Estimating {len(needs_work)} points...")
        estimated_points = []

        for idx in needs_work:
            coord = cam_coordinates[idx]

            dists = np.linalg.norm(cam_coordinates[good_indices] - coord, axis=1)
            nn_indices = np.argsort(dists)[:3]
            neighbors = good_indices[nn_indices]

            vector_lcd_a = lcd_coordinates[neighbors[0]] - lcd_coordinates[neighbors[1]]
            vector_cam_a = cam_coordinates[neighbors[0]] - cam_coordinates[neighbors[1]]
            vector_lcd_b = lcd_coordinates[neighbors[0]] - lcd_coordinates[neighbors[2]]
            vector_cam_b = cam_coordinates[neighbors[0]] - cam_coordinates[neighbors[2]]

            vector_cam_o = cam_coordinates[idx] - cam_coordinates[neighbors[0]]

            A = np.stack([vector_cam_a, vector_cam_b], axis=1)

            try:
                coeffs = np.linalg.lstsq(A, vector_cam_o, rcond=None)[0]
                vector_lcd_o = coeffs[0] * vector_lcd_a + coeffs[1] * vector_lcd_b

                if np.linalg.norm(vector_lcd_o) > 30:
                    vector_lcd_o = vector_lcd_o / np.linalg.norm(vector_lcd_o) * 10

                est_lcd = lcd_coordinates[neighbors[0]] + vector_lcd_o
            except:
                est_lcd = np.mean(lcd_coordinates[neighbors], axis=0)

            ox, oy = origin_dots[idx]
            estimated_points.append((idx, ox, oy, float(est_lcd[0]), float(est_lcd[1])))

        print(f"  Estimated {len(estimated_points)} points")

        # ===== STEP 3: Correct estimated points using batch processing =====
        print(f"\n  [Step 3] Correcting estimated points...")

        if len(estimated_points) == 0:
            print("  No points to correct!")
            continue

        patch_points_est = assign_points_to_patches(estimated_points, patches)
        batches_est = create_batches(patch_points_est)

        print(f"  Processing {len(batches_est)} batches with {len(estimated_points)} points...")

        step_errors = []
        step_missing = set()

        for batch_num, batch in enumerate(batches_est):
            print(f"\n  Batch {batch_num + 1}/{len(batches_est)} ({len(batch)} points)")

            iterations, final_frame, errors, batch_missing = correct_batch_points(
                camera, display, batch, all_corrected, selected_img=0,
                roi_mask_detect=roi_mask_losse, min_match_ratio=0
            )
            print(f"    Completed in {iterations} iterations")

            if batch_missing:
                step_missing.update(batch_missing)

            if len(errors) > 0:
                error_dists = [e[7] for e in errors]
                mean_err = np.mean(error_dists)
                max_err = np.max(error_dists)
                print(f"    Error: mean={mean_err:.2f}px, max={max_err:.2f}px")
                step_errors.extend(errors)

            if final_frame is not None and len(errors) > 0:
                vis_image = visualize_error_vectors(final_frame, errors, batch_num + 1, len(batches_est))
                display_vis = cv2.resize(vis_image, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
                cv2.imshow("Camera", display_vis)
                cv2.waitKey(1)

            time.sleep(0.1)

        all_batch_errors = [e for e in all_batch_errors if e[0] not in set(idx for idx, *_ in estimated_points)]
        all_batch_errors.extend(step_errors)
        all_missing_indices = step_missing

        if len(step_errors) > 0:
            step_dists = [e[7] for e in step_errors]
            converged = sum(1 for d in step_dists if d <= FINAL_ERROR_THRESHOLD)
            print(f"\n  Iteration {repeat_iter + 1} Statistics:")
            print(f"    Processed: {len(step_errors)} points")
            print(f"    Converged (err <= {FINAL_ERROR_THRESHOLD}px): {converged}")
            print(f"    Still missing: {len(step_missing)}")
            print(f"    Error: mean={np.mean(step_dists):.3f}px, max={np.max(step_dists):.3f}px")

    else:
        print(f"\n*** Reached maximum iterations ({MAX_REPEAT_ITERATIONS}). Some points may not be fully converged. ***")

    # ========== Post-processing: Mark failed points as (-1, -1) ==========
    print("\n" + "=" * 60)
    print("Post-Processing: Identify Failed Points")
    print("=" * 60)

    final_error_dict = {}
    for e in all_batch_errors:
        idx = e[0]
        error_dist = e[7]
        final_error_dict[idx] = error_dist

    successful_points = set()
    failed_high_error = set()
    failed_missing = set()

    for idx in roi_indices:
        if idx in all_corrected:
            err = final_error_dict.get(idx, float('inf'))
            if err <= FINAL_ERROR_THRESHOLD:
                successful_points.add(idx)
            else:
                failed_high_error.add(idx)
        else:
            failed_missing.add(idx)

    for idx in failed_high_error:
        del all_corrected[idx]

    print(f"\n--- Final Point Classification ---")
    print(f"  Total points in ROI: {len(roi_indices)}")
    print(f"  Successfully corrected (error <= {FINAL_ERROR_THRESHOLD}px): {len(successful_points)}")
    print(f"  Failed - high error (error > {FINAL_ERROR_THRESHOLD}px): {len(failed_high_error)}")
    print(f"  Failed - missing/undetected: {len(failed_missing)}")
    print(f"  Total failed: {len(failed_high_error) + len(failed_missing)}")

    if len(failed_high_error) > 0:
        failed_errors = [final_error_dict[idx] for idx in failed_high_error if idx in final_error_dict]
        if len(failed_errors) > 0:
            print(f"\n  High-error points statistics:")
            print(f"    Count: {len(failed_errors)}")
            print(f"    Error range: {min(failed_errors):.3f}px - {max(failed_errors):.3f}px")
            print(f"    Mean error: {np.mean(failed_errors):.3f}px")

    # ========== STEP 4: Save outputs ==========
    print("\n" + "=" * 60)
    print("STEP 4: Save Outputs & Display Final Result")
    print("=" * 60)

    origin_basename = os.path.splitext(os.path.basename(origin_csv))[0]
    output_csv_path = os.path.join(output_dir, f"{origin_basename}.csv")
    output_img_path = os.path.join(output_dir, f"{origin_basename}.png")

    save_corrected_csv(output_csv_path, origin_dots, all_corrected, roi_mask_valid)
    output_img = render_output_image(output_img_path, all_corrected, origin_dots, roi_mask_valid)

    total_in_roi = len(roi_indices)
    valid_corrected = len(all_corrected)
    success_rate = 100 * valid_corrected / total_in_roi if total_in_roi > 0 else 0

    print(f"\n========== FINAL STATISTICS ==========")
    print(f"  Total origin dots: {len(origin_dots)}")
    print(f"  Dots in ROI: {total_in_roi}")
    print(f"  Successfully corrected: {valid_corrected}")
    print(f"  Failed (marked as -1,-1): {total_in_roi - valid_corrected}")
    print(f"  Success rate: {success_rate:.1f}%")

    print("\nDisplaying final corrected points on projector...")
    display.set_image(0, output_img, rotate=True)
    display.show(wait_key=1)

    time.sleep(0.5)
    final_frame = camera.grab_frame_gray(timeout_ms=500)
    if final_frame is not None:
        final_marked = cv2.cvtColor(final_frame, cv2.COLOR_GRAY2BGR)

        for idx in successful_points:
            ox, oy = origin_dots[idx]
            cv2.circle(final_marked, (int(ox), int(oy)), 4, (0, 255, 0), 2)

        for idx in failed_high_error:
            ox, oy = origin_dots[idx]
            cv2.circle(final_marked, (int(ox), int(oy)), 4, (0, 0, 255), 2)

        for idx in failed_missing:
            ox, oy = origin_dots[idx]
            cv2.circle(final_marked, (int(ox), int(oy)), 4, (255, 0, 0), 2)

        final_marked_path = os.path.join(output_dir, f"{origin_basename}_final.png")
        cv2.imwrite(final_marked_path, final_marked)
        print(f"Saved final result: {final_marked_path}")
        print(f"  GREEN: {len(successful_points)} successful points")
        print(f"  RED: {len(failed_high_error)} high-error points")
        print(f"  BLUE: {len(failed_missing)} missing points")

        display_final = cv2.resize(final_marked, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
        cv2.putText(display_final, f"GREEN={len(successful_points)} | RED={len(failed_high_error)} | BLUE={len(failed_missing)} | Press 'q' to exit",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.imshow("Camera", display_final)

    print("\nPress 'q' to exit, '1-4' to switch display position")

    selected_img = 0
    while True:
        key = cv2.waitKey(100) & 0xFF
        if key == ord('q'):
            break
        elif key in [ord('1'), ord('2'), ord('3'), ord('4')]:
            selected_img = key - ord('1')
            display.set_image(selected_img, output_img, rotate=True)
            display.show(wait_key=1)
            print(f"Switched to img{selected_img+1} position")

    camera.close()
    display.close()
    cv2.destroyAllWindows()
    print("\nDone!")


if __name__ == "__main__":
    main()
