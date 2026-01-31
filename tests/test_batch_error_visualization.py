# -- coding: utf-8 --
"""
Test script to visualize batch point errors as vectors
Shows the error between detected points and target points
"""

import sys
import os
import time
import numpy as np
import cv2
from ctypes import *
from screeninfo import get_monitors
# Add project paths
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "vendor", "MvImport"))
from src.extract_dots import extract_dots
from MvCameraControl_class import *

# Import from test_correct_projector_points
from test_correct_projector_points import (
    HiKCamera, DisplayManager, erode_roi,
    load_projector_dots, load_origin_dots, load_roi_mask,
    get_patch_boundaries, assign_points_to_patches, create_batches,
    detect_all_points_in_image,
    LCD_WINDOW_WIDTH, LCD_WINDOW_HEIGHT, DISPLAY_WIDTH, DISPLAY_HEIGHT,
    NUM_PATCHES_X, NUM_PATCHES_Y, DEFAULT_EXPOSURE, DEFAULT_GAIN,
    SCREEN_TOP_LEFT_X, SCREEN_TOP_LEFT_Y, SCREEN_BOTTOM_RIGHT_X, SCREEN_BOTTOM_RIGHT_Y
)

# Custom ROI margin for this test (larger than default)
TEST_ROI_MARGIN = 30


def is_point_in_roi_with_margin(ox, oy, roi_mask, margin=TEST_ROI_MARGIN):
    """Check if a point is within ROI and not too close to the boundary."""
    h, w = roi_mask.shape

    if not (0 <= ox < w and 0 <= oy < h):
        return False

    if roi_mask[int(oy), int(ox)] <= 128:
        return False

    # Check if point is too close to ROI boundary
    for dy in range(-margin, margin + 1, 5):
        for dx in range(-margin, margin + 1, 5):
            check_x = int(ox + dx)
            check_y = int(oy + dy)
            if 0 <= check_x < w and 0 <= check_y < h:
                if roi_mask[check_y, check_x] <= 128:
                    return False

    return True


def filter_valid_points(origin_dots, projector_dots, roi_mask):
    """Filter points that are within the valid ROI (with margin) and have valid projector positions."""
    valid_points = []

    for i, (ox, oy) in enumerate(origin_dots):
        if not is_point_in_roi_with_margin(ox, oy, roi_mask):
            continue

        if i >= len(projector_dots):
            continue

        px, py = projector_dots[i]
        if px < 0 or py < 0:
            continue

        valid_points.append((i, ox, oy, px, py))

    print(f"Filtered {len(valid_points)} valid points from {len(origin_dots)} total (with {TEST_ROI_MARGIN}px margin)")
    return valid_points


def visualize_batch_error(camera, display_mgr, batch, origin_dots, selected_img=0):
    """
    Visualize error vectors for a batch of points.

    Args:
        camera: Camera instance
        display_mgr: Display manager
        batch: List of (idx, ox, oy, px, py) tuples
        origin_dots: All origin dots for reference
        selected_img: Display position index

    Returns:
        error_image: Image with error vectors drawn
        errors: List of (idx, detected_x, detected_y, target_x, target_y, error_x, error_y, error_dist)
    """
    # Render all points in the batch
    points_to_render = [(px, py) for idx, ox, oy, px, py in batch]
    display_mgr.render_points(points_to_render, selected_img)
    time.sleep(0.15)  # Wait for display to stabilize

    # Capture frame
    frame = camera.get_frame(timeout=500)
    if frame is None:
        print("Error: Failed to capture frame")
        return None, []

    # Detect all points
    detected_points = detect_all_points_in_image(frame, threshold=100, min_area=15, max_area=400)
    if len(detected_points) == 0:
        print("Warning: No points detected")
        return frame, []

    detected_array = np.array(detected_points)

    # Create visualization image (BGR)
    vis_image = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    errors = []

    # For each point in batch, find nearest detected point and calculate error
    for idx, ox, oy, px, py in batch:
        target_x, target_y = float(ox), float(oy)

        # Find nearest detected point to target position
        distances = np.sqrt((detected_array[:, 0] - target_x)**2 +
                           (detected_array[:, 1] - target_y)**2)
        min_idx = np.argmin(distances)
        min_dist = distances[min_idx]

        # Only match if within reasonable search radius
        if min_dist > 100:
            print(f"  Point {idx}: No match found (min_dist={min_dist:.1f})")
            continue

        detected_x, detected_y = detected_points[min_idx]

        # Calculate error vector (from detected to target)
        error_x = target_x - detected_x
        error_y = target_y - detected_y
        error_dist = np.sqrt(error_x**2 + error_y**2)

        errors.append((idx, detected_x, detected_y, target_x, target_y, error_x, error_y, error_dist))

        # Draw on visualization image
        # Green circle: detected position
        cv2.circle(vis_image, (int(detected_x), int(detected_y)), 6, (0, 255, 0), 2)

        # Red circle: target position
        cv2.circle(vis_image, (int(target_x), int(target_y)), 6, (0, 0, 255), 2)

        # Yellow arrow: error vector (from detected to target)
        arrow_scale = 3.0  # Scale up the arrow for visibility
        arrow_end_x = int(detected_x + error_x * arrow_scale)
        arrow_end_y = int(detected_y + error_y * arrow_scale)
        cv2.arrowedLine(vis_image,
                       (int(detected_x), int(detected_y)),
                       (arrow_end_x, arrow_end_y),
                       (0, 255, 255), 2, tipLength=0.3)

        # Draw point index and error magnitude
        text = f"{idx}: {error_dist:.1f}px"
        cv2.putText(vis_image, text,
                   (int(detected_x) + 10, int(detected_y) - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    # Add legend
    legend_y = 30
    cv2.putText(vis_image, "Green: Detected", (10, legend_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(vis_image, "Red: Target", (10, legend_y + 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(vis_image, "Yellow Arrow: Error Vector (x3 scale)", (10, legend_y + 50),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Calculate and display statistics
    if len(errors) > 0:
        error_dists = [e[7] for e in errors]
        mean_error = np.mean(error_dists)
        max_error = np.max(error_dists)
        min_error = np.min(error_dists)

        stats_text = f"Points: {len(errors)} | Mean: {mean_error:.2f}px | Max: {max_error:.2f}px | Min: {min_error:.2f}px"
        cv2.putText(vis_image, stats_text, (10, vis_image.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return vis_image, errors


def visualize_multiple_batches(camera, display_mgr, batches, origin_dots, start_batch_idx, num_batches=4):
    """
    Visualize multiple batches in a 2x2 grid.

    Args:
        camera: Camera instance
        display_mgr: Display manager
        batches: All batches
        origin_dots: All origin dots for reference
        start_batch_idx: Starting batch index
        num_batches: Number of batches to display (default 4 for 2x2 grid)

    Returns:
        grid_image: Combined grid image
        all_errors: List of all errors from all batches
    """
    images = []
    all_errors = []

    for i in range(num_batches):
        batch_idx = (start_batch_idx + i) % len(batches)
        batch = batches[batch_idx]

        print(f"  Processing batch {batch_idx + 1}/{len(batches)} ({len(batch)} points)...")

        vis_image, errors = visualize_batch_error(
            camera, display_mgr, batch, origin_dots, selected_img=0
        )

        if vis_image is not None:
            # Add batch number label
            cv2.putText(vis_image, f"Batch {batch_idx + 1}",
                       (vis_image.shape[1] - 150, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            images.append(vis_image)
            all_errors.extend(errors)
        else:
            # Create blank image if capture failed
            blank = np.zeros((DISPLAY_HEIGHT * 2, DISPLAY_WIDTH * 2, 3), dtype=np.uint8)
            cv2.putText(blank, f"Batch {batch_idx + 1} - Failed", (50, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            images.append(blank)

    # Create 2x2 grid
    if len(images) >= 4:
        # Resize images to fit in grid
        grid_h, grid_w = images[0].shape[0] // 2, images[0].shape[1] // 2
        resized = [cv2.resize(img, (grid_w, grid_h)) for img in images[:4]]

        top_row = np.hstack([resized[0], resized[1]])
        bottom_row = np.hstack([resized[2], resized[3]])
        grid_image = np.vstack([top_row, bottom_row])
    elif len(images) >= 2:
        grid_h, grid_w = images[0].shape[0] // 2, images[0].shape[1] // 2
        resized = [cv2.resize(img, (grid_w, grid_h)) for img in images[:2]]
        grid_image = np.hstack(resized)
    elif len(images) == 1:
        grid_image = images[0]
    else:
        grid_image = None

    return grid_image, all_errors


def print_error_table(errors):
    """Print error information as a table"""
    if len(errors) == 0:
        print("No errors to display")
        return

    print("\n" + "=" * 80)
    print("Error Vector Table")
    print("=" * 80)
    print(f"{'Idx':>6} | {'Detected (x,y)':>18} | {'Target (x,y)':>18} | {'Error (dx,dy)':>18} | {'Dist':>8}")
    print("-" * 80)

    for idx, dx, dy, tx, ty, ex, ey, dist in errors:
        print(f"{idx:>6} | ({dx:>7.2f}, {dy:>7.2f}) | ({tx:>7.2f}, {ty:>7.2f}) | ({ex:>+7.2f}, {ey:>+7.2f}) | {dist:>7.2f}px")

    print("-" * 80)

    # Summary statistics
    error_dists = [e[7] for e in errors]
    error_x = [e[5] for e in errors]
    error_y = [e[6] for e in errors]

    print(f"\nSummary:")
    print(f"  Total points: {len(errors)}")
    print(f"  Error distance: mean={np.mean(error_dists):.3f}px, std={np.std(error_dists):.3f}px")
    print(f"  Error X: mean={np.mean(error_x):.3f}px, std={np.std(error_x):.3f}px")
    print(f"  Error Y: mean={np.mean(error_y):.3f}px, std={np.std(error_y):.3f}px")
    print(f"  Max error: {np.max(error_dists):.3f}px")
    print(f"  Min error: {np.min(error_dists):.3f}px")


def main():
    base_dir = os.path.dirname(__file__)

    # Default paths
    projector_csv = os.path.join(base_dir, "debug", "decoded_coordinates.csv")
    origin_csv = os.path.join(base_dir, "debug", "origin_dots.csv")
    roi_mask_path = os.path.join(base_dir, "debug", "roi_mask.png")
    output_dir = os.path.join(base_dir, "output")
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("Batch Error Visualization Test")
    print("=" * 60)

    # Load data
    projector_dots = load_projector_dots(projector_csv)
    origin_dots = load_origin_dots(origin_csv)
    roi_mask = load_roi_mask(roi_mask_path)
    roi_mask = erode_roi(roi_mask, boundary_margin=TEST_ROI_MARGIN)

    if roi_mask is None:
        print("Error: ROI mask is required!")
        return

    # Filter valid points and create batches
    valid_points = filter_valid_points(origin_dots, projector_dots, roi_mask)
    if len(valid_points) == 0:
        print("Error: No valid points found!")
        return

    patches = get_patch_boundaries(roi_mask, NUM_PATCHES_X, NUM_PATCHES_Y)
    patch_points = assign_points_to_patches(valid_points, patches)
    batches = create_batches(patch_points)

    print(f"\nTotal batches: {len(batches)}")
    print(f"Valid points: {len(valid_points)}")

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

    # Initialize camera
    print("\n--- Initializing Camera ---")
    camera = HiKCamera()
    if not camera.initialize():
        print("Error: Camera initialization failed")
        return
    if not camera.open(exposure=DEFAULT_EXPOSURE, gain=DEFAULT_GAIN):
        print("Error: Camera open failed")
        return
    if not camera.start_grabbing():
        print("Error: Camera start grabbing failed")
        return

    # Warm up camera
    print("Warming up camera...")
    for _ in range(5):
        camera.get_frame(timeout=100)

    # Create camera window
    cv2.namedWindow("Error Visualization", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Error Visualization", DISPLAY_WIDTH, DISPLAY_HEIGHT)

    # Test with first batch by default
    current_batch_idx = 0

    print(f"\n--- Testing Batch {current_batch_idx + 1}/{len(batches)} ---")
    print(f"Batch has {len(batches[current_batch_idx])} points")

    # Visualize error
    vis_image, errors = visualize_batch_error(
        camera, display_mgr, batches[current_batch_idx], origin_dots, selected_img=0
    )

    if vis_image is not None:
        # Print error table
        print_error_table(errors)

        # Save visualization image
        vis_path = os.path.join(output_dir, f"batch_{current_batch_idx}_error_vectors.png")
        cv2.imwrite(vis_path, vis_image)
        print(f"\nSaved visualization to: {vis_path}")

        # Display
        display_vis = cv2.resize(vis_image, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
        cv2.putText(display_vis, f"Batch {current_batch_idx + 1}/{len(batches)}",
                   (10, display_vis.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Error Visualization", display_vis)

    print("\n--- Controls ---")
    print("  'n' / RIGHT: Next batch")
    print("  'p' / LEFT: Previous batch")
    print("  'c': Show multiple batches (2x2 grid)")
    print("  's': Save current visualization")
    print("  'q': Quit")

    # Interactive loop
    multi_batch_mode = False

    while True:
        key = cv2.waitKey(100) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('c'):
            # Show multiple batches in a 2x2 grid
            print("\n*** MULTI-BATCH MODE: Displaying 4 batches in grid ***")
            multi_batch_mode = True

            grid_image, grid_errors = visualize_multiple_batches(
                camera, display_mgr, batches, origin_dots, current_batch_idx, num_batches=4
            )

            if grid_image is not None:
                print(f"\n--- Multi-Batch View: Batches {current_batch_idx + 1} to {(current_batch_idx + 4 - 1) % len(batches) + 1} ---")
                print(f"Total points in view: {len(grid_errors)}")

                # Print combined error statistics
                if len(grid_errors) > 0:
                    error_dists = [e[7] for e in grid_errors]
                    print(f"Combined error: mean={np.mean(error_dists):.3f}px, max={np.max(error_dists):.3f}px")

                # Add title to grid
                cv2.putText(grid_image, f"Batches {current_batch_idx + 1}-{(current_batch_idx + 4 - 1) % len(batches) + 1} [Press any key for single view]",
                           (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

                display_grid = cv2.resize(grid_image, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
                cv2.imshow("Error Visualization", display_grid)

                # Save grid image
                grid_path = os.path.join(output_dir, f"multi_batch_{current_batch_idx}_grid.png")
                cv2.imwrite(grid_path, grid_image)
                print(f"Saved grid: {grid_path}")

        elif key == ord('n') or key == 83:  # 'n' or RIGHT arrow
            multi_batch_mode = False
            current_batch_idx = (current_batch_idx + 1) % len(batches)
            print(f"\n--- Batch {current_batch_idx + 1}/{len(batches)} ---")
            vis_image, errors = visualize_batch_error(
                camera, display_mgr, batches[current_batch_idx], origin_dots, selected_img=0
            )
            if vis_image is not None:
                print_error_table(errors)
                display_vis = cv2.resize(vis_image, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
                cv2.putText(display_vis, f"Batch {current_batch_idx + 1}/{len(batches)}",
                           (10, display_vis.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.imshow("Error Visualization", display_vis)
        elif key == ord('p') or key == 81:  # 'p' or LEFT arrow
            multi_batch_mode = False
            current_batch_idx = (current_batch_idx - 1) % len(batches)
            print(f"\n--- Batch {current_batch_idx + 1}/{len(batches)} ---")
            vis_image, errors = visualize_batch_error(
                camera, display_mgr, batches[current_batch_idx], origin_dots, selected_img=0
            )
            if vis_image is not None:
                print_error_table(errors)
                display_vis = cv2.resize(vis_image, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
                cv2.imshow("Error Visualization", display_vis)
        elif key == ord('s'):
            if vis_image is not None:
                vis_path = os.path.join(output_dir, f"batch_{current_batch_idx}_error_vectors.png")
                cv2.imwrite(vis_path, vis_image)
                print(f"Saved: {vis_path}")

    camera.close()
    cv2.destroyAllWindows()
    print("\nDone!")


if __name__ == "__main__":
    main()
