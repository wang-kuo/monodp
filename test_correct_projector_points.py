# -- coding: utf-8 --
"""
Test script for Task 6 - Full test with camera capture and missing point correction
"""

import argparse
import sys
import os
import time
import numpy as np
import cv2
from ctypes import *
from screeninfo import get_monitors
from util.extract_dots import extract_dots

# Add the HiKvision SDK path
sys.path.append(os.path.join(os.path.dirname(__file__), "Python", "MvImport"))
from MvCameraControl_class import *

# Constants
CAMERA_WIDTH = 2448
CAMERA_HEIGHT = 2048
LCD_WINDOW_WIDTH = 765
LCD_WINDOW_HEIGHT = 640
DISPLAY_WIDTH = 1224
DISPLAY_HEIGHT = 1024
NUM_PATCHES_X = 48
NUM_PATCHES_Y = 48

# Camera settings
DEFAULT_EXPOSURE = 30000.0
DEFAULT_GAIN = 23.0

# Display centers for img1-img4
IM_CENTERS = [(885, 385), (885, 1235), (1745, 385), (1745, 1235)]

# Gaussian kernel parameters
GAUSSIAN_SIGMA = 1.0

# Iteration parameters
MAX_ITERATIONS = 150
CONVERGENCE_THRESHOLD = 0.5

# ROI boundary margin (exclude points within this distance from ROI edge)
ROI_BOUNDARY_MARGIN = 20

# Camera screen position in camera coordinates
SCREEN_TOP_LEFT_X = 413
SCREEN_TOP_LEFT_Y = 339
SCREEN_BOTTOM_RIGHT_X = 1672
SCREEN_BOTTOM_RIGHT_Y = 1991


# ============== Camera Class ==============
class HiKCamera:
    """Camera class for HiKvision camera"""
    def __init__(self):
        self.cam = None
        self.device_list = None
        self.is_grabbing = False
        self.frame_out = None
        self.p_data = None

    def initialize(self):
        MvCamera.MV_CC_Initialize()
        self.device_list = MV_CC_DEVICE_INFO_LIST()
        ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, self.device_list)
        if ret != 0 or self.device_list.nDeviceNum == 0:
            print("No camera device found!")
            return False
        print(f"Found {self.device_list.nDeviceNum} device(s)")
        return True

    def open(self, device_index=0, exposure=DEFAULT_EXPOSURE, gain=DEFAULT_GAIN):
        if self.device_list is None or device_index >= self.device_list.nDeviceNum:
            return False

        self.cam = MvCamera()
        st_device = cast(self.device_list.pDeviceInfo[device_index],
                         POINTER(MV_CC_DEVICE_INFO)).contents

        if self.cam.MV_CC_CreateHandle(st_device) != 0:
            return False
        if self.cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0) != 0:
            self.cam.MV_CC_DestroyHandle()
            return False

        if st_device.nTLayerType == MV_GIGE_DEVICE:
            packet_size = self.cam.MV_CC_GetOptimalPacketSize()
            if int(packet_size) > 0:
                self.cam.MV_CC_SetIntValue("GevSCPSPacketSize", packet_size)

        self.cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
        self.cam.MV_CC_SetEnumValue("ExposureAuto", 0)
        self.cam.MV_CC_SetFloatValue("ExposureTime", float(exposure))
        self.cam.MV_CC_SetEnumValue("GainAuto", 0)
        self.cam.MV_CC_SetFloatValue("Gain", float(gain))

        self.frame_out = MV_FRAME_OUT()
        memset(byref(self.frame_out), 0, sizeof(self.frame_out))
        self.p_data = (c_ubyte * (CAMERA_WIDTH * CAMERA_HEIGHT * 2))()

        print(f"Camera opened: {CAMERA_WIDTH}x{CAMERA_HEIGHT}, Exp={exposure/1000:.1f}ms, Gain={gain}dB")
        return True

    def start_grabbing(self):
        if self.cam is None:
            return False
        ret = self.cam.MV_CC_StartGrabbing()
        self.is_grabbing = (ret == 0)
        return self.is_grabbing

    def get_frame(self, timeout=200):
        if not self.is_grabbing:
            return None

        ret = self.cam.MV_CC_GetImageBuffer(self.frame_out, timeout)
        if ret != 0 or self.frame_out.pBufAddr is None:
            return None

        n_width = self.frame_out.stFrameInfo.nWidth
        n_height = self.frame_out.stFrameInfo.nHeight
        n_frame_len = self.frame_out.stFrameInfo.nFrameLen
        en_pixel_type = self.frame_out.stFrameInfo.enPixelType

        cdll.msvcrt.memcpy(byref(self.p_data), self.frame_out.pBufAddr, n_frame_len)

        if en_pixel_type == PixelType_Gvsp_Mono8:
            image = np.frombuffer(self.p_data, dtype=np.uint8, count=n_width*n_height).reshape(n_height, n_width)
        elif en_pixel_type in (PixelType_Gvsp_Mono10, PixelType_Gvsp_Mono12):
            image = np.frombuffer(self.p_data, dtype=np.uint16, count=n_width*n_height).reshape(n_height, n_width)
            image = (image >> 4).astype(np.uint8)
        else:
            image = np.frombuffer(self.p_data, dtype=np.uint8, count=n_width*n_height).reshape(n_height, n_width)

        self.cam.MV_CC_FreeImageBuffer(self.frame_out)
        return image.copy()

    def close(self):
        if self.cam:
            if self.is_grabbing:
                self.cam.MV_CC_StopGrabbing()
                self.is_grabbing = False
            self.cam.MV_CC_CloseDevice()
            self.cam.MV_CC_DestroyHandle()
            self.cam = None
        MvCamera.MV_CC_Finalize()


# ============== Display Functions ==============
def monochrome_to_rgb(image):
    """Convert monochrome display image (height*3) to RGB format for display"""
    h, w = image.shape
    result = np.empty((h // 3, w, 3), dtype=np.uint8)
    result[:, :, 0] = image[::3, :]
    result[:, :, 1] = image[1::3, :]
    result[:, :, 2] = image[2::3, :]
    return result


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


class DisplayManager:
    """Manages projector display"""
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
        """Display LCD image on projector with 90 degree clockwise rotation"""
        mono_display = np.zeros((self.mono_height, self.display_width), dtype=np.uint8)
        assert lcd_image.shape == (LCD_WINDOW_HEIGHT, LCD_WINDOW_WIDTH)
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

    def render_points(self, points, selected_img=0):
        """Render multiple points on LCD"""
        self.lcd_image.fill(0)
        for x, y in points:
            if not np.isnan(x) and not np.isnan(y) and x >= 0 and y >= 0:
                if 0 <= x < LCD_WINDOW_WIDTH and 0 <= y < LCD_WINDOW_HEIGHT:
                    render_gaussian_point(self.lcd_image, x, y, sigma=GAUSSIAN_SIGMA, intensity=255)
        self.display_lcd_image(self.lcd_image, selected_img)

    def display_image(self, img, selected_img=0):
        """Display a pre-rendered image"""
        self.lcd_image = img.copy()
        self.display_lcd_image(self.lcd_image, selected_img)


def erode_roi(roi_mask, boundary_margin=ROI_BOUNDARY_MARGIN):
    """Erode ROI mask to create a margin from the boundary"""
    kernel_size = boundary_margin * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    eroded_mask = cv2.erode(roi_mask, kernel, iterations=1)
    return eroded_mask

# ============== Detection Functions ==============
def detect_all_points_in_image(image, roi_mask=None, threshold=50, min_area=100, max_area=400,
                                sigma1=1.5, sigma2=4.0, dog_threshold=None):
    
    centroids, anno, _ = extract_dots(image, min_area=30, max_area=200, k=1.2)
    # cv2.imwrite("debug/detected_dots.png", anno)
    if roi_mask is not None:
        filtered_centroids = []
        for cx, cy in centroids:     
                h, w = roi_mask.shape
                if 0 <= int(round(cy)) < h and 0 <= int(round(cx)) < w:
                    if roi_mask[int(round(cy)), int(round(cx))] > 128:
                        filtered_centroids.append((cx, cy))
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

    This is achieved by selecting patches where:
    - Even batches: even X index + even Y index (e.g., (0,0), (0,2), (2,0), (2,2))
    - Odd batches: odd X index + odd Y index (e.g., (1,1), (1,3), (3,1), (3,3))

    This ensures a minimum margin of one patch between any two points in the same batch.
    """
    if num_x % 2 != 0 or num_y % 2 != 0:
        raise ValueError(f"NUM_PATCHES_X ({num_x}) and NUM_PATCHES_Y ({num_y}) must be even")

    # Separate patches into two groups based on parity
    # even_patches: patches where both px and py are even -> (0,0), (0,2), (2,0), (2,2), ...
    # odd_patches: patches where both px and py are odd -> (1,1), (1,3), (3,1), (3,3), ...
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

    # Get max points in any patch from each group
    max_even = max((len(patch_points.get(idx, [])) for idx in even_patches), default=0)
    max_odd = max((len(patch_points.get(idx, [])) for idx in odd_patches), default=0)
    max_odd_even = max((len(patch_points.get(idx, [])) for idx in odd_even_patches), default=0)
    max_even_odd = max((len(patch_points.get(idx, [])) for idx in even_odd_patches), default=0)

    batches = []

    # Create batches alternating between even-even and odd-odd groups
    for point_num in range(max(max_even, max_odd, max_odd_even, max_even_odd)):
        # Even-even batch (patches at even x, even y positions)
        if point_num < max_even:
            batch = []
            for patch_idx in even_patches:
                pts = patch_points.get(patch_idx, [])
                if point_num < len(pts):
                    batch.append(pts[point_num])
            if batch:
                batches.append(batch)

        # Odd-odd batch (patches at odd x, odd y positions)
        if point_num < max_odd:
            batch = []
            for patch_idx in odd_patches:
                pts = patch_points.get(patch_idx, [])
                if point_num < len(pts):
                    batch.append(pts[point_num])
            if batch:
                batches.append(batch)
        
        # Odd-even batch (patches at odd x, even y positions)
        if point_num < max_odd_even:
            batch = []
            for patch_idx in odd_even_patches:
                pts = patch_points.get(patch_idx, [])
                if point_num < len(pts):
                    batch.append(pts[point_num])
            if batch:
                batches.append(batch)
        

        # Even-odd batch (patches at even x, odd y positions)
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


def _assign_one_to_one(idx_list, detected_pts, last_pos_dict, radius):
    """Greedy one-to-one assignment within gating radius.

    Returns:
        assignment: dict mapping idx -> detected point index (empty dict if no detections)
        mean_dx: mean x displacement (0.0 if no matches)
        mean_dy: mean y displacement (0.0 if no matches)
    """
    if detected_pts is None or len(detected_pts) == 0:
        return {}, 0.0, 0.0

    det = np.asarray(detected_pts, dtype=np.float32)  # (N,2)
    pairs = []
    umatched_idx = set()
    mean_dx = 0
    mean_dy = 0
    for idx in idx_list:
        lx, ly = last_pos_dict[idx]
        dx = det[:, 0] - lx
        dy = det[:, 1] - ly
        dist = np.sqrt(dx * dx + dy * dy)
        cand = np.where(dist <= radius)[0]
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
        mean_dx += det[j][0] - last_pos_dict[idx][0]
        mean_dy += det[j][1] - last_pos_dict[idx][1]
        assignment[idx] = j
    mean_dx /= len(used_idx) if len(used_idx) > 0 else 1
    mean_dy /= len(used_idx) if len(used_idx) > 0 else 1
    return assignment, mean_dx, mean_dy 


def lock_batch(camera, display_mgr, batch, proj_positions, last_detected, selected_img=0,
               max_tries=3, radius_seq=(40,), sleep_s=0.08):
    """
    Ensure every point in batch is detected and matched (one-to-one) before optimization.
    Returns (frame, detected_points, assignment) or (None, None, None) if failed.
    """
    idx_list = [idx for idx, *_ in batch]

    for attempt in range(max_tries):
        # render current batch
        pts = [(proj_positions[idx][0], proj_positions[idx][1]) for idx in idx_list]
        display_mgr.render_points(pts, selected_img)
        time.sleep(sleep_s)

        frame = camera.get_frame(timeout=300)
        if frame is None:
            continue

        detected = detect_all_points_in_image(frame)
        if len(detected) == 0:
            continue
        print(f"  [Lock] Attempt {attempt+1}/{max_tries}: Detected {len(detected)} points")
        # progressively loosen radius
        radius = radius_seq[0]
        assignment, _, _= _assign_one_to_one(idx_list, detected, last_detected, radius)
        
        if len(assignment) == len(batch):
            # update last_detected to lock state
            for idx in idx_list:
                j = assignment[idx]
                last_detected[idx] = (float(detected[j][0]), float(detected[j][1]))
            return frame, detected, assignment

    return None, None, None


def compute_batch_jacobians(camera, display_mgr, active_indices, proj_positions, last_detected,
                            converged_positions, selected_img=0, probe_step=1.0, lock_radius=50, sleep_s=0.08):
    """
    For each point i, estimate Jacobian J_i (2x2) where:
      [d_cam_x, d_cam_y]^T ≈ J_i * [d_lcd_x, d_lcd_y]^T
    using central differences (+1, -1 steps) for better accuracy.

    Args:
        active_indices: list of point indices that are still being optimized
        proj_positions: dict idx -> [px, py] current projector positions
        last_detected: dict idx -> (cx, cy) last detected camera positions
        converged_positions: dict idx -> (px, py) positions of converged points (rendered but not matched)

    Returns dict: idx -> J (2x2 matrix)
    """
    if len(active_indices) == 0:
        return {}

    # helper: render all points (converged + active with offset)
    def render_with_offset(dx, dy):
        pts = []
        # Add converged points (fixed positions)
        for idx, (px, py) in converged_positions.items():
            pts.append((px, py))
        # Add active points with offset
        for idx in active_indices:
            pts.append((proj_positions[idx][0] + dx, proj_positions[idx][1] + dy))
        display_mgr.render_points(pts, selected_img)
        time.sleep(sleep_s)
        return camera.get_frame(timeout=300)

    # +x probe
    frame_px = render_with_offset(probe_step, 0.0)
    if frame_px is None:
        return None
    det_px = detect_all_points_in_image(frame_px)
    asg_px, _, _ = _assign_one_to_one(active_indices, det_px, last_detected, radius=lock_radius)

    # -x probe
    frame_nx = render_with_offset(-probe_step, 0.0)
    if frame_nx is None:
        return None
    det_nx = detect_all_points_in_image(frame_nx)
    asg_nx, _, _ = _assign_one_to_one(active_indices, det_nx, last_detected, radius=lock_radius)

    # +y probe
    frame_py = render_with_offset(0.0, probe_step)
    if frame_py is None:
        return None
    det_py = detect_all_points_in_image(frame_py)
    asg_py, _, _ = _assign_one_to_one(active_indices, det_py, last_detected, radius=lock_radius)

    # -y probe
    frame_ny = render_with_offset(0.0, -probe_step)
    if frame_ny is None:
        return None
    det_ny = detect_all_points_in_image(frame_ny)
    asg_ny, _, _ = _assign_one_to_one(active_indices, det_ny, last_detected, radius=lock_radius)

    # Compute Jacobian using central differences: (f(x+h) - f(x-h)) / (2h)
    jac = {}
    for idx in active_indices:
        # dcam/dlcd_x using central difference
        if idx in asg_px and idx in asg_nx:
            cx_p = float(det_px[asg_px[idx]][0])
            cy_p = float(det_px[asg_px[idx]][1])
            cx_n = float(det_nx[asg_nx[idx]][0])
            cy_n = float(det_nx[asg_nx[idx]][1])
            dcam_dx = np.array([(cx_p - cx_n) / (2 * probe_step),
                                (cy_p - cy_n) / (2 * probe_step)], dtype=np.float32)
        elif idx in asg_px:
            # Fallback to forward difference
            cx0, cy0 = last_detected[idx]
            cx_p = float(det_px[asg_px[idx]][0])
            cy_p = float(det_px[asg_px[idx]][1])
            dcam_dx = np.array([(cx_p - cx0) / probe_step,
                                (cy_p - cy0) / probe_step], dtype=np.float32)
        elif idx in asg_nx:
            # Fallback to backward difference
            cx0, cy0 = last_detected[idx]
            cx_n = float(det_nx[asg_nx[idx]][0])
            cy_n = float(det_nx[asg_nx[idx]][1])
            dcam_dx = np.array([(cx0 - cx_n) / probe_step,
                                (cy0 - cy_n) / probe_step], dtype=np.float32)
        else:
            # Use default approximation (identity-like)
            dcam_dx = np.array([1.0, 0.0], dtype=np.float32)

        # dcam/dlcd_y using central difference
        if idx in asg_py and idx in asg_ny:
            cx_p = float(det_py[asg_py[idx]][0])
            cy_p = float(det_py[asg_py[idx]][1])
            cx_n = float(det_ny[asg_ny[idx]][0])
            cy_n = float(det_ny[asg_ny[idx]][1])
            dcam_dy = np.array([(cx_p - cx_n) / (2 * probe_step),
                                (cy_p - cy_n) / (2 * probe_step)], dtype=np.float32)
        elif idx in asg_py:
            cx0, cy0 = last_detected[idx]
            cx_p = float(det_py[asg_py[idx]][0])
            cy_p = float(det_py[asg_py[idx]][1])
            dcam_dy = np.array([(cx_p - cx0) / probe_step,
                                (cy_p - cy0) / probe_step], dtype=np.float32)
        elif idx in asg_ny:
            cx0, cy0 = last_detected[idx]
            cx_n = float(det_ny[asg_ny[idx]][0])
            cy_n = float(det_ny[asg_ny[idx]][1])
            dcam_dy = np.array([(cx0 - cx_n) / probe_step,
                                (cy0 - cy_n) / probe_step], dtype=np.float32)
        else:
            dcam_dy = np.array([0.0, 1.0], dtype=np.float32)

        # J is 2x2 where columns are dcam/dlcd_x and dcam/dlcd_y
        J = np.column_stack([dcam_dx, dcam_dy])
        jac[idx] = J

    print(f"  [Jacobian] computed for {len(jac)} active points using central differences (+1/-1)")

    return jac

def correct_batch_points(camera, display_mgr, batch, all_corrected, selected_img=0):
    """
    Batch correction using per-point Jacobian + damped Gauss-Newton (LM).
    Enforces full detect+match before starting (lock_batch).

    Features:
    - Jacobian computed using central differences (+1/-1 steps)
    - Jacobian recomputed every 10 iterations
    - Early stopping for individual points when error <= 0.3px
    - Converged points are still rendered but excluded from matching and Jacobian calculation
    """
    # ===== Tunables =====
    MAX_ITER = MAX_ITERATIONS
    MAX_STEP = 3.0          # LCD px/iter
    LAMBDA = 8.0            # LM damping (bigger => safer, smaller => faster)
    ALPHA = 0.3             # step scale
    LOCK_RADIUS = 20
    SLEEP_S = 0.08
    PROBE_STEP = 1.0
    JACOBIAN_RECOMPUTE_INTERVAL = 10  # Recompute Jacobian every N iterations
    EARLY_STOP_THRESHOLD = 0.3        # Stop updating point when error <= this value

    idx_list = [idx for idx, *_ in batch]

    # init positions
    proj_positions = {}
    target_positions = {}
    last_detected = {}

    for idx, ox, oy, px, py in batch:
        proj_positions[idx] = [float(px), float(py)]
        target_positions[idx] = (float(ox), float(oy))
        last_detected[idx] = (float(ox), float(oy))

    # Track active (still optimizing) and converged points
    active_indices = set(idx_list)
    converged_positions = {}  # idx -> (px, py) for converged points

    # ---- Pre-lock: must full match ----
    # First attempt with large radius since initial positions may be far from targets
    INITIAL_LOCK_RADIUS = 100
    frame0, det0, asg0 = lock_batch(camera, display_mgr, batch, proj_positions, last_detected,
                                    selected_img=selected_img, max_tries=5,
                                    radius_seq=(INITIAL_LOCK_RADIUS,), sleep_s=SLEEP_S)
    if frame0 is None:
        print("  [Batch] lock failed: cannot detect+match all points. Consider splitting this batch.")
        for idx in proj_positions:
            all_corrected[idx] = (proj_positions[idx][0], proj_positions[idx][1])
        return 0, None, []

    # Update last_detected with actual detected positions
    for idx in idx_list:
        j = asg0[idx]
        last_detected[idx] = (float(det0[j][0]), float(det0[j][1]))

    # ---- Per-point Jacobian estimation (at batch start) ----
    print("  [Batch] Computing initial Jacobian with central differences...")
    jac = compute_batch_jacobians(camera, display_mgr, list(active_indices), proj_positions, last_detected,
                                  converged_positions, selected_img=selected_img, probe_step=PROBE_STEP,
                                  lock_radius=LOCK_RADIUS, sleep_s=SLEEP_S)
    if jac is None or len(jac) == 0:
        print("  [Batch] Jacobian estimation failed. Split batch or increase separation.")
        for idx in proj_positions:
            all_corrected[idx] = (proj_positions[idx][0], proj_positions[idx][1])
        return 0, None, []

    final_frame = frame0.copy()
    final_errors = []

    # Helper function to render and detect only active points
    def render_and_detect_active():
        # Render all points: converged (fixed) + active (current positions)
        pts = []
        for idx, (px, py) in converged_positions.items():
            pts.append((px, py))
        for idx in active_indices:
            pts.append((proj_positions[idx][0], proj_positions[idx][1]))
        display_mgr.render_points(pts, selected_img)
        time.sleep(SLEEP_S)
        return camera.get_frame(timeout=300)

    # ---- Optimize ----
    for it in range(MAX_ITER):
        # Check if all points have converged
        if len(active_indices) == 0:
            print(f"    All points converged at iter {it+1}")
            break

        # Recompute Jacobian every JACOBIAN_RECOMPUTE_INTERVAL iterations
        if it > 0 and it % JACOBIAN_RECOMPUTE_INTERVAL == 0 and len(active_indices) > 0:
            print(f"  [Batch] Recomputing Jacobian at iteration {it+1} for {len(active_indices)} active points...")
            new_jac = compute_batch_jacobians(camera, display_mgr, list(active_indices), proj_positions, last_detected,
                                              converged_positions, selected_img=selected_img, probe_step=PROBE_STEP,
                                              lock_radius=LOCK_RADIUS, sleep_s=SLEEP_S)
            if new_jac is not None and len(new_jac) > 0:
                jac.update(new_jac)
                print(f"  [Batch] Jacobian recomputed for {len(new_jac)} points")

        # Render and capture
        frame = render_and_detect_active()
        if frame is None:
            print(f"  [Batch] frame capture failed at iter {it+1}.")
            break

        detected = detect_all_points_in_image(frame)
        if len(detected) == 0:
            print(f"  [Batch] no points detected at iter {it+1}.")
            continue

        # Match only active points
        assignment, _, _ = _assign_one_to_one(list(active_indices), detected, last_detected, radius=LOCK_RADIUS)

        if len(assignment) == 0:
            print(f"  [Batch] no matches at iter {it+1}.")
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

            # Update last_detected
            last_detected[idx] = (dx_cam, dy_cam)

            e = np.array([tx - dx_cam, ty - dy_cam], dtype=np.float32)
            err_dist = float(np.linalg.norm(e))
            max_err = max(max_err, err_dist)

            errs_this_iter.append((idx, dx_cam, dy_cam, tx, ty, float(e[0]), float(e[1]), err_dist))

            # Early stopping: if error <= threshold, mark as converged
            if err_dist <= EARLY_STOP_THRESHOLD:
                newly_converged.append(idx)
                converged_positions[idx] = (proj_positions[idx][0], proj_positions[idx][1])
                continue

            # Skip update if no Jacobian available
            if idx not in jac:
                continue

            J = jac[idx]

            # LM / damped Gauss-Newton: delta = (J^T J + λI)^-1 J^T e
            JTJ = J.T @ J
            A = JTJ + (LAMBDA * np.eye(2, dtype=np.float32))
            b = J.T @ e
            try:
                delta = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                continue

            # scale + clamp in LCD space
            step_x = float(np.clip(ALPHA * delta[0], -MAX_STEP, MAX_STEP))
            step_y = float(np.clip(ALPHA * delta[1], -MAX_STEP, MAX_STEP))
            proj_positions[idx][0] = float(np.clip(proj_positions[idx][0] + step_x, 0.0, LCD_WINDOW_WIDTH - 1.0))
            proj_positions[idx][1] = float(np.clip(proj_positions[idx][1] + step_y, 0.0, LCD_WINDOW_HEIGHT - 1.0))

        # Remove newly converged points from active set
        for idx in newly_converged:
            active_indices.discard(idx)
            if idx in jac:
                del jac[idx]

        if len(newly_converged) > 0:
            print(f"    {len(newly_converged)} points converged (err <= {EARLY_STOP_THRESHOLD}px), {len(active_indices)} still active")

        final_errors = errs_this_iter

        if (it % 5) == 0:
            print(f"  iter {it+1:3d}: active={len(active_indices)}/{len(batch)}, max_err={max_err:.3f}")

        if max_err < CONVERGENCE_THRESHOLD and len(active_indices) > 0:
            print(f"    Batch converged at iter {it+1}, max_err={max_err:.3f}px")
            break

    # Store corrected positions (both active and converged)
    for idx in idx_list:
        if idx in converged_positions:
            all_corrected[idx] = converged_positions[idx]
        else:
            all_corrected[idx] = (proj_positions[idx][0], proj_positions[idx][1])

    return it + 1, final_frame, final_errors

def visualize_error_vectors(frame, errors, batch_num, total_batches):
    """Create visualization image with error vectors drawn.

    Args:
        frame: Grayscale camera frame
        errors: List of (idx, detected_x, detected_y, target_x, target_y, error_x, error_y, error_dist)
        batch_num: Current batch number (1-indexed)
        total_batches: Total number of batches

    Returns:
        BGR visualization image
    """
    vis_image = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    for idx, detected_x, detected_y, target_x, target_y, error_x, error_y, error_dist in errors:
        # Green circle: detected position
        cv2.circle(vis_image, (int(detected_x), int(detected_y)), 6, (0, 255, 0), 2)

        # Red circle: target position
        cv2.circle(vis_image, (int(target_x), int(target_y)), 6, (0, 0, 255), 2)

        # Yellow arrow: error vector (from detected to target), scaled 3x for visibility
        arrow_scale = 3.0
        arrow_end_x = int(detected_x + error_x * arrow_scale)
        arrow_end_y = int(detected_y + error_y * arrow_scale)
        cv2.arrowedLine(vis_image,
                       (int(detected_x), int(detected_y)),
                       (arrow_end_x, arrow_end_y),
                       (0, 255, 255), 2, tipLength=0.3)

        # Draw error magnitude text
        text = f"{error_dist:.1f}"
        cv2.putText(vis_image, text,
                   (int(detected_x) + 8, int(detected_y) - 8),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

    # Add legend
    cv2.putText(vis_image, "Green: Detected | Red: Target | Yellow: Error (3x)", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Add statistics
    if len(errors) > 0:
        error_dists = [e[7] for e in errors]
        mean_err = np.mean(error_dists)
        max_err = np.max(error_dists)
        stats_text = f"Batch {batch_num}/{total_batches} | Points: {len(errors)} | Mean: {mean_err:.2f}px | Max: {max_err:.2f}px"
        cv2.putText(vis_image, stats_text, (10, vis_image.shape[0] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    return vis_image


def correct_single_point(camera, display_mgr, idx, target_x, target_y, initial_proj_x, initial_proj_y, selected_img=0):
    """Correct a single point using iterative camera feedback with PI control.

    Accounts for 90-degree clockwise rotation of LCD image.
    """
    # PI controller parameters
    KP = 0.5  # Proportional gain
    KI = 0.1  # Integral gain
    MAX_INTEGRAL = 10.0  # Anti-windup limit

    screen_width = SCREEN_BOTTOM_RIGHT_X - SCREEN_TOP_LEFT_X
    screen_height = SCREEN_BOTTOM_RIGHT_Y - SCREEN_TOP_LEFT_Y

    # Scale factors accounting for 90-degree clockwise rotation
    scale_cam_y_to_lcd_x = LCD_WINDOW_WIDTH / screen_height
    scale_cam_x_to_lcd_y = LCD_WINDOW_HEIGHT / screen_width

    proj_x = float(initial_proj_x)
    proj_y = float(initial_proj_y)
    last_detected_x = float(target_x)
    last_detected_y = float(target_y)

    # Integral error accumulator
    integral_x = 0.0
    integral_y = 0.0

    for iteration in range(MAX_ITERATIONS):
        display_mgr.render_points([(proj_x, proj_y)], selected_img)
        time.sleep(0.10)

        frame = camera.get_frame(timeout=300)
        if frame is None:
            continue

        detected_points = detect_all_points_in_image(frame, threshold=50, min_area=15, max_area=400)
        if len(detected_points) == 0:
            continue

        # Find nearest detected point to last known position
        detected_array = np.array(detected_points)
        distances = np.sqrt((detected_array[:, 0] - last_detected_x)**2 +
                           (detected_array[:, 1] - last_detected_y)**2)
        min_idx = np.argmin(distances)
        min_dist = distances[min_idx]

        search_radius = 200 if iteration < 10 else 100
        if min_dist > search_radius:
            continue

        detected_x, detected_y = detected_points[min_idx]
        last_detected_x = detected_x
        last_detected_y = detected_y

        # Calculate error in camera coordinates
        error_cam_x = target_x - detected_x
        error_cam_y = target_y - detected_y
        error_dist = np.sqrt(error_cam_x**2 + error_cam_y**2)

        # Convert camera error to LCD delta (accounting for 90-degree CW rotation)
        delta_lcd_x = error_cam_y * scale_cam_y_to_lcd_x
        delta_lcd_y = error_cam_x * scale_cam_x_to_lcd_y

        # Update integral with anti-windup
        integral_x += delta_lcd_x
        integral_y += delta_lcd_y
        integral_x = np.clip(integral_x, -MAX_INTEGRAL, MAX_INTEGRAL)
        integral_y = np.clip(integral_y, -MAX_INTEGRAL, MAX_INTEGRAL)

        # PI control
        total_delta_x = KP * delta_lcd_x + KI * integral_x
        total_delta_y = KP * delta_lcd_y + KI * integral_y

        new_proj_x = proj_x + total_delta_x
        new_proj_y = proj_y + total_delta_y
        new_proj_x = np.clip(new_proj_x, 0.0, float(LCD_WINDOW_WIDTH - 1))
        new_proj_y = np.clip(new_proj_y, 0.0, float(LCD_WINDOW_HEIGHT - 1))

        proj_x = new_proj_x
        proj_y = new_proj_y

        # Converge based on error distance
        if error_dist < CONVERGENCE_THRESHOLD:
            print(f"    Converged at iteration {iteration+1}, error={error_dist:.2f}px")
            break

    return proj_x, proj_y


# ============== Output Functions ==============
def save_corrected_csv(output_path, origin_dots, projector_dots, corrected, roi_mask):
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
            elif i < len(projector_dots) and projector_dots[i][0] >= 0:
                px, py = projector_dots[i]
                f.write(f"{px:.6f},{py:.6f}\n")
            else:
                f.write("-1.000000,-1.000000\n")

    print(f"Saved corrected positions to: {output_path}")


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
    roi_mask_valid = load_roi_mask(roi_mask_path)
    roi_mask_valid = erode_roi(roi_mask_valid, ROI_BOUNDARY_MARGIN + 20)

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

    all_batch_errors = []  # Collect all errors for final statistics

    for batch_num, batch in enumerate(batches):
        print(f"\nBatch {batch_num + 1}/{len(batches)} ({len(batch)} points)")

        # Correct all points in this batch
        iterations, final_frame, errors = correct_batch_points(camera, display_mgr, batch, all_corrected, selected_img=0)
        print(f"  Completed in {iterations} iterations")

        # Print error statistics for this batch
        if len(errors) > 0:
            error_dists = [e[7] for e in errors]
            mean_err = np.mean(error_dists)
            max_err = np.max(error_dists)
            print(f"  Error: mean={mean_err:.2f}px, max={max_err:.2f}px")
            all_batch_errors.extend(errors)

        # Display error vectors for every batch
        if final_frame is not None and len(errors) > 0:
            vis_image = visualize_error_vectors(final_frame, errors, batch_num + 1, len(batches))
            display_vis = cv2.resize(vis_image, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
            cv2.imshow("Camera", display_vis)
            cv2.waitKey(1)
        # sleep 0.1s between batches
        time.sleep(0.1)
    print(f"\nAll {len(batches)} batches corrected!")

    # Print overall error statistics
    if len(all_batch_errors) > 0:
        all_error_dists = [e[7] for e in all_batch_errors]
        all_error_x = [e[5] for e in all_batch_errors]
        all_error_y = [e[6] for e in all_batch_errors]
        print(f"\nOverall Error Statistics (Step 1):")
        print(f"  Total points: {len(all_batch_errors)}")
        print(f"  Error distance: mean={np.mean(all_error_dists):.3f}px, std={np.std(all_error_dists):.3f}px")
        print(f"  Error X: mean={np.mean(all_error_x):.3f}px, std={np.std(all_error_x):.3f}px")
        print(f"  Error Y: mean={np.mean(all_error_y):.3f}px, std={np.std(all_error_y):.3f}px")
        print(f"  Max error: {np.max(all_error_dists):.3f}px")

    # Save corrected positions and errors to CSV
    # Format: origin_x, origin_y, projector_x, projector_y, status
    # Status: -10 = outside ROI, -1 = missing point, 0 = error > 1px, 1 = error <= 1px
    corrected_errors_csv = os.path.join(output_dir, "corrected_positions_with_errors.csv")

    # Build error lookup dict from all_batch_errors
    error_dict = {}
    for e in all_batch_errors:
        idx, detected_x, detected_y, target_x, target_y, error_x, error_y, error_dist = e
        error_dict[idx] = error_dist

    # Build sets for quick lookup
    valid_indices = set(idx for idx, ox, oy, px, py in valid_points)
    missing_indices = set(idx for idx, ox, oy in missing_points)

    with open(corrected_errors_csv, 'w') as f:
        for idx, (ox, oy) in enumerate(origin_dots):
            # Check if point is in ROI
            if not is_point_in_roi_with_margin(ox, oy, roi_mask_valid):
                # Outside ROI: status = -10
                f.write(f"{ox:.6f},{oy:.6f},-1.000000,-1.000000,-10\n")
            elif idx in missing_indices:
                # Missing point: status = -1
                f.write(f"{ox:.6f},{oy:.6f},-1.000000,-1.000000,-1\n")
            elif idx in all_corrected:
                # Corrected point: check error
                px, py = all_corrected[idx]
                error_dist = error_dict.get(idx, 0.0)
                if error_dist > 1.0:
                    # Error > 1px: status = 0
                    f.write(f"{ox:.6f},{oy:.6f},{px:.6f},{py:.6f},0\n")
                else:
                    # Error <= 1px: status = 1
                    f.write(f"{ox:.6f},{oy:.6f},{px:.6f},{py:.6f},1\n")
            else:
                # Not in any category but in ROI - treat as missing
                f.write(f"{ox:.6f},{oy:.6f},-1.000000,-1.000000,-1\n")

    print(f"\nSaved corrected positions with errors to: {corrected_errors_csv}")
    print(f"  Status codes: -10=outside ROI, -1=missing, 0=error>1px, 1=error<=1px")

    # Capture final result and create marked image
    print("\nCapturing final result...")
    proj_points = [(all_corrected[idx][0], all_corrected[idx][1]) for idx, _, _, _, _ in valid_points]
    display_mgr.render_points(proj_points, selected_img=0)
    time.sleep(0.3)

    frame = camera.get_frame(timeout=500)
    if frame is None:
        print("Error: Failed to capture frame")
        camera.close()
        return

    # Create marked image: RED = error <= 1px, GREEN = error > 1px, BLUE = missing/unmatched
    marked_image = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    # Build error lookup dict from all_batch_errors
    error_lookup = {}
    for e in all_batch_errors:
        idx, detected_x, detected_y, target_x, target_y, error_x, error_y, error_dist = e
        error_lookup[idx] = error_dist

    # Draw valid points at target positions
    # RED = error <= 1px, GREEN = error > 1px
    high_error_count = 0
    low_error_count = 0
    for idx, ox, oy, px, py in valid_points:
        error_dist = error_lookup.get(idx, 0.0)
        if error_dist > 1.0:
            cv2.circle(marked_image, (int(ox), int(oy)), 5, (0, 255, 0), 2)  # Green for high error
            high_error_count += 1
        else:
            cv2.circle(marked_image, (int(ox), int(oy)), 5, (0, 0, 255), 2)  # Red for low error
            low_error_count += 1

    # Draw missing points (BLUE circles)
    for idx, ox, oy in missing_points:
        cv2.circle(marked_image, (int(ox), int(oy)), 5, (255, 0, 0), 2)  # Blue

    # Save marked image
    marked_image_path = os.path.join(output_dir, "step1_marked_points.png")
    cv2.imwrite(marked_image_path, marked_image)
    print(f"Saved marked image: {marked_image_path}")
    print(f"  RED circles: {low_error_count} points with error <= 1px")
    print(f"  GREEN circles: {high_error_count} points with error > 1px")
    print(f"  BLUE circles: {len(missing_points)} missing/unmatched points")

    # Display marked image
    display_marked = cv2.resize(marked_image, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
    cv2.putText(display_marked, f"RED(err<=1px)={low_error_count} | GREEN(err>1px)={high_error_count} | BLUE(missing)={len(missing_points)}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    cv2.putText(display_marked, "Press 'c' to continue to Step 2, 'q' to quit",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imshow("Camera", display_marked)

    # Save corrected valid points after Step 1
    valid_csv_path = os.path.join(output_dir, "step1_valid_corrected.csv")
    with open(valid_csv_path, 'w') as f:
        for idx, ox, oy, _, _ in valid_points:
            px, py = all_corrected[idx]
            f.write(f"{idx},{ox:.6f},{oy:.6f},{px:.6f},{py:.6f}\n")
    print(f"Saved {len(valid_points)} corrected valid points to: {valid_csv_path}")

    # print("\nPress 'c' to continue to Step 2, 'q' to quit")
    # while True:
    #     key = cv2.waitKey(100) & 0xFF
    #     if key == ord('q'):
    #         camera.close()
    #         cv2.destroyAllWindows()
    #         return
    #     elif key == ord('c'):
    #         break

    # ========== STEP 2: Estimate missing/error points using nearest neighbor interpolation ==========
    print("\n" + "=" * 60)
    print("STEP 2: Estimate Missing/Error Points (Nearest Neighbor Interpolation)")
    print("=" * 60)

    # Build arrays for interpolation
    cam_coordinates = np.array([(ox, oy) for ox, oy in origin_dots], dtype=np.float64)
    lcd_coordinates = np.zeros((len(origin_dots), 2), dtype=np.float64)
    dots_status = np.zeros(len(origin_dots), dtype=np.int64)

    # Fill in the data from Step 1 results
    for idx, (ox, oy) in enumerate(origin_dots):
        if not is_point_in_roi_with_margin(ox, oy, roi_mask_valid):
            dots_status[idx] = -10  # Out of ROI
            lcd_coordinates[idx] = [-1, -1]
        elif idx in all_corrected:
            lcd_coordinates[idx] = all_corrected[idx]
            error_dist = error_dict.get(idx, 0.0)
            dots_status[idx] = 1 if error_dist <= 1.0 else 0
        else:
            dots_status[idx] = -1  # Missing
            lcd_coordinates[idx] = [-1, -1]

    # Find good points (status=1)
    good_indices = np.where(dots_status == 1)[0]
    print(f"Good points for interpolation: {len(good_indices)}")

    # Find points that need estimation (status=0 or -1)
    needs_estimation = np.where((dots_status == 0) | (dots_status == -1))[0]
    print(f"Points needing estimation: {len(needs_estimation)}")

    if len(good_indices) >= 3 and len(needs_estimation) > 0:
        # Estimate positions using nearest neighbor interpolation
        estimated_points = []  # (idx, ox, oy, est_px, est_py)

        for idx in needs_estimation:
            coord = cam_coordinates[idx]

            # Find 3 nearest good neighbors
            dists = np.linalg.norm(cam_coordinates[good_indices] - coord, axis=1)
            nn_indices = np.argsort(dists)[:3]
            neighbors = good_indices[nn_indices]

            # Get vectors between neighbors in both coordinate spaces
            vector_lcd_a = lcd_coordinates[neighbors[0]] - lcd_coordinates[neighbors[1]]
            vector_cam_a = cam_coordinates[neighbors[0]] - cam_coordinates[neighbors[1]]
            vector_lcd_b = lcd_coordinates[neighbors[0]] - lcd_coordinates[neighbors[2]]
            vector_cam_b = cam_coordinates[neighbors[0]] - cam_coordinates[neighbors[2]]

            # Vector from first neighbor to the point we're estimating
            vector_cam_o = cam_coordinates[idx] - cam_coordinates[neighbors[0]]

            # Represent vector_cam_o as linear combination of vector_cam_a and vector_cam_b
            A = np.stack([vector_cam_a, vector_cam_b], axis=1)

            try:
                coeffs = np.linalg.lstsq(A, vector_cam_o, rcond=None)[0]
                vector_lcd_o = coeffs[0] * vector_lcd_a + coeffs[1] * vector_lcd_b

                # Clamp large correction vectors
                if np.linalg.norm(vector_lcd_o) > 30:
                    vector_lcd_o = vector_lcd_o / np.linalg.norm(vector_lcd_o) * 10

                est_lcd = lcd_coordinates[neighbors[0]] + vector_lcd_o
            except:
                # Fallback to mean of neighbors
                est_lcd = np.mean(lcd_coordinates[neighbors], axis=0)

            ox, oy = origin_dots[idx]
            estimated_points.append((idx, ox, oy, float(est_lcd[0]), float(est_lcd[1])))

        print(f"Estimated {len(estimated_points)} points using nearest neighbor interpolation")

        # ========== STEP 3: Correct estimated points using batch processing ==========
        print("\n" + "=" * 60)
        print("STEP 3: Correct Estimated Points (Batch Processing)")
        print("=" * 60)

        if len(estimated_points) > 0:
            # Assign estimated points to patches and create batches
            patch_points_est = assign_points_to_patches(estimated_points, patches)
            batches_est = create_batches(patch_points_est)

            print(f"Processing {len(batches_est)} batches with {len(estimated_points)} estimated points...")

            step3_errors = []
            for batch_num, batch in enumerate(batches_est):
                print(f"\nBatch {batch_num + 1}/{len(batches_est)} ({len(batch)} points)")

                iterations, final_frame, errors = correct_batch_points(camera, display_mgr, batch, all_corrected, selected_img=0)
                print(f"  Completed in {iterations} iterations")

                if len(errors) > 0:
                    error_dists = [e[7] for e in errors]
                    mean_err = np.mean(error_dists)
                    max_err = np.max(error_dists)
                    print(f"  Error: mean={mean_err:.2f}px, max={max_err:.2f}px")
                    step3_errors.extend(errors)

                if final_frame is not None and len(errors) > 0:
                    vis_image = visualize_error_vectors(final_frame, errors, batch_num + 1, len(batches_est))
                    display_vis = cv2.resize(vis_image, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
                    cv2.imshow("Camera", display_vis)
                    cv2.waitKey(1)

                time.sleep(0.1)

            print(f"\nAll {len(batches_est)} batches corrected!")

            # Print Step 3 statistics
            if len(step3_errors) > 0:
                step3_dists = [e[7] for e in step3_errors]
                print(f"\nStep 3 Error Statistics:")
                print(f"  Total points: {len(step3_errors)}")
                print(f"  Error distance: mean={np.mean(step3_dists):.3f}px, max={np.max(step3_dists):.3f}px")
    else:
        print("No points to estimate or not enough good points for interpolation.")

    # ========== STEP 4: Save outputs ==========
    print("\n" + "=" * 60)
    print("STEP 4: Save Outputs & Display Final Result")
    print("=" * 60)

    # Get output filename from origin_csv
    origin_basename = os.path.splitext(os.path.basename(origin_csv))[0]
    output_csv_path = os.path.join(output_dir, f"{origin_basename}.csv")
    output_img_path = os.path.join(output_dir, f"{origin_basename}.png")

    # Save corrected CSV
    save_corrected_csv(output_csv_path, origin_dots, projector_dots, all_corrected, roi_mask_valid)

    # Render output image
    output_img = render_output_image(output_img_path, all_corrected, origin_dots, roi_mask_valid)

    # Final statistics
    total_in_roi = sum(1 for ox, oy in origin_dots if is_point_in_roi_with_margin(ox, oy, roi_mask_valid))
    valid_corrected = len(all_corrected)

    print(f"\nFinal Statistics:")
    print(f"  Total origin dots: {len(origin_dots)}")
    print(f"  Dots in ROI: {total_in_roi}")
    print(f"  Valid corrected: {valid_corrected}")
    print(f"  Coverage: {valid_corrected}/{total_in_roi} ({100*valid_corrected/total_in_roi:.1f}%)")

    # Display final result on projector
    print("\nDisplaying final corrected points on projector...")
    display_mgr.display_image(output_img, selected_img=0)

    # Capture final result image
    time.sleep(0.5)
    final_frame = camera.get_frame(timeout=500)
    if final_frame is not None:
        final_marked = cv2.cvtColor(final_frame, cv2.COLOR_GRAY2BGR)
        for idx, (px, py) in all_corrected.items():
            ox, oy = origin_dots[idx]
            cv2.circle(final_marked, (int(ox), int(oy)), 4, (0, 255, 0), 1)

        final_marked_path = os.path.join(output_dir, f"{origin_basename}_final.png")
        cv2.imwrite(final_marked_path, final_marked)
        print(f"Saved final result: {final_marked_path}")

        display_final = cv2.resize(final_marked, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
        cv2.putText(display_final, f"Final: {valid_corrected} points corrected | Press 'q' to exit",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Camera", display_final)

    print("\nPress 'q' to exit, '1-4' to switch display position")

    selected_img = 0
    while True:
        key = cv2.waitKey(100) & 0xFF
        if key == ord('q'):
            break
        elif key in [ord('1'), ord('2'), ord('3'), ord('4')]:
            selected_img = key - ord('1')
            display_mgr.display_image(output_img, selected_img)
            print(f"Switched to img{selected_img+1} position")

    camera.close()
    cv2.destroyAllWindows()
    print("\nDone!")


if __name__ == "__main__":
    main()
