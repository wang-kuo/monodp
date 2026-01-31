# -- coding: utf-8 --
"""
Task 6 - Correct Projector Points

This script corrects projector dot positions using iterative camera feedback.

Inputs:
    - projector dot position csv file (e.g., debug/decoded_coordinates.csv)
    - ground truth dot position file (e.g., debug/origin.csv)
    - roi mask png file (e.g., debug/roi_mask.png)

Outputs:
    - corrected projector dots position (e.g., output/corrected_pos_img1.csv)
    - corrected output image (e.g., output/corrected_dots_illustrate.png)

Usage:
    python correct_projector_points.py [--projector CSV] [--origin CSV] [--roi PNG] [--output DIR]
"""

import sys
import os
import time
import argparse
import numpy as np
import cv2
from ctypes import *
from screeninfo import get_monitors

# Add the HiKvision SDK path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "vendor", "MvImport"))
from MvCameraControl_class import *

# ============== Constants ==============
CAMERA_WIDTH = 2448
CAMERA_HEIGHT = 2048
LCD_WINDOW_WIDTH = 765
LCD_WINDOW_HEIGHT = 640
DISPLAY_WIDTH = 1224
DISPLAY_HEIGHT = 1024

# Camera settings
DEFAULT_EXPOSURE = 50000.0  # 50ms
DEFAULT_GAIN = 22.0

# Display centers for img1-img4 on the monochrome display
IM_CENTERS = [(885, 385), (885, 1235), (1745, 385), (1745, 1235)]

# Gaussian kernel parameters
GAUSSIAN_SIGMA = 1.0

# Iteration parameters
MAX_ITERATIONS = 100
CONVERGENCE_THRESHOLD = 0.2  # pixels

# Number of patches to divide ROI into (8x8 = 64)
NUM_PATCHES_X = 8
NUM_PATCHES_Y = 8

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

    for i in range(-1, 2):
        for j in range(-1, 2):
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
    """Manages projector display (same method as test_display.py)"""
    def __init__(self, monitor):
        self.monitor = monitor
        self.display_width = monitor.width
        self.display_height = monitor.height
        self.mono_height = self.display_height * 3  # 1620
        self.lcd_image = np.zeros((LCD_WINDOW_HEIGHT, LCD_WINDOW_WIDTH), dtype=np.uint8)

        cv2.namedWindow("Projector", cv2.WINDOW_NORMAL)
        cv2.moveWindow("Projector", monitor.x, monitor.y)
        cv2.setWindowProperty("Projector", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def display_lcd_image(self, lcd_image, selected_img=0):
        """Display LCD image on projector with 90 degree clockwise rotation (like test_display.py)"""
        mono_display = np.zeros((self.mono_height, self.display_width), dtype=np.uint8)
        assert lcd_image.shape == (LCD_WINDOW_HEIGHT, LCD_WINDOW_WIDTH)
        # Rotate 90 degrees clockwise (same as test_display.py)
        rotated = cv2.rotate(lcd_image, cv2.ROTATE_90_CLOCKWISE)
        h, w = rotated.shape

        # Get center position
        center_x, center_y = IM_CENTERS[selected_img]

        # Calculate top-left position
        pos_x = center_x - w // 2
        pos_y = center_y - h // 2

        # Place the image
        if 0 <= pos_x and pos_x + w <= self.display_width and 0 <= pos_y and pos_y + h <= self.mono_height:
            mono_display[pos_y:pos_y + h, pos_x:pos_x + w] = rotated
        else:
            # Handle boundary cases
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
        """Render multiple points on LCD (no flip, same as test_display.py/render_image.py)"""
        self.lcd_image.fill(0)
        for x, y in points:
            if not np.isnan(x) and not np.isnan(y) and x >= 0 and y >= 0:
                if 0 <= x < LCD_WINDOW_WIDTH and 0 <= y < LCD_WINDOW_HEIGHT:
                    render_gaussian_point(self.lcd_image, x, y, sigma=GAUSSIAN_SIGMA, intensity=255)
        self.display_lcd_image(self.lcd_image, selected_img)

    def get_lcd_image(self):
        """Return current LCD image"""
        return self.lcd_image.copy()


# ============== Detection Functions ==============
def detect_all_points_in_image(image, threshold=50, min_area=15, max_area=400):
    """Detect all bright points in the image using blob detection."""
    smoothed = cv2.GaussianBlur(image.astype(np.float32), (5, 5), 1.5)

    img_mean = np.mean(smoothed)
    img_std = np.std(smoothed)
    adaptive_threshold = max(threshold, img_mean + 2 * img_std)

    _, binary = cv2.threshold(smoothed, adaptive_threshold, 255, cv2.THRESH_BINARY)
    binary = binary.astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detected_points = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = max(w, h) / max(min(w, h), 1)
        if aspect_ratio > 4:
            continue

        pad = 2
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(image.shape[1], x + w + pad)
        y2 = min(image.shape[0], y + h + pad)

        roi = image[y1:y2, x1:x2].astype(np.float32)
        bg = np.percentile(roi, 20)
        weights = np.maximum(0, roi - bg)
        total_weight = np.sum(weights)

        if total_weight < 10:
            continue

        y_idx, x_idx = np.mgrid[0:roi.shape[0], 0:roi.shape[1]]
        cx = np.sum(x_idx * weights) / total_weight + x1
        cy = np.sum(y_idx * weights) / total_weight + y1

        detected_points.append((cx, cy))

    return detected_points


def match_detected_to_targets(detected_points, target_positions, max_distance=100):
    """Match detected points to target positions using nearest neighbor."""
    if len(detected_points) == 0:
        return {}

    detected_array = np.array(detected_points)
    matches = {}

    for origin_idx, (tx, ty) in target_positions.items():
        distances = np.sqrt((detected_array[:, 0] - tx)**2 + (detected_array[:, 1] - ty)**2)
        min_idx = np.argmin(distances)
        min_dist = distances[min_idx]

        if min_dist < max_distance:
            matches[origin_idx] = detected_points[min_idx]

    return matches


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
    """Load ground truth camera positions from CSV file"""
    dots = []
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split(',')
                if len(parts) >= 2:
                    try:
                        x = int(float(parts[0]))
                        y = int(float(parts[1]))
                        dots.append((x, y))
                    except ValueError:
                        dots.append((0, 0))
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

    patches = []
    for py in range(num_y):
        for px in range(num_x):
            x1 = min_x + px * patch_width
            y1 = min_y + py * patch_height
            x2 = x1 + patch_width
            y2 = y1 + patch_height
            patches.append((x1, y1, x2, y2))

    return patches


def filter_valid_points(origin_dots, projector_dots, roi_mask):
    """Filter points that are within the valid ROI and have valid projector positions."""
    valid_points = []
    h, w = roi_mask.shape

    for i, (ox, oy) in enumerate(origin_dots):
        if not (0 <= ox < w and 0 <= oy < h):
            continue

        if roi_mask[int(oy), int(ox)] <= 128:
            continue

        if i >= len(projector_dots):
            continue

        px, py = projector_dots[i]
        # Skip invalid points (negative coordinates)
        if px < 0 or py < 0:
            continue

        valid_points.append((i, ox, oy, px, py))

    print(f"Filtered {len(valid_points)} valid points from {len(origin_dots)} total")
    return valid_points


def get_missing_target_points(origin_dots, projector_dots, roi_mask, corrected_indices):
    """Find target dots in ROI that don't have valid projector positions."""
    missing_points = []
    h, w = roi_mask.shape

    for i, (ox, oy) in enumerate(origin_dots):
        if not (0 <= ox < w and 0 <= oy < h):
            continue

        if roi_mask[int(oy), int(ox)] <= 128:
            continue

        # Skip if already corrected
        if i in corrected_indices:
            continue

        # Check if has invalid projector position
        if i < len(projector_dots):
            px, py = projector_dots[i]
            if px >= 0 and py >= 0:
                continue  # Has valid position, skip

        missing_points.append((i, ox, oy))

    print(f"Found {len(missing_points)} missing target points in ROI")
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


def create_batches(patch_points):
    """Create batches where each batch has one point from each patch."""
    max_points = max(len(pts) for pts in patch_points.values()) if patch_points else 0

    batches = []
    for batch_num in range(max_points):
        batch = []
        for patch_idx in range(len(patch_points)):
            pts = patch_points[patch_idx]
            if batch_num < len(pts):
                batch.append(pts[batch_num])
        if batch:
            batches.append(batch)

    print(f"Created {len(batches)} batches")
    return batches


# ============== Correction Functions ==============
def correct_batch(camera, display_mgr, batch, all_corrected, patches=None, selected_img=0):
    """Correct one batch of points (up to 64 points, one from each patch)."""
    screen_width = SCREEN_BOTTOM_RIGHT_X - SCREEN_TOP_LEFT_X
    screen_height = SCREEN_BOTTOM_RIGHT_Y - SCREEN_TOP_LEFT_Y
    scale_cam_to_lcd_x = LCD_WINDOW_WIDTH / screen_width
    scale_cam_to_lcd_y = LCD_WINDOW_HEIGHT / screen_height

    point_states = {}
    for idx, ox, oy, px, py in batch:
        point_states[idx] = {
            'proj_x': px,
            'proj_y': py,
            'target_x': ox,
            'target_y': oy,
            'last_detected_x': ox,
            'last_detected_y': oy,
            'converged': False,
            'error': float('nan')
        }

    for iteration in range(MAX_ITERATIONS):
        active_count = sum(1 for s in point_states.values() if not s['converged'])
        if active_count == 0:
            break

        proj_points = [(s['proj_x'], s['proj_y']) for s in point_states.values()]
        display_mgr.render_points(proj_points, selected_img)
        time.sleep(0.10)

        frame = camera.get_frame(timeout=300)
        if frame is None:
            continue

        detected_points = detect_all_points_in_image(frame, threshold=50, min_area=15, max_area=400)
        if len(detected_points) == 0:
            continue

        expected_positions = {idx: (s['last_detected_x'], s['last_detected_y'])
                            for idx, s in point_states.items() if not s['converged']}

        search_radius = 150 if iteration < 5 else 80
        matches = match_detected_to_targets(detected_points, expected_positions, max_distance=search_radius)

        max_correction = 0.0

        for idx, state in point_states.items():
            if state['converged']:
                continue

            if idx not in matches:
                continue

            detected_x, detected_y = matches[idx]
            state['last_detected_x'] = detected_x
            state['last_detected_y'] = detected_y

            error_x = state['target_x'] - detected_x
            error_y = state['target_y'] - detected_y
            error_dist = np.sqrt(error_x**2 + error_y**2)
            state['error'] = error_dist

            if error_dist > 20:
                damping = 0.8
            elif error_dist > 5:
                damping = 0.6
            else:
                damping = 0.5

            new_proj_x = state['proj_x'] + error_x * scale_cam_to_lcd_x * damping
            new_proj_y = state['proj_y'] + error_y * scale_cam_to_lcd_y * damping
            new_proj_x = np.clip(new_proj_x, 0, LCD_WINDOW_WIDTH - 1)
            new_proj_y = np.clip(new_proj_y, 0, LCD_WINDOW_HEIGHT - 1)

            correction = np.sqrt((new_proj_x - state['proj_x'])**2 +
                                (new_proj_y - state['proj_y'])**2)
            max_correction = max(max_correction, correction)

            if correction < CONVERGENCE_THRESHOLD:
                state['converged'] = True

            state['proj_x'] = new_proj_x
            state['proj_y'] = new_proj_y

        # Display progress
        if iteration % 10 == 0 or iteration == MAX_ITERATIONS - 1:
            display_img = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            for idx, state in point_states.items():
                tx, ty = int(state['target_x']), int(state['target_y'])
                cv2.circle(display_img, (tx, ty), 3, (0, 0, 255), 1)
            display_img = cv2.resize(display_img, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
            cv2.putText(display_img, f"Batch iter {iteration+1}/{MAX_ITERATIONS} | MaxCorr: {max_correction:.3f}px",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("Camera", display_img)
            cv2.waitKey(1)

        if max_correction < CONVERGENCE_THRESHOLD and iteration > 0:
            print(f"    Early stop at iteration {iteration+1}, max_correction={max_correction:.4f}")
            break

    converged_count = 0
    for idx, state in point_states.items():
        all_corrected[idx] = (state['proj_x'], state['proj_y'])
        if state['converged']:
            converged_count += 1

    return converged_count


def correct_single_point(camera, display_mgr, idx, target_x, target_y, initial_proj_x, initial_proj_y, selected_img=0):
    """Correct a single point that was missing a valid projector position."""
    screen_width = SCREEN_BOTTOM_RIGHT_X - SCREEN_TOP_LEFT_X
    screen_height = SCREEN_BOTTOM_RIGHT_Y - SCREEN_TOP_LEFT_Y
    scale_cam_to_lcd_x = LCD_WINDOW_WIDTH / screen_width
    scale_cam_to_lcd_y = LCD_WINDOW_HEIGHT / screen_height

    proj_x = initial_proj_x
    proj_y = initial_proj_y
    last_detected_x = target_x
    last_detected_y = target_y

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

        error_x = target_x - detected_x
        error_y = target_y - detected_y
        error_dist = np.sqrt(error_x**2 + error_y**2)

        if error_dist > 20:
            damping = 0.8
        elif error_dist > 5:
            damping = 0.6
        else:
            damping = 0.5

        new_proj_x = proj_x + error_x * scale_cam_to_lcd_x * damping
        new_proj_y = proj_y + error_y * scale_cam_to_lcd_y * damping
        new_proj_x = np.clip(new_proj_x, 0, LCD_WINDOW_WIDTH - 1)
        new_proj_y = np.clip(new_proj_y, 0, LCD_WINDOW_HEIGHT - 1)

        correction = np.sqrt((new_proj_x - proj_x)**2 + (new_proj_y - proj_y)**2)

        proj_x = new_proj_x
        proj_y = new_proj_y

        if correction < CONVERGENCE_THRESHOLD:
            print(f"    Point {idx} converged at iteration {iteration+1}")
            break

    return proj_x, proj_y


# ============== Output Functions ==============
def save_corrected_csv(output_path, origin_dots, projector_dots, corrected, roi_mask):
    """Save corrected positions to CSV. Points outside ROI are marked as (-1, -1)."""
    h, w = roi_mask.shape

    with open(output_path, 'w') as f:
        for i in range(len(origin_dots)):
            ox, oy = origin_dots[i]

            # Check if point is in ROI
            in_roi = (0 <= ox < w and 0 <= oy < h and roi_mask[int(oy), int(ox)] > 128)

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
    h, w = roi_mask.shape

    valid_count = 0
    for i, (ox, oy) in enumerate(origin_dots):
        in_roi = (0 <= ox < w and 0 <= oy < h and roi_mask[int(oy), int(ox)] > 128)
        if not in_roi:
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
    parser = argparse.ArgumentParser(description="Correct projector dot positions")
    parser.add_argument("--projector", type=str, default="debug/decoded_coordinates.csv",
                       help="Projector dot position CSV file")
    parser.add_argument("--origin", type=str, default="debug/origin_dots.csv",
                       help="Ground truth dot position CSV file")
    parser.add_argument("--roi", type=str, default="debug/roi_mask.png",
                       help="ROI mask PNG file")
    parser.add_argument("--output", type=str, default="output",
                       help="Output directory")
    args = parser.parse_args()

    print("=" * 60)
    print("Task 6 - Correct Projector Points")
    print("=" * 60)

    base_dir = os.path.dirname(__file__)

    projector_csv = os.path.join(base_dir, args.projector)
    origin_csv = os.path.join(base_dir, args.origin)
    roi_mask_path = os.path.join(base_dir, args.roi)
    output_dir = os.path.join(base_dir, args.output)

    os.makedirs(output_dir, exist_ok=True)

    output_csv = os.path.join(output_dir, "corrected_pos_img1.csv")
    output_img = os.path.join(output_dir, "corrected_dots_illustrate.png")

    # Load data
    projector_dots = load_projector_dots(projector_csv)
    origin_dots = load_origin_dots(origin_csv)
    roi_mask = load_roi_mask(roi_mask_path)

    if roi_mask is None:
        print("Error: ROI mask is required!")
        return

    # Filter valid points
    valid_points = filter_valid_points(origin_dots, projector_dots, roi_mask)
    if len(valid_points) == 0:
        print("Error: No valid points found!")
        return

    # Get patches and assign points
    patches = get_patch_boundaries(roi_mask, NUM_PATCHES_X, NUM_PATCHES_Y)
    patch_points = assign_points_to_patches(valid_points, patches)

    # Create batches
    batches = create_batches(patch_points)
    print(f"\nTotal batches to process: {len(batches)}")

    # Setup display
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

    # Warm up
    print("Warming up camera...")
    for _ in range(5):
        camera.get_frame(timeout=100)

    # Create camera window
    cv2.namedWindow("Camera", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Camera", DISPLAY_WIDTH, DISPLAY_HEIGHT)

    print("\nPress 'c' to start correction, 'q' to quit")

    # Preview
    while True:
        frame = camera.get_frame(timeout=200)
        if frame is not None:
            display_img = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            for ox, oy in origin_dots:
                if 0 <= ox < roi_mask.shape[1] and 0 <= oy < roi_mask.shape[0]:
                    if roi_mask[int(oy), int(ox)] > 128:
                        cv2.circle(display_img, (int(ox), int(oy)), 2, (0, 0, 255), 1)
            display_img = cv2.resize(display_img, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
            cv2.putText(display_img, f"Valid points: {len(valid_points)} | Press 'c' to start",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("Camera", display_img)

        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            camera.close()
            cv2.destroyAllWindows()
            return
        elif key == ord('c'):
            break

    # ========== STEP 1: Process batches ==========
    print("\n" + "=" * 60)
    print("STEP 1: Batch correction (64 patches)")
    print(f"Processing {len(batches)} batches, {len(valid_points)} total points")
    print("=" * 60)

    all_corrected = {}
    total_converged = 0
    start_time = time.time()

    for batch_num, batch in enumerate(batches):
        print(f"\nBatch {batch_num + 1}/{len(batches)}: {len(batch)} points")

        converged = correct_batch(camera, display_mgr, batch, all_corrected, patches=patches, selected_img=0)
        total_converged += converged

        elapsed = time.time() - start_time
        print(f"  Converged: {converged}/{len(batch)}, Total progress: {len(all_corrected)}/{len(valid_points)}")

    # ========== STEP 2: Handle missing points ==========
    print("\n" + "=" * 60)
    print("STEP 2: Correct missing target points")
    print("=" * 60)

    missing_points = get_missing_target_points(origin_dots, projector_dots, roi_mask, set(all_corrected.keys()))

    if len(missing_points) > 0:
        print(f"Processing {len(missing_points)} missing points one by one...")

        # Use center of projector image as initial position
        initial_proj_x = LCD_WINDOW_WIDTH / 2
        initial_proj_y = LCD_WINDOW_HEIGHT / 2

        for i, (idx, ox, oy) in enumerate(missing_points):
            print(f"  Point {i+1}/{len(missing_points)} (idx={idx}): target=({ox}, {oy})")

            px, py = correct_single_point(
                camera, display_mgr, idx, ox, oy,
                initial_proj_x, initial_proj_y, selected_img=0
            )
            all_corrected[idx] = (px, py)
            print(f"    Corrected to projector=({px:.2f}, {py:.2f})")
    else:
        print("No missing points to correct.")

    # ========== STEP 3: Save outputs ==========
    print("\n" + "=" * 60)
    print("STEP 3: Save outputs")
    print("=" * 60)

    total_time = time.time() - start_time
    print(f"Total points corrected: {len(all_corrected)}")
    print(f"Total time: {total_time:.1f}s")

    # Save corrected CSV
    save_corrected_csv(output_csv, origin_dots, projector_dots, all_corrected, roi_mask)

    # Render output image
    render_output_image(output_img, all_corrected, origin_dots, roi_mask)

    # Show final result
    print("\nDisplaying final corrected points...")
    final_proj_points = list(all_corrected.values())
    display_mgr.render_points(final_proj_points, selected_img=0)

    print("Press 'q' to exit")
    while True:
        frame = camera.get_frame(timeout=200)
        if frame is not None:
            display_img = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            # Draw ground truth (red circles)
            for ox, oy in origin_dots:
                if 0 <= ox < roi_mask.shape[1] and 0 <= oy < roi_mask.shape[0]:
                    if roi_mask[int(oy), int(ox)] > 128:
                        cv2.circle(display_img, (int(ox), int(oy)), 3, (0, 0, 255), 1)
            display_img = cv2.resize(display_img, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
            cv2.putText(display_img, f"Corrected {len(all_corrected)} points | RED=Ground Truth | Press 'q' to exit",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("Camera", display_img)

        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    camera.close()
    cv2.destroyAllWindows()
    print("\nDone!")


if __name__ == "__main__":
    main()
