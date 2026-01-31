# -- coding: utf-8 --
"""
Calibration Task 5 - Camera-Projector Pixel-to-Pixel Calibration

This script performs pixel-to-pixel calibration between camera and projector LCD screen.
- Original point info is in ./point_info (ncc_matches.csv for depth 0, 01_remap_depth*.csv for other depths)
- Projector LCD screen img1-img4, effective area is a 640 pixel diameter circle in center
- Camera exposure: 50ms, gain: 22
- Gaussian subpixel rendering (sigma=1, 3x3 kernel)
- Iterative calibration (up to 50 iterations per point, or iteration change < 0.2 pixels)
- Gray code calibration for pixel-to-pixel mapping

Camera screen position in camera coordinates:
  top_left: (413, 339), bottom_right: (1672, 1991)
"""

import sys
import os
import threading
import time
import tkinter as tk
from tkinter import ttk
import numpy as np
import cv2
from PIL import Image, ImageTk
from screeninfo import get_monitors
from ctypes import *
import pandas as pd

# Add the HiKvision SDK path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "vendor", "MvImport"))
from MvCameraControl_class import *  # noqa

# ============== Constants ==============
CAMERA_WIDTH = 2448
CAMERA_HEIGHT = 2048
LCD_WINDOW_WIDTH = 765
LCD_WINDOW_HEIGHT = 640
DISPLAY_WIDTH = 1224
DISPLAY_HEIGHT = 1024

DEFAULT_EXPOSURE = 50000.0  # 50ms in microseconds (updated from 10ms per Task 5)
DEFAULT_GAIN = 22.0

# Camera screen position in camera coordinates (from Task 5)
SCREEN_TOP_LEFT_X = 413
SCREEN_TOP_LEFT_Y = 339
SCREEN_BOTTOM_RIGHT_X = 1672
SCREEN_BOTTOM_RIGHT_Y = 1991

# Effective display area - 640 pixel diameter circle
EFFECTIVE_RADIUS = 320
EFFECTIVE_CENTER_X = LCD_WINDOW_WIDTH // 2  # 382.5 -> 382
EFFECTIVE_CENTER_Y = LCD_WINDOW_HEIGHT // 2  # 320

# Gaussian kernel parameters
GAUSSIAN_SIGMA = 1.0
GAUSSIAN_KERNEL_SIZE = 3

# Calibration parameters (updated per Task 5)
MAX_ITERATIONS = 50  # Reduced from 100 per Task 5
CONVERGENCE_THRESHOLD = 0.2  # pixels - early stop when iteration change < 0.2
MAX_CALIBRATION_POINTS = None  # Calibrate ALL points within effective area (None = no limit)

# Gray code calibration parameters
GRAY_CODE_BITS_X = 10  # For 765 width, need ceil(log2(765)) = 10 bits
GRAY_CODE_BITS_Y = 10  # For 640 height, need ceil(log2(640)) = 10 bits

# Display centers for img1-img4 on the monochrome display
IM_CENTERS = [(885, 385), (885, 1235), (1745, 385), (1745, 1235)]


# ============== Gray Code Functions ==============
def generate_gray_code(n_bits):
    """Generate Gray code sequence for n bits"""
    if n_bits == 0:
        return [0]

    # Generate Gray code recursively
    smaller = generate_gray_code(n_bits - 1)
    result = smaller + [x | (1 << (n_bits - 1)) for x in reversed(smaller)]
    return result


def binary_to_gray(n):
    """Convert binary number to Gray code"""
    return n ^ (n >> 1)


def gray_to_binary(gray):
    """Convert Gray code to binary number"""
    n = gray
    mask = n >> 1
    while mask:
        n ^= mask
        mask >>= 1
    return n


def create_gray_code_pattern(width, height, bit_index, direction='x', inverse=False):
    """
    Create a Gray code pattern for projector display.

    Args:
        width, height: Pattern dimensions
        bit_index: Which bit of Gray code (0 = LSB, higher = MSB)
        direction: 'x' for vertical stripes, 'y' for horizontal stripes
        inverse: If True, invert the pattern (for robust decoding)

    Returns:
        Binary pattern image (0 or 255)
    """
    pattern = np.zeros((height, width), dtype=np.uint8)

    if direction == 'x':
        for x in range(width):
            gray_code = binary_to_gray(x)
            bit_value = (gray_code >> bit_index) & 1
            if inverse:
                bit_value = 1 - bit_value
            if bit_value:
                pattern[:, x] = 255
    else:  # direction == 'y'
        for y in range(height):
            gray_code = binary_to_gray(y)
            bit_value = (gray_code >> bit_index) & 1
            if inverse:
                bit_value = 1 - bit_value
            if bit_value:
                pattern[y, :] = 255

    return pattern


def decode_gray_code_position(captured_patterns, n_bits, threshold=128):
    """
    Decode pixel position from captured Gray code patterns.

    Args:
        captured_patterns: List of captured images for each bit
        n_bits: Number of bits used
        threshold: Threshold for binary decision

    Returns:
        Decoded position map
    """
    h, w = captured_patterns[0].shape[:2]
    position_map = np.zeros((h, w), dtype=np.int32)

    for bit_idx, pattern in enumerate(captured_patterns):
        # Convert to binary based on threshold
        binary = (pattern > threshold).astype(np.int32)
        position_map |= (binary << bit_idx)

    # Convert Gray code to binary position
    result = np.zeros_like(position_map)
    for y in range(h):
        for x in range(w):
            result[y, x] = gray_to_binary(position_map[y, x])

    return result


# ============== Effective Area Detection ==============
def detect_effective_display_area(camera, display_mgr, selected_img=0):
    """
    Detect the actual effective display area by displaying a white screen
    and capturing with the camera.

    Returns:
        (top_left_x, top_left_y, bottom_right_x, bottom_right_y) in camera coordinates
    """
    # Display white screen
    display_mgr.display_white_screen(selected_img)
    time.sleep(0.3)  # Wait for display to stabilize

    # Capture image
    frame = camera.get_frame(timeout=500)
    if frame is None:
        print("Warning: Could not capture frame for effective area detection")
        return None

    # Find bright region (the projected white area)
    # Apply threshold to find the white region
    _, binary = cv2.threshold(frame, 50, 255, cv2.THRESH_BINARY)

    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        print("Warning: No bright region detected")
        return None

    # Find the largest contour (should be the projected area)
    largest_contour = max(contours, key=cv2.contourArea)

    # Get bounding rectangle
    x, y, w, h = cv2.boundingRect(largest_contour)

    # Return coordinates
    effective_area = (x, y, x + w, y + h)
    print(f"Detected effective display area: top_left=({x}, {y}), bottom_right=({x+w}, {y+h})")

    return effective_area


def is_point_in_effective_area(cam_x, cam_y, effective_area):
    """
    Check if a camera coordinate is within the effective display area.

    Args:
        cam_x, cam_y: Camera coordinates
        effective_area: (top_left_x, top_left_y, bottom_right_x, bottom_right_y)

    Returns:
        True if point is within effective area
    """
    if effective_area is None:
        # Fall back to predefined screen position from Task 5
        return (SCREEN_TOP_LEFT_X <= cam_x <= SCREEN_BOTTOM_RIGHT_X and
                SCREEN_TOP_LEFT_Y <= cam_y <= SCREEN_BOTTOM_RIGHT_Y)

    tl_x, tl_y, br_x, br_y = effective_area
    return tl_x <= cam_x <= br_x and tl_y <= cam_y <= br_y


# ============== Camera-Projector Coordinate Mapping ==============
def camera_to_projector_with_calibration(cam_x, cam_y, homography=None, effective_area=None):
    """
    Convert camera coordinates to projector LCD coordinates using calibration.

    If homography is available (from Gray code calibration), use it.
    Otherwise, fall back to linear scaling based on effective area.

    Args:
        cam_x, cam_y: Camera coordinates
        homography: 3x3 homography matrix (if available)
        effective_area: (top_left_x, top_left_y, bottom_right_x, bottom_right_y)

    Returns:
        (lcd_x, lcd_y): Projector LCD coordinates
    """
    if homography is not None:
        # Use homography transformation
        pt = np.array([[[cam_x, cam_y]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, homography)
        return transformed[0, 0, 0], transformed[0, 0, 1]

    # Fall back to linear scaling
    if effective_area is not None:
        tl_x, tl_y, br_x, br_y = effective_area
    else:
        # Use predefined screen position from Task 5
        tl_x, tl_y = SCREEN_TOP_LEFT_X, SCREEN_TOP_LEFT_Y
        br_x, br_y = SCREEN_BOTTOM_RIGHT_X, SCREEN_BOTTOM_RIGHT_Y

    # Map camera coordinates to LCD coordinates
    scale_x = LCD_WINDOW_WIDTH / (br_x - tl_x)
    scale_y = LCD_WINDOW_HEIGHT / (br_y - tl_y)

    lcd_x = (cam_x - tl_x) * scale_x
    lcd_y = (cam_y - tl_y) * scale_y

    return lcd_x, lcd_y


# ============== Gaussian Subpixel Rendering ==============
def render_gaussian_point(img, center_x, center_y, sigma=1.0, intensity=255):
    """
    Render a Gaussian subpixel point on the image.

    Args:
        img: Grayscale image (numpy array)
        center_x, center_y: Float coordinates of point center
        sigma: Gaussian sigma (1 pixel)
        intensity: Maximum intensity value

    Returns:
        Modified image with Gaussian point rendered
    """
    h, w = img.shape[:2]

    # Calculate the 3x3 kernel center pixels
    cx_int = int(round(center_x))
    cy_int = int(round(center_y))

    # Calculate subpixel offset
    dx = center_x - cx_int
    dy = center_y - cy_int

    # Generate 3x3 Gaussian weights based on distance from subpixel center
    for i in range(-1, 2):
        for j in range(-1, 2):
            px = cx_int + j
            py = cy_int + i

            if 0 <= px < w and 0 <= py < h:
                # Distance from this pixel center to the subpixel point center
                dist_x = (px - center_x)
                dist_y = (py - center_y)
                dist_sq = dist_x ** 2 + dist_y ** 2

                # Gaussian weight
                weight = np.exp(-dist_sq / (2 * sigma ** 2))

                # Apply intensity
                pixel_value = int(intensity * weight)
                img[py, px] = max(img[py, px], pixel_value)

    return img


def create_gaussian_kernel_image(center_x, center_y, width, height, sigma=1.0, intensity=255):
    """
    Create an image with a single Gaussian point rendered.
    """
    img = np.zeros((height, width), dtype=np.uint8)
    return render_gaussian_point(img, center_x, center_y, sigma, intensity)


# ============== Display Functions ==============
class MonochromeDisplay:
    @staticmethod
    def monochrome_to_rgb(image):
        """Convert monochrome display image (height*3) to RGB format for display"""
        h, w = image.shape
        scaled_image = np.zeros((h // 3, w, 3), dtype=np.uint8)
        scaled_image[:, :, 0] = image[::3, :]    # R
        scaled_image[:, :, 1] = image[1::3, :]   # G
        scaled_image[:, :, 2] = image[2::3, :]   # B
        return scaled_image

    @staticmethod
    def create_blank_display(width, height):
        """Create blank monochrome display image (height * 3)"""
        return np.zeros((height * 3, width), dtype=np.uint8)

    @staticmethod
    def create_white_display(width, height):
        """Create white monochrome display image (height * 3)"""
        return np.ones((height * 3, width), dtype=np.uint8) * 255


# ============== Camera Class ==============
class HiKCamera:
    def __init__(self):
        self.cam = None
        self.device_list = None
        self.is_grabbing = False
        self.frame_out = None
        self.width = CAMERA_WIDTH
        self.height = CAMERA_HEIGHT

    def initialize(self):
        MvCamera.MV_CC_Initialize()
        return self.enum_devices()

    def enum_devices(self):
        self.device_list = MV_CC_DEVICE_INFO_LIST()
        tlayer_type = MV_GIGE_DEVICE | MV_USB_DEVICE
        ret = MvCamera.MV_CC_EnumDevices(tlayer_type, self.device_list)
        if ret != 0 or self.device_list.nDeviceNum == 0:
            return False
        print(f"Found {self.device_list.nDeviceNum} device(s)")
        return True

    def open(self, device_index=0, exposure=DEFAULT_EXPOSURE, gain=DEFAULT_GAIN, trigger_mode=False):
        if self.device_list is None or device_index >= self.device_list.nDeviceNum:
            return False

        self.cam = MvCamera()
        st_device = cast(self.device_list.pDeviceInfo[device_index],
                         POINTER(MV_CC_DEVICE_INFO)).contents

        ret = self.cam.MV_CC_CreateHandle(st_device)
        if ret != 0:
            return False

        ret = self.cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
        if ret != 0:
            self.cam.MV_CC_DestroyHandle()
            return False

        if st_device.nTLayerType == MV_GIGE_DEVICE:
            packet_size = self.cam.MV_CC_GetOptimalPacketSize()
            if int(packet_size) > 0:
                self.cam.MV_CC_SetIntValue("GevSCPSPacketSize", packet_size)

        # Set trigger mode
        if trigger_mode:
            self.cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_ON)
            self.cam.MV_CC_SetEnumValue("TriggerSource", 7)  # Software trigger
        else:
            self.cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)

        # Set exposure and gain
        self.cam.MV_CC_SetEnumValue("ExposureAuto", 0)
        self.cam.MV_CC_SetFloatValue("ExposureTime", float(exposure))
        self.cam.MV_CC_SetEnumValue("GainAuto", 0)
        self.cam.MV_CC_SetFloatValue("Gain", float(gain))

        # Get actual resolution
        st_int = MVCC_INTVALUE_EX()
        memset(byref(st_int), 0, sizeof(MVCC_INTVALUE_EX))
        ret = self.cam.MV_CC_GetIntValueEx("Width", st_int)
        self.width = st_int.nCurValue if ret == 0 else CAMERA_WIDTH
        ret = self.cam.MV_CC_GetIntValueEx("Height", st_int)
        self.height = st_int.nCurValue if ret == 0 else CAMERA_HEIGHT

        print(f"Camera opened: {self.width}x{self.height}")
        print(f"Exposure: {exposure} us, Gain: {gain} dB")

        self.frame_out = MV_FRAME_OUT()
        memset(byref(self.frame_out), 0, sizeof(self.frame_out))
        return True

    def start_grabbing(self):
        if self.cam is None:
            return False
        ret = self.cam.MV_CC_StartGrabbing()
        self.is_grabbing = (ret == 0)
        return self.is_grabbing

    def software_trigger(self):
        """Send software trigger command"""
        if self.cam is None:
            return False
        ret = self.cam.MV_CC_SetCommandValue("TriggerSoftware")
        return ret == 0

    def get_frame(self, timeout=1000):
        if not self.is_grabbing:
            return None

        ret = self.cam.MV_CC_GetImageBuffer(self.frame_out, timeout)
        if ret != 0 or self.frame_out.pBufAddr is None:
            return None

        n_width = self.frame_out.stFrameInfo.nWidth
        n_height = self.frame_out.stFrameInfo.nHeight
        n_frame_len = self.frame_out.stFrameInfo.nFrameLen
        en_pixel_type = self.frame_out.stFrameInfo.enPixelType

        p_data = (c_ubyte * n_frame_len)()
        cdll.msvcrt.memcpy(byref(p_data), self.frame_out.pBufAddr, n_frame_len)

        if en_pixel_type == PixelType_Gvsp_Mono8:
            image = np.frombuffer(p_data, dtype=np.uint8).reshape(n_height, n_width)
        elif en_pixel_type in (PixelType_Gvsp_Mono10, PixelType_Gvsp_Mono12):
            image = np.frombuffer(p_data, dtype=np.uint16).reshape(n_height, n_width)
            image = (image / 16).astype(np.uint8)
        else:
            image = np.frombuffer(p_data, dtype=np.uint8)[:n_width * n_height].reshape(n_height, n_width)

        self.cam.MV_CC_FreeImageBuffer(self.frame_out)
        return image

    def stop_grabbing(self):
        if self.cam and self.is_grabbing:
            self.cam.MV_CC_StopGrabbing()
            self.is_grabbing = False

    def close(self):
        if self.cam:
            self.stop_grabbing()
            self.cam.MV_CC_CloseDevice()
            self.cam.MV_CC_DestroyHandle()
            self.cam = None
        MvCamera.MV_CC_Finalize()


# ============== Point Detection ==============
def detect_point_centroid(image, search_region=None, threshold_method='adaptive'):
    """
    Detect the centroid of a bright point in the image using weighted centroid method.

    Args:
        image: Grayscale image
        search_region: Optional tuple (x, y, w, h) to limit search area
        threshold_method: 'fixed' or 'adaptive'

    Returns:
        (x, y) centroid coordinates, or None if no point found
    """
    if search_region is not None:
        x, y, w, h = search_region
        roi = image[y:y+h, x:x+w].copy()
        offset_x, offset_y = x, y
    else:
        roi = image.copy()
        offset_x, offset_y = 0, 0

    # Apply threshold to find bright regions
    if threshold_method == 'adaptive':
        # Use adaptive thresholding based on image statistics
        mean_val = np.mean(roi)
        std_val = np.std(roi)
        threshold = max(50, mean_val + 2 * std_val)
        _, binary = cv2.threshold(roi, threshold, 255, cv2.THRESH_BINARY)
    else:
        # Fixed threshold
        _, binary = cv2.threshold(roi, 50, 255, cv2.THRESH_BINARY)

    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        # Try with lower threshold if no contours found
        _, binary = cv2.threshold(roi, 30, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

    # Find the contour with highest mean intensity
    best_contour = None
    best_intensity = 0

    for contour in contours:
        # Filter by area - ignore very large contours (noise) or very small ones
        area = cv2.contourArea(contour)
        if area < 1 or area > 10000:
            continue

        mask = np.zeros_like(roi)
        cv2.drawContours(mask, [contour], -1, 255, -1)
        mean_intensity = cv2.mean(roi, mask=mask)[0]
        if mean_intensity > best_intensity:
            best_intensity = mean_intensity
            best_contour = contour

    if best_contour is None:
        return None

    # Calculate weighted centroid using image moments
    mask = np.zeros_like(roi)
    cv2.drawContours(mask, [best_contour], -1, 255, -1)

    # Expand mask slightly for weighted centroid
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)

    # Calculate weighted centroid
    weighted_roi = roi.astype(np.float32) * (mask > 0).astype(np.float32)
    total_weight = np.sum(weighted_roi)

    if total_weight < 1:
        return None

    y_coords, x_coords = np.mgrid[0:roi.shape[0], 0:roi.shape[1]]
    centroid_x = np.sum(x_coords * weighted_roi) / total_weight + offset_x
    centroid_y = np.sum(y_coords * weighted_roi) / total_weight + offset_y

    return (centroid_x, centroid_y)


def detect_gaussian_point_subpixel(image, initial_x=None, initial_y=None, search_radius=50):
    """
    Detect a Gaussian point with subpixel accuracy using 2D Gaussian fitting.

    Args:
        image: Grayscale image
        initial_x, initial_y: Optional initial position estimate
        search_radius: Search radius around initial position

    Returns:
        (x, y) subpixel centroid coordinates, or None if not found
    """
    h, w = image.shape[:2]

    # Define search region
    if initial_x is not None and initial_y is not None:
        x1 = max(0, int(initial_x - search_radius))
        y1 = max(0, int(initial_y - search_radius))
        x2 = min(w, int(initial_x + search_radius))
        y2 = min(h, int(initial_y + search_radius))
        roi = image[y1:y2, x1:x2].copy()
        offset_x, offset_y = x1, y1
    else:
        roi = image.copy()
        offset_x, offset_y = 0, 0

    # Find the brightest region
    roi_float = roi.astype(np.float32)

    # Apply slight Gaussian blur to reduce noise
    roi_smooth = cv2.GaussianBlur(roi_float, (3, 3), 0.5)

    # Find peak location
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(roi_smooth)

    if max_val < 30:  # Too dim
        return None

    peak_x, peak_y = max_loc

    # Extract region around peak for subpixel refinement
    region_size = 7
    rx1 = max(0, peak_x - region_size)
    ry1 = max(0, peak_y - region_size)
    rx2 = min(roi.shape[1], peak_x + region_size + 1)
    ry2 = min(roi.shape[0], peak_y + region_size + 1)

    region = roi_float[ry1:ry2, rx1:rx2]

    # Calculate weighted centroid for subpixel accuracy
    y_coords, x_coords = np.mgrid[0:region.shape[0], 0:region.shape[1]]

    # Use intensity as weight (subtract background)
    weights = np.maximum(0, region - np.min(region))
    total_weight = np.sum(weights)

    if total_weight < 1:
        return None

    subpixel_x = np.sum(x_coords * weights) / total_weight + rx1 + offset_x
    subpixel_y = np.sum(y_coords * weights) / total_weight + ry1 + offset_y

    return (subpixel_x, subpixel_y)


# ============== Data Loading ==============
def load_point_data(point_info_dir):
    """
    Load all point data from CSV files.

    Returns:
        dict with 'depth_0' for ncc_matches.csv left camera coords,
        and 'depth_XXX' for each depth file
    """
    data = {}

    # Load ncc_matches.csv - depth 0 (left camera coordinates)
    ncc_path = os.path.join(point_info_dir, "ncc_matches.csv")
    if os.path.exists(ncc_path):
        df = pd.read_csv(ncc_path)
        # Extract left camera x, y coordinates
        data['depth_000'] = df[['left_x', 'left_y']].values
        print(f"Loaded {len(data['depth_000'])} points from ncc_matches.csv (depth 0)")

    # Load depth files
    depth_files = [f for f in os.listdir(point_info_dir) if f.startswith('01_remap_depth') and f.endswith('.csv')]
    depth_files.sort()

    for depth_file in depth_files:
        depth_value = depth_file.replace('01_remap_depth', '').replace('.csv', '')
        depth_path = os.path.join(point_info_dir, depth_file)

        try:
            depth_data = np.loadtxt(depth_path, delimiter=',')
            data[f'depth_{depth_value}'] = depth_data
            print(f"Loaded {len(depth_data)} points from {depth_file}")
        except Exception as e:
            print(f"Error loading {depth_file}: {e}")

    return data


def camera_to_projector_coords(cam_x, cam_y, img_index=0, effective_area=None, homography=None,
                                decoded_x=None, decoded_y=None):
    """
    Convert camera coordinates to projector LCD coordinates.

    Uses Gray code lookup table for accurate pixel-to-pixel mapping.
    Falls back to homography or linear scaling if lookup table not available.

    Args:
        cam_x, cam_y: Camera coordinates
        img_index: Which image position (0-3)
        effective_area: Detected effective area (top_left_x, top_left_y, bottom_right_x, bottom_right_y)
        homography: Homography matrix from Gray code calibration (backup)
        decoded_x: Gray code decoded X mapping table
        decoded_y: Gray code decoded Y mapping table

    Returns:
        (lcd_x, lcd_y): Projector LCD coordinates
    """
    # Priority 1: Use Gray code lookup table with bilinear interpolation
    if decoded_x is not None and decoded_y is not None and effective_area is not None:
        tl_x, tl_y, br_x, br_y = effective_area

        # Convert to ROI coordinates (float for subpixel precision)
        roi_x = cam_x - tl_x
        roi_y = cam_y - tl_y

        # Bounds check with margin for interpolation
        if 0 <= roi_x < decoded_x.shape[1] - 1 and 0 <= roi_y < decoded_x.shape[0] - 1:
            # Bilinear interpolation for subpixel accuracy
            x0 = int(roi_x)
            y0 = int(roi_y)
            x1 = x0 + 1
            y1 = y0 + 1

            # Interpolation weights
            wx = roi_x - x0
            wy = roi_y - y0

            # Interpolate LCD x coordinate
            lcd_x = (decoded_x[y0, x0] * (1 - wx) * (1 - wy) +
                     decoded_x[y0, x1] * wx * (1 - wy) +
                     decoded_x[y1, x0] * (1 - wx) * wy +
                     decoded_x[y1, x1] * wx * wy)

            # Interpolate LCD y coordinate
            lcd_y = (decoded_y[y0, x0] * (1 - wx) * (1 - wy) +
                     decoded_y[y0, x1] * wx * (1 - wy) +
                     decoded_y[y1, x0] * (1 - wx) * wy +
                     decoded_y[y1, x1] * wx * wy)

            return lcd_x, lcd_y
        elif 0 <= roi_x < decoded_x.shape[1] and 0 <= roi_y < decoded_x.shape[0]:
            # Edge case: use nearest neighbor
            roi_x_int = int(round(roi_x))
            roi_y_int = int(round(roi_y))
            roi_x_int = min(roi_x_int, decoded_x.shape[1] - 1)
            roi_y_int = min(roi_y_int, decoded_x.shape[0] - 1)
            return float(decoded_x[roi_y_int, roi_x_int]), float(decoded_y[roi_y_int, roi_x_int])

    # Priority 2: Use homography transformation
    if homography is not None:
        pt = np.array([[[cam_x, cam_y]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, homography)
        return transformed[0, 0, 0], transformed[0, 0, 1]

    # Priority 3: Fall back to linear scaling
    if effective_area is not None:
        tl_x, tl_y, br_x, br_y = effective_area
    else:
        # Predefined screen position from Task 5
        tl_x, tl_y = SCREEN_TOP_LEFT_X, SCREEN_TOP_LEFT_Y
        br_x, br_y = SCREEN_BOTTOM_RIGHT_X, SCREEN_BOTTOM_RIGHT_Y

    # Map camera coordinates to LCD coordinates
    screen_width = br_x - tl_x
    screen_height = br_y - tl_y

    scale_x = LCD_WINDOW_WIDTH / screen_width
    scale_y = LCD_WINDOW_HEIGHT / screen_height

    lcd_x = (cam_x - tl_x) * scale_x
    lcd_y = (cam_y - tl_y) * scale_y

    return lcd_x, lcd_y


def is_in_effective_area(lcd_x, lcd_y):
    """
    Check if the LCD coordinates are within the effective display area
    (640 pixel diameter circle in center).
    """
    dx = lcd_x - EFFECTIVE_CENTER_X
    dy = lcd_y - EFFECTIVE_CENTER_Y
    return (dx ** 2 + dy ** 2) <= EFFECTIVE_RADIUS ** 2


# ============== Main Application ==============
class CalibrationApp:
    def __init__(self):
        self.camera = HiKCamera()
        self.camera_running = False

        self.monitors = get_monitors()
        self.display_id = 1 if len(self.monitors) > 1 else 0

        self.point_data = None
        self.current_depth = 'depth_000'
        self.depth_list = []

        self.selected_img = 0  # img1-img4 (0-3)

        # Calibration state
        self.is_calibrating = False
        self.calibration_thread = None
        self.current_point_idx = 0
        self.total_points = 0

        # Camera-Projector calibration data (Task 5)
        self.effective_area = None  # Detected effective display area in camera coords
        self.homography = None  # Homography matrix from Gray code calibration
        self.decoded_x = None  # Gray code decoded X mapping table
        self.decoded_y = None  # Gray code decoded Y mapping table
        self.use_gray_code = False  # Whether to use Gray code calibration

        # Calibration results
        # Structure: {depth_key: [(original_cam_x, original_cam_y, calibrated_lcd_x, calibrated_lcd_y), ...]}
        self.calibration_results = {}

        self.running = True
        self.photo_image = None

        self.display_window = "Projector Display"

        # Preview state
        self.preview_running = False
        self.preview_cam = None

        self.create_ui()

    def create_ui(self):
        self.root = tk.Tk()
        self.root.title("Calibration Task 5 - Camera-Projector Pixel-to-Pixel Calibration")
        self.root.geometry("1600x900")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        main_frame = ttk.Frame(self.root, padding="5")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Left side - Camera preview
        left_frame = ttk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        cam_frame = ttk.LabelFrame(left_frame, text="Camera Preview (1224x1024)", padding="5")
        cam_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        self.camera_canvas = tk.Canvas(cam_frame, width=DISPLAY_WIDTH, height=DISPLAY_HEIGHT, bg="gray20")
        self.camera_canvas.pack(pady=5)

        self.cam_info_var = tk.StringVar(value="Load data and start calibration")
        ttk.Label(cam_frame, textvariable=self.cam_info_var).pack(pady=2)

        # Right side - Controls
        right_frame = ttk.Frame(main_frame, width=400)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=5)
        right_frame.pack_propagate(False)

        # Data loading
        data_frame = ttk.LabelFrame(right_frame, text="Data Loading", padding="10")
        data_frame.pack(fill=tk.X, pady=5)

        ttk.Button(data_frame, text="Load Point Data from ./point_info",
                   command=self.load_data).pack(fill=tk.X, pady=2)

        self.data_info_var = tk.StringVar(value="No data loaded")
        ttk.Label(data_frame, textvariable=self.data_info_var).pack(pady=2)

        # Depth selection
        depth_frame = ttk.LabelFrame(right_frame, text="Depth Selection", padding="10")
        depth_frame.pack(fill=tk.X, pady=5)

        ttk.Label(depth_frame, text="Select Depth:").pack(side=tk.LEFT)
        self.depth_var = tk.StringVar(value="depth_000")
        self.depth_combo = ttk.Combobox(depth_frame, textvariable=self.depth_var, state="readonly", width=15)
        self.depth_combo.pack(side=tk.LEFT, padx=5)
        self.depth_combo.bind("<<ComboboxSelected>>", self.on_depth_change)

        # Image position selection
        img_frame = ttk.LabelFrame(right_frame, text="Image Position Selection", padding="10")
        img_frame.pack(fill=tk.X, pady=5)

        self.img_var = tk.IntVar(value=1)
        for i in range(4):
            ttk.Radiobutton(img_frame, text=f"img{i+1}", variable=self.img_var,
                           value=i+1, command=self.on_img_change).pack(side=tk.LEFT, padx=10)

        # Display settings
        display_frame = ttk.LabelFrame(right_frame, text="Display Settings", padding="10")
        display_frame.pack(fill=tk.X, pady=5)

        ttk.Label(display_frame, text="Display ID:").grid(row=0, column=0, sticky="w")
        self.display_var = tk.IntVar(value=self.display_id)
        ttk.Spinbox(display_frame, from_=0, to=len(self.monitors)-1,
                    textvariable=self.display_var, width=5).grid(row=0, column=1, padx=5)

        # Camera settings
        camera_frame = ttk.LabelFrame(right_frame, text="Camera Settings", padding="10")
        camera_frame.pack(fill=tk.X, pady=5)

        ttk.Label(camera_frame, text="Exposure: 50ms (50000us)").pack(anchor="w")
        ttk.Label(camera_frame, text="Gain: 22 dB").pack(anchor="w")

        # Calibration options
        options_frame = ttk.LabelFrame(right_frame, text="Calibration Options", padding="10")
        options_frame.pack(fill=tk.X, pady=5)

        self.gray_code_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(options_frame, text="Use Gray Code Calibration",
                        variable=self.gray_code_var,
                        command=self.on_gray_code_toggle).pack(anchor="w")

        ttk.Label(options_frame, text="Max iterations: 50").pack(anchor="w")
        ttk.Label(options_frame, text="Convergence: 0.2 px").pack(anchor="w")

        # Test controls
        test_frame = ttk.LabelFrame(right_frame, text="Test & Preview", padding="10")
        test_frame.pack(fill=tk.X, pady=5)

        self.test_btn = ttk.Button(test_frame, text="Test Single Point",
                                   command=self.test_single_point)
        self.test_btn.pack(fill=tk.X, pady=2)

        self.preview_btn = ttk.Button(test_frame, text="Preview Camera",
                                      command=self.toggle_preview)
        self.preview_btn.pack(fill=tk.X, pady=2)

        test_point_frame = ttk.Frame(test_frame)
        test_point_frame.pack(fill=tk.X, pady=2)
        ttk.Label(test_point_frame, text="Point Index:").pack(side=tk.LEFT)
        self.test_point_var = tk.IntVar(value=0)
        ttk.Spinbox(test_point_frame, from_=0, to=5184, textvariable=self.test_point_var,
                   width=8).pack(side=tk.LEFT, padx=5)

        self.test_center_btn = ttk.Button(test_frame, text="Test Center Point",
                                          command=self.test_center_display)
        self.test_center_btn.pack(fill=tk.X, pady=2)

        # Calibration controls
        calib_frame = ttk.LabelFrame(right_frame, text="Calibration", padding="10")
        calib_frame.pack(fill=tk.X, pady=5)

        self.start_btn = ttk.Button(calib_frame, text="Start Calibration",
                                    command=self.start_calibration)
        self.start_btn.pack(fill=tk.X, pady=2)

        self.stop_btn = ttk.Button(calib_frame, text="Stop Calibration",
                                   command=self.stop_calibration, state=tk.DISABLED)
        self.stop_btn.pack(fill=tk.X, pady=2)

        # Progress
        progress_frame = ttk.Frame(calib_frame)
        progress_frame.pack(fill=tk.X, pady=5)

        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(progress_frame, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill=tk.X, pady=2)

        self.progress_label_var = tk.StringVar(value="Ready")
        ttk.Label(progress_frame, textvariable=self.progress_label_var).pack()

        # Batch calibration
        batch_frame = ttk.LabelFrame(right_frame, text="Batch Calibration", padding="10")
        batch_frame.pack(fill=tk.X, pady=5)

        self.batch_btn = ttk.Button(batch_frame, text="Calibrate All Depths",
                                    command=self.start_batch_calibration)
        self.batch_btn.pack(fill=tk.X, pady=2)

        self.batch_info_var = tk.StringVar(value="")
        ttk.Label(batch_frame, textvariable=self.batch_info_var).pack(pady=2)

        # Save results
        save_frame = ttk.LabelFrame(right_frame, text="Save Results", padding="10")
        save_frame.pack(fill=tk.X, pady=5)

        ttk.Button(save_frame, text="Save Current Depth Results",
                   command=self.save_current_depth_results).pack(fill=tk.X, pady=2)

        ttk.Button(save_frame, text="Save All Results",
                   command=self.save_all_results).pack(fill=tk.X, pady=2)

        # Status
        status_frame = ttk.LabelFrame(right_frame, text="Status", padding="10")
        status_frame.pack(fill=tk.X, pady=5)

        self.status_var = tk.StringVar(value="Ready - Load data to begin")
        status_label = ttk.Label(status_frame, textvariable=self.status_var,
                                font=("TkDefaultFont", 9), wraplength=350)
        status_label.pack(pady=5)

    def load_data(self):
        """Load point data from ./point_info directory"""
        point_info_dir = os.path.join(os.path.dirname(__file__), "point_info")

        if not os.path.exists(point_info_dir):
            self.status_var.set("Error: ./point_info directory not found")
            return

        self.point_data = load_point_data(point_info_dir)

        if not self.point_data:
            self.status_var.set("Error: No data loaded")
            return

        # Update depth list
        self.depth_list = sorted(self.point_data.keys())
        self.depth_combo['values'] = self.depth_list
        if self.depth_list:
            self.depth_combo.set(self.depth_list[0])
            self.current_depth = self.depth_list[0]

        # Update info
        total_depths = len(self.depth_list)
        points_per_depth = len(self.point_data.get(self.depth_list[0], []))
        self.data_info_var.set(f"Loaded: {total_depths} depths, {points_per_depth} points each")
        self.status_var.set("Data loaded successfully. Select depth and start calibration.")

    def on_depth_change(self, event=None):
        self.current_depth = self.depth_var.get()
        self.status_var.set(f"Selected depth: {self.current_depth}")

    def on_img_change(self):
        self.selected_img = self.img_var.get() - 1
        self.status_var.set(f"Selected image position: img{self.selected_img + 1}")

    def on_gray_code_toggle(self):
        """Toggle Gray code calibration option"""
        self.use_gray_code = self.gray_code_var.get()
        if self.use_gray_code:
            self.status_var.set("Gray code calibration enabled - will run before point calibration")
        else:
            self.status_var.set("Gray code calibration disabled - using linear mapping")

    def toggle_preview(self):
        """Toggle camera preview mode"""
        if hasattr(self, 'preview_running') and self.preview_running:
            self.preview_running = False
            self.preview_btn.config(text="Preview Camera")
            if hasattr(self, 'preview_cam') and self.preview_cam:
                self.preview_cam.close()
            return

        # Start preview
        self.preview_running = True
        self.preview_btn.config(text="Stop Preview")

        self.preview_thread = threading.Thread(target=self.preview_loop, daemon=True)
        self.preview_thread.start()

    def preview_loop(self):
        """Camera preview loop"""
        self.preview_cam = HiKCamera()
        if not self.preview_cam.initialize():
            self.update_status("Camera initialization failed")
            self.preview_running = False
            return

        if not self.preview_cam.open(0, DEFAULT_EXPOSURE, DEFAULT_GAIN, trigger_mode=False):
            self.update_status("Camera open failed")
            self.preview_running = False
            return

        if not self.preview_cam.start_grabbing():
            self.update_status("Camera start failed")
            self.preview_running = False
            return

        while self.preview_running and self.running:
            frame = self.preview_cam.get_frame(timeout=500)
            if frame is not None:
                self.display_camera_frame_preview(frame)
            time.sleep(0.03)

        self.preview_cam.close()
        self.root.after(0, lambda: self.preview_btn.config(text="Preview Camera"))

    def display_camera_frame_preview(self, frame):
        """Display camera frame on canvas (preview mode)"""
        # Scale to display size
        scaled = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

        # Convert to color for visualization
        if len(scaled.shape) == 2:
            display = cv2.cvtColor(scaled, cv2.COLOR_GRAY2BGR)
        else:
            display = scaled.copy()

        # Draw center crosshair
        cx, cy = DISPLAY_WIDTH // 2, DISPLAY_HEIGHT // 2
        cv2.line(display, (cx - 20, cy), (cx + 20, cy), (0, 255, 0), 1)
        cv2.line(display, (cx, cy - 20), (cx, cy + 20), (0, 255, 0), 1)

        # Update canvas in main thread
        rgb_frame = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)

        def update():
            try:
                pil_image = Image.fromarray(rgb_frame)
                self.photo_image = ImageTk.PhotoImage(image=pil_image)
                self.camera_canvas.delete("all")
                self.camera_canvas.create_image(0, 0, anchor=tk.NW, image=self.photo_image)
            except Exception:
                pass

        self.root.after(0, update)

    def test_center_display(self):
        """Test display by showing a bright point at LCD center"""
        display_id = self.display_var.get()
        if display_id >= len(self.monitors):
            self.status_var.set("Invalid display ID")
            return

        m = self.monitors[display_id]
        display_width, display_height = m.width, m.height

        # Create monochrome display image
        mono_image = MonochromeDisplay.create_blank_display(display_width, display_height)

        # LCD center coordinates
        lcd_center_x = LCD_WINDOW_WIDTH / 2  # 382.5
        lcd_center_y = LCD_WINDOW_HEIGHT / 2  # 320

        self.status_var.set(f"Displaying center point at LCD ({lcd_center_x:.1f}, {lcd_center_y:.1f})")

        # Create LCD image with a bright cross at center (more visible than single point)
        lcd_image = np.zeros((LCD_WINDOW_HEIGHT, LCD_WINDOW_WIDTH), dtype=np.uint8)

        # Draw a bright cross at center
        cx, cy = int(lcd_center_x), int(lcd_center_y)
        cv2.line(lcd_image, (cx - 50, cy), (cx + 50, cy), 255, 3)
        cv2.line(lcd_image, (cx, cy - 50), (cx, cy + 50), 255, 3)
        cv2.circle(lcd_image, (cx, cy), 20, 255, 2)
        cv2.circle(lcd_image, (cx, cy), 5, 255, -1)

        # Also add corner markers to see the boundary
        cv2.rectangle(lcd_image, (10, 10), (50, 50), 255, 2)  # top-left
        cv2.rectangle(lcd_image, (LCD_WINDOW_WIDTH-50, 10), (LCD_WINDOW_WIDTH-10, 50), 255, 2)  # top-right
        cv2.rectangle(lcd_image, (10, LCD_WINDOW_HEIGHT-50), (50, LCD_WINDOW_HEIGHT-10), 255, 2)  # bottom-left
        cv2.rectangle(lcd_image, (LCD_WINDOW_WIDTH-50, LCD_WINDOW_HEIGHT-50), (LCD_WINDOW_WIDTH-10, LCD_WINDOW_HEIGHT-10), 255, 2)  # bottom-right

        # Draw effective area circle (radius 320)
        cv2.circle(lcd_image, (cx, cy), EFFECTIVE_RADIUS, 128, 1)

        print(f"LCD image shape before rotation: {lcd_image.shape}")  # Should be (640, 765)

        # Rotate 90 degrees clockwise for display
        rotated = cv2.rotate(lcd_image, cv2.ROTATE_90_CLOCKWISE)

        print(f"LCD image shape after rotation: {rotated.shape}")  # Should be (765, 640)

        # Place on display at selected image position
        center = IM_CENTERS[self.selected_img]
        print(f"Image center on display: {center}")

        # The rotated image is 640 wide and 765 tall
        rot_h, rot_w = rotated.shape[:2]

        x = center[0] - rot_w // 2
        y = center[1] - rot_h // 2

        print(f"Placing at x={x}, y={y}, size={rot_w}x{rot_h}")

        # Ensure we don't go out of bounds
        y_end = min(y + rot_h, mono_image.shape[0])
        x_end = min(x + rot_w, mono_image.shape[1])
        y_start = max(0, y)
        x_start = max(0, x)

        src_y_start = y_start - y if y < 0 else 0
        src_x_start = x_start - x if x < 0 else 0

        mono_image[y_start:y_end, x_start:x_end] = rotated[src_y_start:src_y_start+(y_end-y_start),
                                                           src_x_start:src_x_start+(x_end-x_start)]

        # Convert to RGB for display
        display_image = MonochromeDisplay.monochrome_to_rgb(mono_image)

        # Show on projector
        cv2.namedWindow(self.display_window, cv2.WINDOW_NORMAL)
        cv2.moveWindow(self.display_window, m.x, m.y)
        cv2.setWindowProperty(self.display_window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow(self.display_window, display_image)
        cv2.waitKey(1)

        self.status_var.set(f"Center point displayed on img{self.selected_img + 1}")

    def test_single_point(self):
        """Test calibration of a single point"""
        if self.point_data is None:
            self.status_var.set("Error: Load data first")
            return

        if self.current_depth not in self.point_data:
            self.status_var.set("Error: Invalid depth selected")
            return

        point_idx = self.test_point_var.get()
        target_points = self.point_data[self.current_depth]

        if point_idx < 0 or point_idx >= len(target_points):
            self.status_var.set(f"Error: Point index must be 0-{len(target_points)-1}")
            return

        # Start test in a separate thread
        self.test_thread = threading.Thread(target=self.run_single_point_test,
                                           args=(point_idx,), daemon=True)
        self.test_thread.start()

    def run_single_point_test(self, point_idx):
        """Run single point test"""
        # Initialize camera
        test_cam = HiKCamera()
        if not test_cam.initialize():
            self.update_status("Camera initialization failed")
            return

        if not test_cam.open(0, DEFAULT_EXPOSURE, DEFAULT_GAIN, trigger_mode=False):
            self.update_status("Camera open failed")
            return

        if not test_cam.start_grabbing():
            self.update_status("Camera start failed")
            return

        # Get display info
        display_id = self.display_var.get()
        if display_id >= len(self.monitors):
            self.update_status("Invalid display ID")
            test_cam.close()
            return

        m = self.monitors[display_id]
        display_width, display_height = m.width, m.height

        # Get target point
        target_points = self.point_data[self.current_depth]
        point = target_points[point_idx]
        target_cam_x = point[0]
        target_cam_y = point[1]

        # Convert to LCD coordinates using Gray code lookup
        lcd_x, lcd_y = camera_to_projector_coords(target_cam_x, target_cam_y, self.selected_img,
                                                   self.effective_area, self.homography,
                                                   self.decoded_x, self.decoded_y)

        self.update_status(f"Testing point {point_idx}: Camera ({target_cam_x:.1f}, {target_cam_y:.1f}) -> LCD ({lcd_x:.2f}, {lcd_y:.2f})")

        # Check if within effective area
        if not is_in_effective_area(lcd_x, lcd_y):
            self.update_status(f"Point {point_idx} is outside effective area")
            test_cam.close()
            return

        # Render point and capture
        for iteration in range(10):
            self.render_point_on_projector(lcd_x, lcd_y, m, display_width, display_height)
            time.sleep(0.1)

            frame = test_cam.get_frame(timeout=500)
            if frame is not None:
                # Detect point
                detected = detect_gaussian_point_subpixel(frame, target_cam_x, target_cam_y, search_radius=100)
                if detected is None:
                    detected = detect_point_centroid(frame)

                if detected is not None:
                    detected_x, detected_y = detected
                    error_x = target_cam_x - detected_x
                    error_y = target_cam_y - detected_y
                    error_dist = np.sqrt(error_x**2 + error_y**2)

                    self.update_status(f"Point {point_idx}: Detected ({detected_x:.2f}, {detected_y:.2f}), Error: {error_dist:.2f}px")

                    # Display frame with markers
                    self.display_camera_frame(frame, target_cam_x, target_cam_y)
                else:
                    self.update_status(f"Point {point_idx}: Detection failed (iteration {iteration+1})")

        # Cleanup
        test_cam.close()
        cv2.destroyWindow(self.display_window)

    def start_calibration(self):
        """Start the calibration process"""
        if self.point_data is None:
            self.status_var.set("Error: Load data first")
            return

        if self.current_depth not in self.point_data:
            self.status_var.set("Error: Invalid depth selected")
            return

        self.is_calibrating = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)

        # Start calibration in a separate thread
        self.calibration_thread = threading.Thread(target=self.calibration_loop, daemon=True)
        self.calibration_thread.start()

    def stop_calibration(self):
        """Stop the calibration process"""
        self.is_calibrating = False
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.status_var.set("Calibration stopped")

    def calibration_loop(self):
        """Main calibration loop - starts from center points"""
        # Initialize camera
        if not self.camera.initialize():
            self.update_status("Camera initialization failed")
            self.is_calibrating = False
            return

        if not self.camera.open(0, DEFAULT_EXPOSURE, DEFAULT_GAIN, trigger_mode=False):
            self.update_status("Camera open failed")
            self.is_calibrating = False
            return

        if not self.camera.start_grabbing():
            self.update_status("Camera start failed")
            self.is_calibrating = False
            return

        # Get display info
        self.display_id = self.display_var.get()
        if self.display_id >= len(self.monitors):
            self.update_status("Invalid display ID")
            self.camera.close()
            self.is_calibrating = False
            return

        m = self.monitors[self.display_id]
        display_width, display_height = m.width, m.height

        # Step 1: Detect effective display area by showing white screen (Task 5 requirement)
        self.update_status("Step 1: Detecting effective display area...")
        self.effective_area = self.detect_effective_area(m, display_width, display_height)
        if self.effective_area is None:
            print("Warning: Using predefined screen position from Task 5")
            self.effective_area = (SCREEN_TOP_LEFT_X, SCREEN_TOP_LEFT_Y,
                                   SCREEN_BOTTOM_RIGHT_X, SCREEN_BOTTOM_RIGHT_Y)
        print(f"Using effective area: {self.effective_area}")

        # Step 2: Optionally run Gray code calibration (Task 5 requirement)
        if self.use_gray_code:
            self.update_status("Step 2: Running Gray code calibration...")
            self.homography = self.run_gray_code_calibration(m, display_width, display_height)
            if self.homography is not None:
                print("Gray code calibration successful")
            else:
                print("Gray code calibration failed, using linear mapping")

        # Get target points for current depth
        target_points = self.point_data[self.current_depth]
        self.total_points = len(target_points)

        # Camera center coordinates
        cam_center_x = CAMERA_WIDTH / 2  # 1224
        cam_center_y = CAMERA_HEIGHT / 2  # 1024

        # Sort points by distance from camera center (closest first)
        point_indices = list(range(len(target_points)))
        point_indices.sort(key=lambda idx: (
            (target_points[idx][0] - cam_center_x) ** 2 +
            (target_points[idx][1] - cam_center_y) ** 2
        ))

        # Filter to only include points within effective area
        # Use detected effective area to filter points (Task 5: points outside display area are ignored)
        valid_indices = []
        for idx in point_indices:
            point = target_points[idx]
            cam_x, cam_y = point[0], point[1]

            # Check if point is within the detected effective display area in camera coords
            if not is_point_in_effective_area(cam_x, cam_y, self.effective_area):
                continue

            # Also check if the mapped LCD position is within LCD effective area
            lcd_x, lcd_y = camera_to_projector_coords(cam_x, cam_y, self.selected_img,
                                                       self.effective_area, self.homography,
                                                       self.decoded_x, self.decoded_y)
            if is_in_effective_area(lcd_x, lcd_y):
                valid_indices.append(idx)

        self.update_status(f"Found {len(valid_indices)} points within effective area (sorted by distance from center)")
        print(f"Total points: {self.total_points}, Valid points in effective area: {len(valid_indices)}")

        # Use all valid points or limit to MAX_CALIBRATION_POINTS if specified
        if MAX_CALIBRATION_POINTS is not None:
            calibration_indices = valid_indices[:MAX_CALIBRATION_POINTS]
        else:
            calibration_indices = valid_indices  # Calibrate ALL points in effective area

        # Print info about the first few (center) points
        print(f"\nCalibrating {len(calibration_indices)} points (closest to center):")
        for i, idx in enumerate(calibration_indices[:10]):
            point = target_points[idx]
            dist = np.sqrt((point[0] - cam_center_x)**2 + (point[1] - cam_center_y)**2)
            lcd_x, lcd_y = camera_to_projector_coords(point[0], point[1], self.selected_img,
                                                       self.effective_area, self.homography,
                                                       self.decoded_x, self.decoded_y)
            print(f"  {i+1}. Index={idx}, Camera=({point[0]:.1f}, {point[1]:.1f}), LCD=({lcd_x:.1f}, {lcd_y:.1f}), Dist={dist:.1f}")

        # Initialize results dictionary (keyed by original index)
        depth_results_dict = {}
        calibration_errors = []

        # Calibrate each point (starting from center, limited to MAX_CALIBRATION_POINTS)
        for progress_idx, idx in enumerate(calibration_indices):
            if not self.is_calibrating:
                break

            self.current_point_idx = idx
            point = target_points[idx]

            # Get target camera coordinates
            target_cam_x = point[0]
            target_cam_y = point[1]

            # Convert to initial LCD coordinates using calibrated mapping (Gray code lookup)
            lcd_x, lcd_y = camera_to_projector_coords(target_cam_x, target_cam_y, self.selected_img,
                                                       self.effective_area, self.homography,
                                                       self.decoded_x, self.decoded_y)

            # Calculate distance from center for info
            dist_from_center = np.sqrt((target_cam_x - cam_center_x)**2 + (target_cam_y - cam_center_y)**2)

            # Iterative calibration
            calibrated_lcd_x, calibrated_lcd_y, final_error = self.calibrate_single_point(
                target_cam_x, target_cam_y, lcd_x, lcd_y,
                m, display_width, display_height
            )

            depth_results_dict[idx] = (target_cam_x, target_cam_y, calibrated_lcd_x, calibrated_lcd_y)
            calibration_errors.append(final_error)

            self.update_progress(progress_idx + 1, len(calibration_indices),
                               f"Point {idx} (dist={dist_from_center:.0f}): LCD=({calibrated_lcd_x:.2f}, {calibrated_lcd_y:.2f}), err={final_error:.2f}px")

        # Print calibration summary
        if calibration_errors:
            avg_error = np.mean([e for e in calibration_errors if not np.isnan(e)])
            print(f"\nCalibration Summary:")
            print(f"  Points calibrated: {len(calibration_errors)}")
            print(f"  Average error: {avg_error:.3f} pixels")

        # Show all calibrated points on projector with ground truth
        self.show_calibration_results(depth_results_dict, target_points, m, display_width, display_height)

        # Build final results list in original order
        depth_results = []
        for idx in range(self.total_points):
            if idx in depth_results_dict:
                depth_results.append(depth_results_dict[idx])
            else:
                point = target_points[idx]
                depth_results.append((point[0], point[1], float('nan'), float('nan')))

        # Store results
        self.calibration_results[self.current_depth] = depth_results

        # Cleanup
        self.camera.close()
        cv2.destroyWindow(self.display_window)

        self.update_status(f"Calibration complete for {self.current_depth}. {len(depth_results)} points processed.")
        self.is_calibrating = False

        # Update UI from main thread
        self.root.after(0, lambda: self.start_btn.config(state=tk.NORMAL))
        self.root.after(0, lambda: self.stop_btn.config(state=tk.DISABLED))

    def calibrate_single_point(self, target_cam_x, target_cam_y, initial_lcd_x, initial_lcd_y,
                               monitor, display_width, display_height):
        """
        Calibrate a single point using iterative adjustment (Task 5).

        Convergence condition: iteration change < 0.2 pixels OR 50 iterations (per Task 5)

        Returns:
            (calibrated_lcd_x, calibrated_lcd_y, final_error): Final calibrated LCD coordinates and error
        """
        lcd_x = initial_lcd_x
        lcd_y = initial_lcd_y
        prev_lcd_x = lcd_x
        prev_lcd_y = lcd_y
        final_error = float('nan')

        for iteration in range(MAX_ITERATIONS):
            if not self.is_calibrating:
                break

            # Render point on projector
            self.render_point_on_projector(lcd_x, lcd_y, monitor, display_width, display_height)

            # Wait for display to update
            time.sleep(0.05)

            # Capture camera image
            frame = None
            for _ in range(5):  # Try multiple times
                frame = self.camera.get_frame(timeout=500)
                if frame is not None:
                    break
                time.sleep(0.02)

            if frame is None:
                continue

            # Display camera frame
            self.display_camera_frame(frame, target_cam_x, target_cam_y)

            # Detect point in camera image using subpixel detection
            # First try subpixel detection around expected position
            expected_x = target_cam_x
            expected_y = target_cam_y
            detected = detect_gaussian_point_subpixel(frame, expected_x, expected_y, search_radius=100)

            if detected is None:
                # Fallback to full image search
                detected = detect_point_centroid(frame)

            if detected is None:
                continue

            detected_x, detected_y = detected

            # Calculate error
            error_x = target_cam_x - detected_x
            error_y = target_cam_y - detected_y
            error_dist = np.sqrt(error_x**2 + error_y**2)
            final_error = error_dist

            # Adjust LCD position
            # Scale error from camera to LCD coordinates
            # Use effective area dimensions for accurate mapping (Task 5)
            if self.effective_area is not None:
                tl_x, tl_y, br_x, br_y = self.effective_area
                screen_width = br_x - tl_x
                screen_height = br_y - tl_y
            else:
                screen_width = SCREEN_BOTTOM_RIGHT_X - SCREEN_TOP_LEFT_X
                screen_height = SCREEN_BOTTOM_RIGHT_Y - SCREEN_TOP_LEFT_Y

            scale_x = LCD_WINDOW_WIDTH / screen_width
            scale_y = LCD_WINDOW_HEIGHT / screen_height

            # Apply correction with damping factor
            damping = 0.5
            new_lcd_x = lcd_x + error_x * scale_x * damping
            new_lcd_y = lcd_y + error_y * scale_y * damping

            # Clamp to valid LCD range
            new_lcd_x = max(0, min(LCD_WINDOW_WIDTH - 1, new_lcd_x))
            new_lcd_y = max(0, min(LCD_WINDOW_HEIGHT - 1, new_lcd_y))

            # Check convergence - early stop when iteration change < 0.2 pixels
            iteration_change = np.sqrt((new_lcd_x - lcd_x)**2 + (new_lcd_y - lcd_y)**2)
            if iteration > 0 and iteration_change < CONVERGENCE_THRESHOLD:
                print(f"    Early stop at iteration {iteration+1}, change={iteration_change:.3f}px, error={error_dist:.3f}px")
                break

            # Update LCD position
            prev_lcd_x = lcd_x
            prev_lcd_y = lcd_y
            lcd_x = new_lcd_x
            lcd_y = new_lcd_y

            # Check if still in effective area
            if not is_in_effective_area(lcd_x, lcd_y):
                # Stop at boundary
                break

        return lcd_x, lcd_y, final_error

    def show_calibration_results(self, results_dict, target_points, monitor, display_width, display_height):
        """
        Display all calibrated points on projector with ground truth markers.
        - White dots: calibrated LCD positions
        - Red circles: ground truth positions (where they should appear in camera)
        """
        # Create monochrome display image
        mono_image = MonochromeDisplay.create_blank_display(display_width, display_height)

        # Create LCD image
        lcd_image = np.zeros((LCD_WINDOW_HEIGHT, LCD_WINDOW_WIDTH), dtype=np.uint8)

        # Draw all calibrated points
        for idx, (cam_x, cam_y, lcd_x, lcd_y) in results_dict.items():
            if not np.isnan(lcd_x) and not np.isnan(lcd_y):
                # Draw calibrated position (white dot)
                render_gaussian_point(lcd_image, lcd_x, lcd_y, sigma=GAUSSIAN_SIGMA, intensity=255)

        # Rotate for display
        rotated = cv2.rotate(lcd_image, cv2.ROTATE_90_CLOCKWISE)

        # Place on display
        center = IM_CENTERS[self.selected_img]
        rot_h, rot_w = rotated.shape[:2]
        x = center[0] - rot_w // 2
        y = center[1] - rot_h // 2

        y_end = min(y + rot_h, mono_image.shape[0])
        x_end = min(x + rot_w, mono_image.shape[1])
        y_start = max(0, y)
        x_start = max(0, x)

        src_y_start = y_start - y if y < 0 else 0
        src_x_start = x_start - x if x < 0 else 0

        mono_image[y_start:y_end, x_start:x_end] = rotated[src_y_start:src_y_start+(y_end-y_start),
                                                           src_x_start:src_x_start+(x_end-x_start)]

        # Convert to RGB for display
        display_image = MonochromeDisplay.monochrome_to_rgb(mono_image)

        # Show on projector
        cv2.namedWindow(self.display_window, cv2.WINDOW_NORMAL)
        cv2.moveWindow(self.display_window, monitor.x, monitor.y)
        cv2.setWindowProperty(self.display_window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow(self.display_window, display_image)

        self.update_status(f"Showing {len(results_dict)} calibrated points on projector")

        # Now capture camera image and overlay ground truth
        time.sleep(0.2)  # Wait for display to update

        frame = None
        for _ in range(10):
            frame = self.camera.get_frame(timeout=500)
            if frame is not None:
                break
            time.sleep(0.05)

        if frame is not None:
            # Scale to display size
            scaled = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
            if len(scaled.shape) == 2:
                display = cv2.cvtColor(scaled, cv2.COLOR_GRAY2BGR)
            else:
                display = scaled.copy()

            # Draw ground truth positions as red circles
            scale_x = DISPLAY_WIDTH / CAMERA_WIDTH
            scale_y = DISPLAY_HEIGHT / CAMERA_HEIGHT

            for idx, (cam_x, cam_y, lcd_x, lcd_y) in results_dict.items():
                # Ground truth position (red circle)
                tx = int(cam_x * scale_x)
                ty = int(cam_y * scale_y)
                cv2.circle(display, (tx, ty), 5, (0, 0, 255), 1)  # Red circle outline

            # Add legend
            cv2.putText(display, "Red circles: Ground Truth", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(display, "White dots: Detected points", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(display, f"Total points: {len(results_dict)}", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Update canvas
            rgb_frame = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)

            def update():
                try:
                    pil_image = Image.fromarray(rgb_frame)
                    self.photo_image = ImageTk.PhotoImage(image=pil_image)
                    self.camera_canvas.delete("all")
                    self.camera_canvas.create_image(0, 0, anchor=tk.NW, image=self.photo_image)
                except Exception:
                    pass

            self.root.after(0, update)

        cv2.waitKey(1)
        print(f"\nCalibration visualization displayed. {len(results_dict)} points shown.")

    def display_white_screen(self, monitor, display_width, display_height, selected_img=None):
        """Display a white screen on the projector for effective area detection"""
        if selected_img is None:
            selected_img = self.selected_img

        # Create white LCD window
        lcd_image = np.ones((LCD_WINDOW_HEIGHT, LCD_WINDOW_WIDTH), dtype=np.uint8) * 255

        # Rotate 90 degrees clockwise for display
        rotated = cv2.rotate(lcd_image, cv2.ROTATE_90_CLOCKWISE)

        # Place on display at selected image position
        center = IM_CENTERS[selected_img]
        rot_h, rot_w = rotated.shape[:2]

        x = center[0] - rot_w // 2
        y = center[1] - rot_h // 2

        # Create blank mono_image
        mono_image = MonochromeDisplay.create_blank_display(display_width, display_height)

        # Ensure we don't go out of bounds
        y_end = min(y + rot_h, mono_image.shape[0])
        x_end = min(x + rot_w, mono_image.shape[1])
        y_start = max(0, y)
        x_start = max(0, x)

        src_y_start = y_start - y if y < 0 else 0
        src_x_start = x_start - x if x < 0 else 0

        mono_image[y_start:y_end, x_start:x_end] = rotated[src_y_start:src_y_start+(y_end-y_start),
                                                           src_x_start:src_x_start+(x_end-x_start)]

        # Convert to RGB for display
        display_image = MonochromeDisplay.monochrome_to_rgb(mono_image)

        # Show on projector
        cv2.namedWindow(self.display_window, cv2.WINDOW_NORMAL)
        cv2.moveWindow(self.display_window, monitor.x, monitor.y)
        cv2.setWindowProperty(self.display_window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow(self.display_window, display_image)
        cv2.waitKey(1)

    def display_black_screen(self, monitor, display_width, display_height, selected_img=None):
        """Display a black screen on the projector"""
        if selected_img is None:
            selected_img = self.selected_img

        # Create black LCD window
        lcd_image = np.zeros((LCD_WINDOW_HEIGHT, LCD_WINDOW_WIDTH), dtype=np.uint8)

        # Rotate 90 degrees clockwise for display
        rotated = cv2.rotate(lcd_image, cv2.ROTATE_90_CLOCKWISE)

        # Place on display at selected image position
        center = IM_CENTERS[selected_img]
        rot_h, rot_w = rotated.shape[:2]

        x = center[0] - rot_w // 2
        y = center[1] - rot_h // 2

        # Create blank mono_image
        mono_image = MonochromeDisplay.create_blank_display(display_width, display_height)

        # Ensure we don't go out of bounds
        y_end = min(y + rot_h, mono_image.shape[0])
        x_end = min(x + rot_w, mono_image.shape[1])
        y_start = max(0, y)
        x_start = max(0, x)

        src_y_start = y_start - y if y < 0 else 0
        src_x_start = x_start - x if x < 0 else 0

        mono_image[y_start:y_end, x_start:x_end] = rotated[src_y_start:src_y_start+(y_end-y_start),
                                                           src_x_start:src_x_start+(x_end-x_start)]

        # Convert to RGB for display
        display_image = MonochromeDisplay.monochrome_to_rgb(mono_image)

        # Show on projector
        cv2.namedWindow(self.display_window, cv2.WINDOW_NORMAL)
        cv2.moveWindow(self.display_window, monitor.x, monitor.y)
        cv2.setWindowProperty(self.display_window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow(self.display_window, display_image)
        cv2.waitKey(1)

    def display_gray_code_pattern(self, monitor, display_width, display_height, bit_index, direction='x', inverse=False):
        """Display a Gray code pattern on the projector for calibration"""
        # Create monochrome display image
        mono_image = MonochromeDisplay.create_blank_display(display_width, display_height)

        # Create Gray code pattern for LCD window
        lcd_image = create_gray_code_pattern(LCD_WINDOW_WIDTH, LCD_WINDOW_HEIGHT, bit_index, direction, inverse)

        # Rotate 90 degrees clockwise for display
        rotated = cv2.rotate(lcd_image, cv2.ROTATE_90_CLOCKWISE)

        # Place on display at selected image position
        center = IM_CENTERS[self.selected_img]
        rot_h, rot_w = rotated.shape[:2]

        x = center[0] - rot_w // 2
        y = center[1] - rot_h // 2

        # Ensure we don't go out of bounds
        y_end = min(y + rot_h, mono_image.shape[0])
        x_end = min(x + rot_w, mono_image.shape[1])
        y_start = max(0, y)
        x_start = max(0, x)

        src_y_start = y_start - y if y < 0 else 0
        src_x_start = x_start - x if x < 0 else 0

        mono_image[y_start:y_end, x_start:x_end] = rotated[src_y_start:src_y_start+(y_end-y_start),
                                                           src_x_start:src_x_start+(x_end-x_start)]

        # Convert to RGB for display
        display_image = MonochromeDisplay.monochrome_to_rgb(mono_image)

        # Show on projector
        cv2.namedWindow(self.display_window, cv2.WINDOW_NORMAL)
        cv2.moveWindow(self.display_window, monitor.x, monitor.y)
        cv2.setWindowProperty(self.display_window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow(self.display_window, display_image)
        cv2.waitKey(1)

    def run_gray_code_calibration(self, monitor, display_width, display_height):
        """
        Run Gray code calibration to establish pixel-to-pixel mapping between camera and projector.
        Uses positive/negative pattern differencing for robust decoding.

        Returns:
            Homography matrix for camera-to-projector transformation (for backup)
        """
        print("Starting Gray code calibration...")

        if self.effective_area is None:
            print("Warning: Effective area not detected, using full camera frame")
            tl_x, tl_y = 0, 0
            br_x, br_y = CAMERA_WIDTH, CAMERA_HEIGHT
        else:
            tl_x, tl_y, br_x, br_y = self.effective_area

        roi_height = br_y - tl_y
        roi_width = br_x - tl_x

        # Capture black reference
        print("Capturing black reference...")
        self.display_black_screen(monitor, display_width, display_height)
        time.sleep(0.3)
        black_frame = self.camera.get_frame(timeout=500)
        if black_frame is None:
            black_frame = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH), dtype=np.uint8)
        black_roi = black_frame[tl_y:br_y, tl_x:br_x].astype(np.float32)

        # Capture white reference
        print("Capturing white reference...")
        self.display_white_screen(monitor, display_width, display_height, self.selected_img)
        time.sleep(0.3)
        white_frame = self.camera.get_frame(timeout=500)
        if white_frame is None:
            white_frame = np.ones((CAMERA_HEIGHT, CAMERA_WIDTH), dtype=np.uint8) * 255
        white_roi = white_frame[tl_y:br_y, tl_x:br_x].astype(np.float32)

        contrast = white_roi.mean() - black_roi.mean()
        print(f"Contrast (white-black): {contrast:.1f}")

        # Initialize Gray code arrays
        gray_code_x = np.zeros((roi_height, roi_width), dtype=np.uint32)
        gray_code_y = np.zeros((roi_height, roi_width), dtype=np.uint32)

        # Decode X direction using positive/negative pattern differencing
        print(f"Decoding X direction ({GRAY_CODE_BITS_X} bits)...")
        for bit in range(GRAY_CODE_BITS_X):
            # Display positive pattern
            self.display_gray_code_pattern(monitor, display_width, display_height, bit, 'x', inverse=False)
            time.sleep(0.15)
            frame_pos = self.camera.get_frame(timeout=500)

            # Display negative pattern
            self.display_gray_code_pattern(monitor, display_width, display_height, bit, 'x', inverse=True)
            time.sleep(0.15)
            frame_neg = self.camera.get_frame(timeout=500)

            if frame_pos is not None and frame_neg is not None:
                roi_pos = frame_pos[tl_y:br_y, tl_x:br_x].astype(np.float32)
                roi_neg = frame_neg[tl_y:br_y, tl_x:br_x].astype(np.float32)

                # Robust bit decoding using difference
                bit_value = (roi_pos > roi_neg).astype(np.uint32)
                gray_code_x |= (bit_value << bit)
            else:
                print(f"  Bit {bit}: ERROR - frame capture failed!")

        # Decode Y direction
        print(f"Decoding Y direction ({GRAY_CODE_BITS_Y} bits)...")
        for bit in range(GRAY_CODE_BITS_Y):
            # Display positive pattern
            self.display_gray_code_pattern(monitor, display_width, display_height, bit, 'y', inverse=False)
            time.sleep(0.15)
            frame_pos = self.camera.get_frame(timeout=500)

            # Display negative pattern
            self.display_gray_code_pattern(monitor, display_width, display_height, bit, 'y', inverse=True)
            time.sleep(0.15)
            frame_neg = self.camera.get_frame(timeout=500)

            if frame_pos is not None and frame_neg is not None:
                roi_pos = frame_pos[tl_y:br_y, tl_x:br_x].astype(np.float32)
                roi_neg = frame_neg[tl_y:br_y, tl_x:br_x].astype(np.float32)

                bit_value = (roi_pos > roi_neg).astype(np.uint32)
                gray_code_y |= (bit_value << bit)
            else:
                print(f"  Bit {bit}: ERROR - frame capture failed!")

        # Convert Gray code to binary and store as float for interpolation
        self.decoded_x = np.zeros((roi_height, roi_width), dtype=np.float32)
        self.decoded_y = np.zeros((roi_height, roi_width), dtype=np.float32)

        for y in range(roi_height):
            for x in range(roi_width):
                self.decoded_x[y, x] = gray_to_binary(gray_code_x[y, x])
                self.decoded_y[y, x] = gray_to_binary(gray_code_y[y, x])

        print(f"Decoded X range: {self.decoded_x.min():.0f} - {self.decoded_x.max():.0f}")
        print(f"Decoded Y range: {self.decoded_y.min():.0f} - {self.decoded_y.max():.0f}")

        # Also calculate homography as backup
        sample_step = 50
        src_points = []
        dst_points = []

        for cy in range(sample_step, roi_height - sample_step, sample_step):
            for cx in range(sample_step, roi_width - sample_step, sample_step):
                lcd_x = self.decoded_x[cy, cx]
                lcd_y = self.decoded_y[cy, cx]

                if 0 < lcd_x < LCD_WINDOW_WIDTH and 0 < lcd_y < LCD_WINDOW_HEIGHT:
                    src_points.append([cx + tl_x, cy + tl_y])
                    dst_points.append([lcd_x, lcd_y])

        homography = None
        if len(src_points) >= 4:
            src_points = np.array(src_points, dtype=np.float32)
            dst_points = np.array(dst_points, dtype=np.float32)
            homography, _ = cv2.findHomography(src_points, dst_points, cv2.RANSAC, 5.0)

        print(f"Gray code calibration complete. Found {len(src_points)} correspondences.")
        return homography

    def detect_effective_area(self, monitor, display_width, display_height):
        """
        Detect the actual effective display area by showing white screen and capturing.

        Returns:
            (top_left_x, top_left_y, bottom_right_x, bottom_right_y) in camera coordinates
        """
        print("Detecting effective display area...")

        # Display white screen
        self.display_white_screen(monitor, display_width, display_height)
        time.sleep(0.3)  # Wait for display

        # Capture frame
        frame = self.camera.get_frame(timeout=500)
        if frame is None:
            print("Warning: Could not capture frame for effective area detection")
            return None

        # Find bright region
        _, binary = cv2.threshold(frame, 50, 255, cv2.THRESH_BINARY)

        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            print("Warning: No bright region detected")
            return None

        # Find largest contour
        largest_contour = max(contours, key=cv2.contourArea)

        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(largest_contour)

        effective_area = (x, y, x + w, y + h)
        print(f"Detected effective area: top_left=({x}, {y}), bottom_right=({x+w}, {y+h})")

        return effective_area

    def render_point_on_projector(self, lcd_x, lcd_y, monitor, display_width, display_height):
        """Render a Gaussian point on the projector display"""
        # Create monochrome display image
        mono_image = MonochromeDisplay.create_blank_display(display_width, display_height)

        # Create LCD window image with Gaussian point
        lcd_image = create_gaussian_kernel_image(lcd_x, lcd_y, LCD_WINDOW_WIDTH, LCD_WINDOW_HEIGHT,
                                                  sigma=GAUSSIAN_SIGMA, intensity=255)

        # Rotate 90 degrees clockwise for display
        rotated = cv2.rotate(lcd_image, cv2.ROTATE_90_CLOCKWISE)

        # Place on display at selected image position
        center = IM_CENTERS[self.selected_img]
        display_size = LCD_WINDOW_HEIGHT  # After rotation

        x = center[0] - display_size // 2
        y = center[1] - display_size // 2

        # Ensure we don't go out of bounds
        y_end = min(y + rotated.shape[0], mono_image.shape[0])
        x_end = min(x + rotated.shape[1], mono_image.shape[1])
        y_start = max(0, y)
        x_start = max(0, x)

        mono_image[y_start:y_end, x_start:x_end] = rotated[:y_end-y_start, :x_end-x_start]

        # Convert to RGB for display
        display_image = MonochromeDisplay.monochrome_to_rgb(mono_image)

        # Show on projector
        cv2.namedWindow(self.display_window, cv2.WINDOW_NORMAL)
        cv2.moveWindow(self.display_window, monitor.x, monitor.y)
        cv2.setWindowProperty(self.display_window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow(self.display_window, display_image)
        cv2.waitKey(1)

    def display_camera_frame(self, frame, target_x, target_y):
        """Display camera frame with target marker on canvas"""
        # Scale to display size
        scaled = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

        # Convert to color for visualization
        if len(scaled.shape) == 2:
            display = cv2.cvtColor(scaled, cv2.COLOR_GRAY2BGR)
        else:
            display = scaled.copy()

        # Draw target position
        scale_x = DISPLAY_WIDTH / CAMERA_WIDTH
        scale_y = DISPLAY_HEIGHT / CAMERA_HEIGHT
        tx = int(target_x * scale_x)
        ty = int(target_y * scale_y)
        cv2.circle(display, (tx, ty), 5, (0, 255, 0), 2)
        cv2.line(display, (tx-10, ty), (tx+10, ty), (0, 255, 0), 1)
        cv2.line(display, (tx, ty-10), (tx, ty+10), (0, 255, 0), 1)

        # Update canvas in main thread
        rgb_frame = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)

        def update():
            try:
                pil_image = Image.fromarray(rgb_frame)
                self.photo_image = ImageTk.PhotoImage(image=pil_image)
                self.camera_canvas.delete("all")
                self.camera_canvas.create_image(0, 0, anchor=tk.NW, image=self.photo_image)
            except Exception:
                pass

        self.root.after(0, update)

    def update_progress(self, current, total, message):
        """Update progress bar and label"""
        progress = (current / total) * 100 if total > 0 else 0

        def update():
            self.progress_var.set(progress)
            self.progress_label_var.set(message)

        self.root.after(0, update)

    def update_status(self, message):
        """Update status label"""
        self.root.after(0, lambda: self.status_var.set(message))

    def start_batch_calibration(self):
        """Start calibration for all depths"""
        if self.point_data is None:
            self.status_var.set("Error: Load data first")
            return

        self.is_calibrating = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.batch_btn.config(state=tk.DISABLED)

        # Start batch calibration in a separate thread
        self.calibration_thread = threading.Thread(target=self.batch_calibration_loop, daemon=True)
        self.calibration_thread.start()

    def batch_calibration_loop(self):
        """Calibrate all depths (Task 5)"""
        # Initialize camera
        if not self.camera.initialize():
            self.update_status("Camera initialization failed")
            self.is_calibrating = False
            return

        if not self.camera.open(0, DEFAULT_EXPOSURE, DEFAULT_GAIN, trigger_mode=False):
            self.update_status("Camera open failed")
            self.is_calibrating = False
            return

        if not self.camera.start_grabbing():
            self.update_status("Camera start failed")
            self.is_calibrating = False
            return

        # Get display info
        self.display_id = self.display_var.get()
        if self.display_id >= len(self.monitors):
            self.update_status("Invalid display ID")
            self.camera.close()
            self.is_calibrating = False
            return

        m = self.monitors[self.display_id]
        display_width, display_height = m.width, m.height

        # Detect effective area once at the start (Task 5)
        self.update_status("Detecting effective display area...")
        self.effective_area = self.detect_effective_area(m, display_width, display_height)
        if self.effective_area is None:
            print("Warning: Using predefined screen position from Task 5")
            self.effective_area = (SCREEN_TOP_LEFT_X, SCREEN_TOP_LEFT_Y,
                                   SCREEN_BOTTOM_RIGHT_X, SCREEN_BOTTOM_RIGHT_Y)

        # Optionally run Gray code calibration
        if self.use_gray_code:
            self.update_status("Running Gray code calibration...")
            self.homography = self.run_gray_code_calibration(m, display_width, display_height)

        total_depths = len(self.depth_list)

        for depth_idx, depth_key in enumerate(self.depth_list):
            if not self.is_calibrating:
                break

            self.current_depth = depth_key
            self.root.after(0, lambda dk=depth_key: self.depth_var.set(dk))
            self.root.after(0, lambda di=depth_idx, td=total_depths:
                           self.batch_info_var.set(f"Depth {di+1}/{td}: {self.depth_list[di]}"))

            # Get target points for current depth
            target_points = self.point_data[depth_key]
            self.total_points = len(target_points)

            # Initialize results for this depth
            depth_results = []

            # Calibrate each point
            for idx, point in enumerate(target_points):
                if not self.is_calibrating:
                    break

                self.current_point_idx = idx

                # Get target camera coordinates
                target_cam_x = point[0]
                target_cam_y = point[1]

                # Check if point is within effective display area in camera coords
                if not is_point_in_effective_area(target_cam_x, target_cam_y, self.effective_area):
                    depth_results.append((target_cam_x, target_cam_y, float('nan'), float('nan')))
                    continue

                # Convert to initial LCD coordinates using calibrated mapping (Gray code lookup)
                lcd_x, lcd_y = camera_to_projector_coords(target_cam_x, target_cam_y, self.selected_img,
                                                           self.effective_area, self.homography,
                                                           self.decoded_x, self.decoded_y)

                # Check if within LCD effective area (640px diameter circle)
                if not is_in_effective_area(lcd_x, lcd_y):
                    depth_results.append((target_cam_x, target_cam_y, float('nan'), float('nan')))
                    continue

                # Iterative calibration
                calibrated_lcd_x, calibrated_lcd_y, _ = self.calibrate_single_point(
                    target_cam_x, target_cam_y, lcd_x, lcd_y,
                    m, display_width, display_height
                )

                depth_results.append((target_cam_x, target_cam_y, calibrated_lcd_x, calibrated_lcd_y))

                # Update progress
                overall_progress = ((depth_idx * self.total_points + idx + 1) /
                                   (total_depths * self.total_points)) * 100
                self.update_progress(overall_progress, 100,
                                   f"Depth {depth_idx+1}/{total_depths}, Point {idx+1}/{self.total_points}")

            # Store results
            self.calibration_results[depth_key] = depth_results

        # Cleanup
        self.camera.close()
        cv2.destroyWindow(self.display_window)

        self.update_status(f"Batch calibration complete. {len(self.calibration_results)} depths processed.")
        self.is_calibrating = False

        # Update UI from main thread
        self.root.after(0, lambda: self.start_btn.config(state=tk.NORMAL))
        self.root.after(0, lambda: self.stop_btn.config(state=tk.DISABLED))
        self.root.after(0, lambda: self.batch_btn.config(state=tk.NORMAL))

    def save_current_depth_results(self):
        """Save calibration results for current depth to CSV"""
        if self.current_depth not in self.calibration_results:
            self.status_var.set("No results to save for current depth")
            return

        results = self.calibration_results[self.current_depth]

        # Create output directory
        output_dir = os.path.join(os.path.dirname(__file__), "calibration_output")
        os.makedirs(output_dir, exist_ok=True)

        # Save to CSV
        output_path = os.path.join(output_dir, f"calibrated_{self.current_depth}_img{self.selected_img+1}.csv")

        df = pd.DataFrame(results, columns=['cam_x', 'cam_y', 'lcd_x', 'lcd_y'])
        df.to_csv(output_path, index=False)

        self.status_var.set(f"Saved: {output_path}")

    def save_all_results(self):
        """Save all calibration results to CSV files"""
        if not self.calibration_results:
            self.status_var.set("No results to save")
            return

        # Create output directory
        output_dir = os.path.join(os.path.dirname(__file__), "calibration_output")
        os.makedirs(output_dir, exist_ok=True)

        saved_count = 0
        for depth_key, results in self.calibration_results.items():
            output_path = os.path.join(output_dir, f"calibrated_{depth_key}_img{self.selected_img+1}.csv")

            df = pd.DataFrame(results, columns=['cam_x', 'cam_y', 'lcd_x', 'lcd_y'])
            df.to_csv(output_path, index=False, float_format='%.6f')
            saved_count += 1

        # Also save a combined file with all depths
        self.save_combined_results(output_dir)

        self.status_var.set(f"Saved {saved_count} depth files to ./calibration_output")

    def save_combined_results(self, output_dir):
        """Save combined results for all depths in a single file"""
        if not self.calibration_results:
            return

        # Get depth keys sorted
        depth_keys = sorted(self.calibration_results.keys())

        # Prepare combined data
        # Each point has: cam_x, cam_y, and lcd_x, lcd_y for each depth
        num_points = len(self.calibration_results[depth_keys[0]]) if depth_keys else 0

        # Build column headers
        columns = ['point_idx', 'cam_x', 'cam_y']
        for depth_key in depth_keys:
            columns.append(f'{depth_key}_lcd_x')
            columns.append(f'{depth_key}_lcd_y')

        # Build data rows
        rows = []
        for point_idx in range(num_points):
            row = [point_idx]

            # Get camera coordinates from first depth (they should be the same)
            first_result = self.calibration_results[depth_keys[0]][point_idx]
            row.append(first_result[0])  # cam_x
            row.append(first_result[1])  # cam_y

            # Get LCD coordinates for each depth
            for depth_key in depth_keys:
                if point_idx < len(self.calibration_results[depth_key]):
                    result = self.calibration_results[depth_key][point_idx]
                    row.append(result[2])  # lcd_x
                    row.append(result[3])  # lcd_y
                else:
                    row.append(float('nan'))
                    row.append(float('nan'))

            rows.append(row)

        # Save to CSV
        output_path = os.path.join(output_dir, f"calibrated_all_depths_img{self.selected_img+1}.csv")
        df = pd.DataFrame(rows, columns=columns)
        df.to_csv(output_path, index=False, float_format='%.6f')
        print(f"Saved combined results to {output_path}")

    def on_close(self):
        self.running = False
        self.is_calibrating = False
        if self.calibration_thread:
            self.calibration_thread.join(timeout=2.0)
        cv2.destroyAllWindows()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    app = CalibrationApp()
    app.run()


if __name__ == "__main__":
    main()
