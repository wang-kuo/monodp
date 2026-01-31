# -- coding: utf-8 --
"""
Calibration Task 5 - Auto Test for img1
Based on Task 5 requirements:
1. First detect effective display area (white screen)
2. Use Gray code to establish pixel-to-pixel mapping between camera and projector
3. Project points based on Gray code mapping
4. Iterative refinement if needed
"""

import sys
import os
import time
import numpy as np
import cv2
from ctypes import *
import pandas as pd
from screeninfo import get_monitors

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "vendor", "MvImport"))
from MvCameraControl_class import *

# ============== Constants ==============
CAMERA_WIDTH = 2448
CAMERA_HEIGHT = 2048
LCD_WINDOW_WIDTH = 765
LCD_WINDOW_HEIGHT = 640
DISPLAY_WIDTH = 1224
DISPLAY_HEIGHT = 1024

# Task 5: Camera settings
DEFAULT_EXPOSURE = 100000.0  # 100ms for Gray code calibration
DEFAULT_GAIN = 22.0

# Task 5: Camera screen position in camera coordinates
SCREEN_TOP_LEFT_X = 413
SCREEN_TOP_LEFT_Y = 339
SCREEN_BOTTOM_RIGHT_X = 1672
SCREEN_BOTTOM_RIGHT_Y = 1991

# Effective display area - 640 pixel diameter circle
EFFECTIVE_RADIUS = 320
EFFECTIVE_CENTER_X = LCD_WINDOW_WIDTH // 2
EFFECTIVE_CENTER_Y = LCD_WINDOW_HEIGHT // 2

# Rendering parameters
GAUSSIAN_SIGMA = 1.0
GAUSSIAN_KERNEL_HALF = 1  # 3x3 kernel

# Task 5: Calibration parameters
MAX_ITERATIONS = 50
CONVERGENCE_THRESHOLD = 0.2  # pixels

# Gray code parameters
GRAY_CODE_BITS_X = 10  # ceil(log2(765)) = 10
GRAY_CODE_BITS_Y = 10  # ceil(log2(640)) = 10

# Output directories
GRAYCODE_OUTPUT_DIR = "graycode_images"

# Display centers for img1-img4
IM_CENTERS = [(885, 385), (885, 1235), (1745, 385), (1745, 1235)]

# Selected image position (0=img1, 1=img2, 2=img3, 3=img4)
SELECTED_IMG = 0  # img1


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

        print(f"Camera opened: {CAMERA_WIDTH}x{CAMERA_HEIGHT}, Exp={exposure}us, Gain={gain}dB")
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
        return image

    def close(self):
        if self.cam:
            if self.is_grabbing:
                self.cam.MV_CC_StopGrabbing()
                self.is_grabbing = False
            self.cam.MV_CC_CloseDevice()
            self.cam.MV_CC_DestroyHandle()
            self.cam = None
        MvCamera.MV_CC_Finalize()


# ============== Gray Code Functions ==============
def binary_to_gray(n):
    """Convert binary to Gray code"""
    return n ^ (n >> 1)


def gray_to_binary(gray):
    """Convert Gray code to binary"""
    n = gray
    mask = n >> 1
    while mask:
        n ^= mask
        mask >>= 1
    return n


def create_gray_code_pattern(width, height, bit_index, direction='x', inverse=False):
    """
    Create a Gray code pattern for projector display.
    direction: 'x' for vertical stripes (encoding x position), 'y' for horizontal stripes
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


# ============== Display Functions ==============
def monochrome_to_rgb(image):
    """Convert monochrome display to RGB"""
    h, w = image.shape
    result = np.empty((h // 3, w, 3), dtype=np.uint8)
    result[:, :, 0] = image[::3, :]
    result[:, :, 1] = image[1::3, :]
    result[:, :, 2] = image[2::3, :]
    return result


def render_gaussian_point(img, center_x, center_y, sigma=1.0, intensity=255):
    """Render a Gaussian point on the image"""
    h, w = img.shape
    cx_int = int(round(center_x))
    cy_int = int(round(center_y))

    k = GAUSSIAN_KERNEL_HALF
    x_start = max(0, cx_int - k)
    x_end = min(w, cx_int + k + 1)
    y_start = max(0, cy_int - k)
    y_end = min(h, cy_int + k + 1)

    if x_start >= x_end or y_start >= y_end:
        return

    y_coords, x_coords = np.mgrid[y_start:y_end, x_start:x_end]
    dist_sq = (x_coords - center_x) ** 2 + (y_coords - center_y) ** 2
    weights = np.exp(-dist_sq / (2 * sigma ** 2))
    pixel_values = (intensity * weights).astype(np.uint8)

    np.maximum(img[y_start:y_end, x_start:x_end], pixel_values,
               out=img[y_start:y_end, x_start:x_end])


class DisplayManager:
    """Manages projector display"""
    def __init__(self, monitor):
        self.monitor = monitor
        self.display_width = monitor.width
        self.display_height = monitor.height
        self.mono_image = np.zeros((self.display_height * 3, self.display_width), dtype=np.uint8)
        self.lcd_image = np.zeros((LCD_WINDOW_HEIGHT, LCD_WINDOW_WIDTH), dtype=np.uint8)

        cv2.namedWindow("Projector", cv2.WINDOW_NORMAL)
        cv2.moveWindow("Projector", monitor.x, monitor.y)
        cv2.setWindowProperty("Projector", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def display_lcd_image(self, lcd_image, selected_img=0):
        """Display LCD image on projector"""
        self.mono_image.fill(0)

        rotated = cv2.rotate(lcd_image, cv2.ROTATE_90_CLOCKWISE)
        center = IM_CENTERS[selected_img]
        rot_h, rot_w = rotated.shape

        x = center[0] - rot_w // 2
        y = center[1] - rot_h // 2

        y_end = min(y + rot_h, self.mono_image.shape[0])
        x_end = min(x + rot_w, self.mono_image.shape[1])

        self.mono_image[y:y_end, x:x_end] = rotated[:y_end-y, :x_end-x]

        display_image = monochrome_to_rgb(self.mono_image)
        cv2.imshow("Projector", display_image)
        cv2.waitKey(1)

    def display_white_screen(self, selected_img=0):
        """Display white screen for effective area detection"""
        lcd_white = np.ones((LCD_WINDOW_HEIGHT, LCD_WINDOW_WIDTH), dtype=np.uint8) * 255
        self.display_lcd_image(lcd_white, selected_img)

    def display_black_screen(self, selected_img=0):
        """Display black screen"""
        lcd_black = np.zeros((LCD_WINDOW_HEIGHT, LCD_WINDOW_WIDTH), dtype=np.uint8)
        self.display_lcd_image(lcd_black, selected_img)

    def display_gray_code_pattern(self, bit_index, direction, inverse=False, selected_img=0):
        """Display a Gray code pattern"""
        pattern = create_gray_code_pattern(LCD_WINDOW_WIDTH, LCD_WINDOW_HEIGHT, bit_index, direction, inverse)
        self.display_lcd_image(pattern, selected_img)

    def render_point(self, lcd_x, lcd_y, selected_img=0):
        """Render single point"""
        self.lcd_image.fill(0)
        render_gaussian_point(self.lcd_image, lcd_x, lcd_y, sigma=GAUSSIAN_SIGMA, intensity=255)
        self.display_lcd_image(self.lcd_image, selected_img)

    def render_all_points(self, points_lcd, selected_img=0):
        """Render all points at once"""
        self.lcd_image.fill(0)
        for lcd_x, lcd_y in points_lcd:
            if not np.isnan(lcd_x) and not np.isnan(lcd_y):
                render_gaussian_point(self.lcd_image, lcd_x, lcd_y, sigma=GAUSSIAN_SIGMA, intensity=255)
        self.display_lcd_image(self.lcd_image, selected_img)


def detect_effective_area(camera, display_mgr, selected_img=0):
    """
    Task 5 Step 1: Detect effective display area by showing white screen.
    """
    print("\n" + "=" * 50)
    print("Step 1: Detecting effective display area...")
    print("=" * 50)

    display_mgr.display_white_screen(selected_img)
    time.sleep(0.5)

    frame = camera.get_frame(timeout=500)
    if frame is None:
        print("Warning: Could not capture frame, using predefined screen position")
        return (SCREEN_TOP_LEFT_X, SCREEN_TOP_LEFT_Y, SCREEN_BOTTOM_RIGHT_X, SCREEN_BOTTOM_RIGHT_Y)

    _, binary = cv2.threshold(frame, 30, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        print("Warning: No bright region detected, using predefined screen position")
        return (SCREEN_TOP_LEFT_X, SCREEN_TOP_LEFT_Y, SCREEN_BOTTOM_RIGHT_X, SCREEN_BOTTOM_RIGHT_Y)

    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)

    print(f"Detected effective area: top_left=({x}, {y}), bottom_right=({x+w}, {y+h})")
    print(f"Size: {w} x {h} pixels")
    return (x, y, x + w, y + h)


def run_gray_code_calibration(camera, display_mgr, effective_area, selected_img=0):
    """
    Task 5 Step 2: Use Gray code to establish pixel-to-pixel mapping.
    Returns two maps: cam_to_lcd_x and cam_to_lcd_y
    Also saves projector patterns and camera captured images.
    """
    print("\n" + "=" * 50)
    print("Step 2: Gray code calibration...")
    print("=" * 50)

    tl_x, tl_y, br_x, br_y = effective_area
    roi_width = br_x - tl_x
    roi_height = br_y - tl_y
    print(f"ROI size: {roi_width} x {roi_height}")

    # Create output directory for gray code images
    output_dir = os.path.join(os.path.dirname(__file__), GRAYCODE_OUTPUT_DIR, f"img{selected_img+1}")
    projector_dir = os.path.join(output_dir, "projector_patterns")
    camera_dir = os.path.join(output_dir, "camera_captured")
    os.makedirs(projector_dir, exist_ok=True)
    os.makedirs(camera_dir, exist_ok=True)
    print(f"Saving images to: {output_dir}")

    # Initialize maps for decoded positions
    decoded_x = np.zeros((roi_height, roi_width), dtype=np.float32)
    decoded_y = np.zeros((roi_height, roi_width), dtype=np.float32)

    # Capture black reference
    print("Capturing black reference...")
    display_mgr.display_black_screen(selected_img)
    time.sleep(0.3)
    black_frame = camera.get_frame(timeout=500)
    if black_frame is None:
        print("ERROR: Failed to capture black frame!")
        black_frame = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH), dtype=np.uint8)
    black_roi = black_frame[tl_y:br_y, tl_x:br_x].astype(np.float32)
    print(f"  Black ROI mean: {black_roi.mean():.1f}, max: {black_roi.max():.1f}")

    # Save black reference
    black_pattern = np.zeros((LCD_WINDOW_HEIGHT, LCD_WINDOW_WIDTH), dtype=np.uint8)
    cv2.imwrite(os.path.join(projector_dir, "black_reference.png"), black_pattern)
    cv2.imwrite(os.path.join(camera_dir, "black_reference.png"), black_frame)

    # Capture white reference
    print("Capturing white reference...")
    display_mgr.display_white_screen(selected_img)
    time.sleep(0.3)
    white_frame = camera.get_frame(timeout=500)
    if white_frame is None:
        print("ERROR: Failed to capture white frame!")
        white_frame = np.ones((CAMERA_HEIGHT, CAMERA_WIDTH), dtype=np.uint8) * 255
    white_roi = white_frame[tl_y:br_y, tl_x:br_x].astype(np.float32)
    print(f"  White ROI mean: {white_roi.mean():.1f}, max: {white_roi.max():.1f}")

    # Save white reference
    white_pattern = np.ones((LCD_WINDOW_HEIGHT, LCD_WINDOW_WIDTH), dtype=np.uint8) * 255
    cv2.imwrite(os.path.join(projector_dir, "white_reference.png"), white_pattern)
    cv2.imwrite(os.path.join(camera_dir, "white_reference.png"), white_frame)

    # Check contrast
    contrast = white_roi.mean() - black_roi.mean()
    print(f"  Contrast (white-black): {contrast:.1f}")
    if contrast < 20:
        print("WARNING: Low contrast detected! Gray code may not work well.")

    # Gray code decoding for X direction
    print(f"\nDecoding X direction ({GRAY_CODE_BITS_X} bits)...")
    gray_code_x = np.zeros((roi_height, roi_width), dtype=np.uint32)

    # Calculate wait time based on exposure (exposure in us, convert to seconds, add margin)
    wait_time = max(0.3, DEFAULT_EXPOSURE / 1000000.0 * 2 + 0.1)
    print(f"Using wait time: {wait_time:.2f}s per pattern")

    for bit in range(GRAY_CODE_BITS_X):
        # Create and display positive pattern
        pattern_pos = create_gray_code_pattern(LCD_WINDOW_WIDTH, LCD_WINDOW_HEIGHT, bit, 'x', inverse=False)
        display_mgr.display_gray_code_pattern(bit, 'x', inverse=False, selected_img=selected_img)
        time.sleep(wait_time)
        # Flush camera buffer by discarding frames
        for _ in range(3):
            camera.get_frame(timeout=200)
        frame_pos = camera.get_frame(timeout=500)

        # Save positive pattern and captured image
        cv2.imwrite(os.path.join(projector_dir, f"x_bit{bit:02d}_pos.png"), pattern_pos)
        if frame_pos is not None:
            cv2.imwrite(os.path.join(camera_dir, f"x_bit{bit:02d}_pos.png"), frame_pos)

        # Create and display inverse pattern
        pattern_neg = create_gray_code_pattern(LCD_WINDOW_WIDTH, LCD_WINDOW_HEIGHT, bit, 'x', inverse=True)
        display_mgr.display_gray_code_pattern(bit, 'x', inverse=True, selected_img=selected_img)
        time.sleep(wait_time)
        # Flush camera buffer
        for _ in range(3):
            camera.get_frame(timeout=200)
        frame_neg = camera.get_frame(timeout=500)

        # Save inverse pattern and captured image
        cv2.imwrite(os.path.join(projector_dir, f"x_bit{bit:02d}_neg.png"), pattern_neg)
        if frame_neg is not None:
            cv2.imwrite(os.path.join(camera_dir, f"x_bit{bit:02d}_neg.png"), frame_neg)

        if frame_pos is not None and frame_neg is not None:
            roi_pos = frame_pos[tl_y:br_y, tl_x:br_x].astype(np.float32)
            roi_neg = frame_neg[tl_y:br_y, tl_x:br_x].astype(np.float32)

            # Debug: show intensity difference
            diff = roi_pos - roi_neg
            ones_count = np.sum(roi_pos > roi_neg)
            total_pixels = roi_width * roi_height

            # Robust decoding using difference
            bit_value = (roi_pos > roi_neg).astype(np.uint32)
            gray_code_x |= (bit_value << bit)

            print(f"  Bit {bit}: pos_mean={roi_pos.mean():.1f}, neg_mean={roi_neg.mean():.1f}, "
                  f"diff_mean={diff.mean():.1f}, ones={ones_count}/{total_pixels} ({100*ones_count/total_pixels:.1f}%)")
        else:
            print(f"  Bit {bit}: ERROR - frame capture failed!")

    # Convert Gray code to binary for X (vectorized)
    print("Converting Gray code to binary (X)...")
    for y in range(roi_height):
        for x in range(roi_width):
            decoded_x[y, x] = gray_to_binary(gray_code_x[y, x])

    # Show sample decoded values
    center_y, center_x = roi_height // 2, roi_width // 2
    print(f"  Sample decoded X at center: gray={gray_code_x[center_y, center_x]}, binary={decoded_x[center_y, center_x]:.0f}")

    # Gray code decoding for Y direction
    print(f"\nDecoding Y direction ({GRAY_CODE_BITS_Y} bits)...")
    gray_code_y = np.zeros((roi_height, roi_width), dtype=np.uint32)

    for bit in range(GRAY_CODE_BITS_Y):
        # Create and display positive pattern
        pattern_pos = create_gray_code_pattern(LCD_WINDOW_WIDTH, LCD_WINDOW_HEIGHT, bit, 'y', inverse=False)
        display_mgr.display_gray_code_pattern(bit, 'y', inverse=False, selected_img=selected_img)
        time.sleep(wait_time)
        # Flush camera buffer
        for _ in range(3):
            camera.get_frame(timeout=200)
        frame_pos = camera.get_frame(timeout=500)

        # Save positive pattern and captured image
        cv2.imwrite(os.path.join(projector_dir, f"y_bit{bit:02d}_pos.png"), pattern_pos)
        if frame_pos is not None:
            cv2.imwrite(os.path.join(camera_dir, f"y_bit{bit:02d}_pos.png"), frame_pos)

        # Create and display inverse pattern
        pattern_neg = create_gray_code_pattern(LCD_WINDOW_WIDTH, LCD_WINDOW_HEIGHT, bit, 'y', inverse=True)
        display_mgr.display_gray_code_pattern(bit, 'y', inverse=True, selected_img=selected_img)
        time.sleep(wait_time)
        # Flush camera buffer
        for _ in range(3):
            camera.get_frame(timeout=200)
        frame_neg = camera.get_frame(timeout=500)

        # Save inverse pattern and captured image
        cv2.imwrite(os.path.join(projector_dir, f"y_bit{bit:02d}_neg.png"), pattern_neg)
        if frame_neg is not None:
            cv2.imwrite(os.path.join(camera_dir, f"y_bit{bit:02d}_neg.png"), frame_neg)

        if frame_pos is not None and frame_neg is not None:
            roi_pos = frame_pos[tl_y:br_y, tl_x:br_x].astype(np.float32)
            roi_neg = frame_neg[tl_y:br_y, tl_x:br_x].astype(np.float32)

            diff = roi_pos - roi_neg
            ones_count = np.sum(roi_pos > roi_neg)
            total_pixels = roi_width * roi_height

            bit_value = (roi_pos > roi_neg).astype(np.uint32)
            gray_code_y |= (bit_value << bit)

            print(f"  Bit {bit}: pos_mean={roi_pos.mean():.1f}, neg_mean={roi_neg.mean():.1f}, "
                  f"diff_mean={diff.mean():.1f}, ones={ones_count}/{total_pixels} ({100*ones_count/total_pixels:.1f}%)")
        else:
            print(f"  Bit {bit}: ERROR - frame capture failed!")

    # Convert Gray code to binary for Y
    print("Converting Gray code to binary (Y)...")
    for y in range(roi_height):
        for x in range(roi_width):
            decoded_y[y, x] = gray_to_binary(gray_code_y[y, x])

    print(f"  Sample decoded Y at center: gray={gray_code_y[center_y, center_x]}, binary={decoded_y[center_y, center_x]:.0f}")

    print("\nGray code calibration complete!")
    print(f"Decoded X range: {decoded_x.min():.0f} - {decoded_x.max():.0f}")
    print(f"Decoded Y range: {decoded_y.min():.0f} - {decoded_y.max():.0f}")

    # Save decoded maps as images for visualization
    decoded_x_norm = ((decoded_x / LCD_WINDOW_WIDTH) * 255).astype(np.uint8)
    decoded_y_norm = ((decoded_y / LCD_WINDOW_HEIGHT) * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_dir, "decoded_x_map.png"), decoded_x_norm)
    cv2.imwrite(os.path.join(output_dir, "decoded_y_map.png"), decoded_y_norm)
    print(f"Saved decoded maps to {output_dir}")

    # Check if decoding worked
    if decoded_x.max() == 0 and decoded_y.max() == 0:
        print("\nERROR: Gray code decoding failed! All values are 0.")
        print("Possible causes:")
        print("  1. Camera not seeing the projected patterns")
        print("  2. Projector not displaying patterns correctly")
        print("  3. ROI not aligned with projected area")

    return decoded_x, decoded_y


def camera_to_lcd_from_graycode(cam_x, cam_y, effective_area, decoded_x, decoded_y):
    """
    Convert camera coordinates to LCD coordinates using Gray code mapping.
    Uses bilinear interpolation for subpixel accuracy.
    """
    tl_x, tl_y, br_x, br_y = effective_area

    # Convert to ROI coordinates (float)
    roi_x = cam_x - tl_x
    roi_y = cam_y - tl_y

    # Bounds check with margin for interpolation
    if roi_x < 0 or roi_x >= decoded_x.shape[1] - 1 or roi_y < 0 or roi_y >= decoded_x.shape[0] - 1:
        # Fall back to nearest neighbor for edge cases
        roi_x_int = int(round(roi_x))
        roi_y_int = int(round(roi_y))
        if roi_x_int < 0 or roi_x_int >= decoded_x.shape[1] or roi_y_int < 0 or roi_y_int >= decoded_x.shape[0]:
            return None, None
        return float(decoded_x[roi_y_int, roi_x_int]), float(decoded_y[roi_y_int, roi_x_int])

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


def detect_subpixel_centroid(image, initial_x, initial_y, search_radius=60):
    """Subpixel detection with Gaussian-weighted centroid"""
    h, w = image.shape

    x1 = max(0, int(initial_x - search_radius))
    y1 = max(0, int(initial_y - search_radius))
    x2 = min(w, int(initial_x + search_radius))
    y2 = min(h, int(initial_y + search_radius))

    roi = image[y1:y2, x1:x2].astype(np.float32)
    roi_smooth = cv2.GaussianBlur(roi, (3, 3), 0.5)
    _, max_val, _, max_loc = cv2.minMaxLoc(roi_smooth)

    if max_val < 25:
        return None

    peak_x, peak_y = max_loc

    region_half = 4
    rx1 = max(0, peak_x - region_half)
    ry1 = max(0, peak_y - region_half)
    rx2 = min(roi.shape[1], peak_x + region_half + 1)
    ry2 = min(roi.shape[0], peak_y + region_half + 1)

    region = roi[ry1:ry2, rx1:rx2]
    bg = np.percentile(region, 10)
    weights = np.maximum(0, region - bg)
    total_weight = np.sum(weights)

    if total_weight < 1:
        return None

    y_idx, x_idx = np.mgrid[0:region.shape[0], 0:region.shape[1]]
    cx = np.sum(x_idx * weights) / total_weight + rx1 + x1
    cy = np.sum(y_idx * weights) / total_weight + ry1 + y1

    return (cx, cy)


def is_in_effective_lcd_area(lcd_x, lcd_y):
    """Check if LCD coords are within 640px diameter circle"""
    dx = lcd_x - EFFECTIVE_CENTER_X
    dy = lcd_y - EFFECTIVE_CENTER_Y
    return dx**2 + dy**2 <= EFFECTIVE_RADIUS**2


def load_depth0_points(point_info_dir):
    """Load depth 0 points from ncc_matches.csv"""
    ncc_path = os.path.join(point_info_dir, "ncc_matches.csv")
    if os.path.exists(ncc_path):
        df = pd.read_csv(ncc_path)
        points = df[['left_x', 'left_y']].values
        print(f"Loaded {len(points)} points from ncc_matches.csv")
        return points
    return None


def calibrate_with_iteration(camera, display_mgr, target_cam_x, target_cam_y, initial_lcd_x, initial_lcd_y,
                             effective_area, selected_img=0):
    """
    Task 5 Step 3: Iterative refinement of point position.
    - Max 50 iterations
    - Stop when iteration change < 0.2 pixels
    """
    tl_x, tl_y, br_x, br_y = effective_area
    screen_width = br_x - tl_x
    screen_height = br_y - tl_y
    scale_x = LCD_WINDOW_WIDTH / screen_width
    scale_y = LCD_WINDOW_HEIGHT / screen_height

    lcd_x = initial_lcd_x
    lcd_y = initial_lcd_y
    final_error = float('nan')

    for iteration in range(MAX_ITERATIONS):
        display_mgr.render_point(lcd_x, lcd_y, selected_img)
        time.sleep(0.03)

        frame = camera.get_frame(timeout=200)
        if frame is None:
            continue

        detected = detect_subpixel_centroid(frame, target_cam_x, target_cam_y, search_radius=50)
        if detected is None:
            continue

        detected_x, detected_y = detected
        error_x = target_cam_x - detected_x
        error_y = target_cam_y - detected_y
        error_dist = np.sqrt(error_x**2 + error_y**2)
        final_error = error_dist

        # Adaptive damping
        if error_dist > 10:
            damping = 0.8
        elif error_dist > 2:
            damping = 0.6
        else:
            damping = 0.5

        new_lcd_x = lcd_x + error_x * scale_x * damping
        new_lcd_y = lcd_y + error_y * scale_y * damping

        new_lcd_x = np.clip(new_lcd_x, 0, LCD_WINDOW_WIDTH - 1)
        new_lcd_y = np.clip(new_lcd_y, 0, LCD_WINDOW_HEIGHT - 1)

        # Check convergence
        iteration_change = np.sqrt((new_lcd_x - lcd_x)**2 + (new_lcd_y - lcd_y)**2)

        lcd_x = new_lcd_x
        lcd_y = new_lcd_y

        if iteration_change < CONVERGENCE_THRESHOLD:
            break

    return lcd_x, lcd_y, final_error, iteration + 1


def save_results(results, output_dir, selected_img=0):
    """Save calibration results to CSV"""
    os.makedirs(output_dir, exist_ok=True)

    df = pd.DataFrame(results, columns=['point_idx', 'cam_x', 'cam_y', 'lcd_x', 'lcd_y'])
    output_path = os.path.join(output_dir, f"calibrated_depth_000_img{selected_img+1}.csv")
    df.to_csv(output_path, index=False, float_format='%.6f')
    print(f"Results saved to: {output_path}")


def save_graycode_mapping_csv(target_points, effective_area, decoded_x, decoded_y, selected_img=0):
    """
    Save the Gray code mapping from camera coordinates (00 plane) to projector coordinates.
    This outputs the direct mapping without iterative refinement.

    Args:
        target_points: Array of target points from ncc_matches.csv (depth 0 / 00 plane)
        effective_area: (tl_x, tl_y, br_x, br_y) camera effective area
        decoded_x, decoded_y: Gray code decoded maps
        selected_img: Selected image position (0-3)

    Returns:
        List of valid mappings
    """
    tl_x, tl_y, br_x, br_y = effective_area

    output_dir = os.path.join(os.path.dirname(__file__), GRAYCODE_OUTPUT_DIR, f"img{selected_img+1}")
    os.makedirs(output_dir, exist_ok=True)

    mappings = []
    valid_count = 0
    rejected_camera = 0
    rejected_lcd_lookup = 0
    rejected_lcd_circle = 0

    for idx, pt in enumerate(target_points):
        cam_x, cam_y = pt[0], pt[1]

        # Check if point is within camera effective area
        if not (tl_x <= cam_x <= br_x and tl_y <= cam_y <= br_y):
            rejected_camera += 1
            mappings.append({
                'point_idx': idx,
                'cam_x': cam_x,
                'cam_y': cam_y,
                'projector_x': np.nan,
                'projector_y': np.nan,
                'status': 'outside_camera_area'
            })
            continue

        # Get projector LCD position from Gray code mapping
        lcd_x, lcd_y = camera_to_lcd_from_graycode(cam_x, cam_y, effective_area, decoded_x, decoded_y)

        if lcd_x is None or lcd_y is None:
            rejected_lcd_lookup += 1
            mappings.append({
                'point_idx': idx,
                'cam_x': cam_x,
                'cam_y': cam_y,
                'projector_x': np.nan,
                'projector_y': np.nan,
                'status': 'lookup_failed'
            })
            continue

        # Check if within LCD effective area (640px diameter circle)
        if is_in_effective_lcd_area(lcd_x, lcd_y):
            valid_count += 1
            mappings.append({
                'point_idx': idx,
                'cam_x': cam_x,
                'cam_y': cam_y,
                'projector_x': lcd_x,
                'projector_y': lcd_y,
                'status': 'valid'
            })
        else:
            rejected_lcd_circle += 1
            mappings.append({
                'point_idx': idx,
                'cam_x': cam_x,
                'cam_y': cam_y,
                'projector_x': lcd_x,
                'projector_y': lcd_y,
                'status': 'outside_lcd_circle'
            })

    # Save to CSV
    df = pd.DataFrame(mappings)
    output_path = os.path.join(output_dir, f"depth00_to_projector_mapping_img{selected_img+1}.csv")
    df.to_csv(output_path, index=False, float_format='%.6f')

    print(f"\n{'=' * 50}")
    print(f"00 Plane to Projector Mapping Summary")
    print(f"{'=' * 50}")
    print(f"Total points:                {len(target_points)}")
    print(f"Valid mappings:              {valid_count}")
    print(f"Rejected (outside camera):   {rejected_camera}")
    print(f"Rejected (lookup failed):    {rejected_lcd_lookup}")
    print(f"Rejected (outside LCD):      {rejected_lcd_circle}")
    print(f"Output saved to: {output_path}")
    print(f"{'=' * 50}")

    return mappings


def show_results(camera, display_mgr, results, selected_img=0):
    """Show calibration results with ground truth overlay"""
    # Collect all LCD points
    points_lcd = [(r[3], r[4]) for r in results if not np.isnan(r[3])]
    display_mgr.render_all_points(points_lcd, selected_img)

    print(f"\nDisplaying {len(points_lcd)} calibrated points...")
    time.sleep(0.5)

    frame = camera.get_frame(timeout=500)
    if frame is not None:
        scaled = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
        display = cv2.cvtColor(scaled, cv2.COLOR_GRAY2BGR)

        scale_x = DISPLAY_WIDTH / CAMERA_WIDTH
        scale_y = DISPLAY_HEIGHT / CAMERA_HEIGHT

        # Draw red circles for ground truth
        for r in results:
            cam_x, cam_y = r[1], r[2]
            tx = int(cam_x * scale_x)
            ty = int(cam_y * scale_y)
            cv2.circle(display, (tx, ty), 4, (0, 0, 255), 1)

        cv2.putText(display, "Red: Ground Truth", (10, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(display, "White: Calibrated", (10, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(display, f"Points: {len(results)}", (10, 75),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.namedWindow("Results", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Results", DISPLAY_WIDTH, DISPLAY_HEIGHT)
        cv2.imshow("Results", display)

        print("\nPress any key to exit...")
        cv2.waitKey(0)


def main():
    print("=" * 60)
    print("Calibration Task 5 - Auto Test for img1")
    print("=" * 60)
    print(f"Exposure: {DEFAULT_EXPOSURE/1000}ms, Gain: {DEFAULT_GAIN}dB")
    print(f"Max iterations: {MAX_ITERATIONS}, Convergence: {CONVERGENCE_THRESHOLD}px")
    print("=" * 60)

    start_time = time.time()

    # Setup display
    monitors = get_monitors()
    display_id = 1 if len(monitors) > 1 else 0
    monitor = monitors[display_id]
    print(f"\nDisplay {display_id}: {monitor.width}x{monitor.height}")

    display_mgr = DisplayManager(monitor)

    # Load points
    point_info_dir = os.path.join(os.path.dirname(__file__), "point_info")
    target_points = load_depth0_points(point_info_dir)
    if target_points is None:
        print("Error: Could not load point data")
        return

    # Initialize camera
    camera = HiKCamera()
    if not camera.initialize():
        print("Error: Camera initialization failed")
        return
    if not camera.open():
        print("Error: Camera open failed")
        return
    if not camera.start_grabbing():
        print("Error: Camera start grabbing failed")
        return

    # Warm up camera
    print("\nWarming up camera...")
    for _ in range(5):
        camera.get_frame(timeout=100)

    # Step 1: Detect effective display area
    effective_area = detect_effective_area(camera, display_mgr, SELECTED_IMG)

    # Step 2: Gray code calibration
    decoded_x, decoded_y = run_gray_code_calibration(camera, display_mgr, effective_area, SELECTED_IMG)

    # Save 00 plane to projector mapping CSV (based on Gray code only, no iteration)
    save_graycode_mapping_csv(target_points, effective_area, decoded_x, decoded_y, SELECTED_IMG)

    # Step 3: Project points and iterative refinement
    print("\n" + "=" * 50)
    print("Step 3: Projecting points with iterative refinement...")
    print("=" * 50)

    tl_x, tl_y, br_x, br_y = effective_area

    # Filter valid points
    valid_points = []
    rejected_camera_area = 0
    rejected_lcd_lookup = 0
    rejected_lcd_circle = 0

    for idx, pt in enumerate(target_points):
        cam_x, cam_y = pt[0], pt[1]

        # Check if in camera effective area
        if not (tl_x <= cam_x <= br_x and tl_y <= cam_y <= br_y):
            rejected_camera_area += 1
            continue

        # Get LCD position from Gray code mapping
        lcd_x, lcd_y = camera_to_lcd_from_graycode(cam_x, cam_y, effective_area, decoded_x, decoded_y)
        if lcd_x is None:
            rejected_lcd_lookup += 1
            continue

        # Check if in LCD effective area (640px circle)
        if is_in_effective_lcd_area(lcd_x, lcd_y):
            valid_points.append((idx, cam_x, cam_y, lcd_x, lcd_y))
        else:
            rejected_lcd_circle += 1

    print(f"\nPoint filtering results:")
    print(f"  Total points: {len(target_points)}")
    print(f"  Rejected (outside camera area): {rejected_camera_area}")
    print(f"  Rejected (LCD lookup failed): {rejected_lcd_lookup}")
    print(f"  Rejected (outside LCD circle): {rejected_lcd_circle}")
    print(f"  Valid points: {len(valid_points)}")

    # Show sample mappings for first few points in camera area
    if len(valid_points) == 0:
        print("\nDEBUG: Checking first 5 points in camera area...")
        count = 0
        for idx, pt in enumerate(target_points):
            cam_x, cam_y = pt[0], pt[1]
            if tl_x <= cam_x <= br_x and tl_y <= cam_y <= br_y:
                lcd_x, lcd_y = camera_to_lcd_from_graycode(cam_x, cam_y, effective_area, decoded_x, decoded_y)
                in_circle = is_in_effective_lcd_area(lcd_x, lcd_y) if lcd_x is not None else False
                print(f"  Point {idx}: cam=({cam_x:.1f}, {cam_y:.1f}) -> lcd=({lcd_x}, {lcd_y}), in_circle={in_circle}")
                count += 1
                if count >= 5:
                    break

    # Sort by distance from center
    cam_cx, cam_cy = CAMERA_WIDTH / 2, CAMERA_HEIGHT / 2
    valid_points.sort(key=lambda p: (p[1] - cam_cx)**2 + (p[2] - cam_cy)**2)

    # Calibrate each point
    results = []
    errors = []
    iterations_list = []
    calib_start = time.time()

    for progress_idx, (idx, cam_x, cam_y, init_lcd_x, init_lcd_y) in enumerate(valid_points):
        # Iterative refinement
        lcd_x, lcd_y, error, iters = calibrate_with_iteration(
            camera, display_mgr, cam_x, cam_y, init_lcd_x, init_lcd_y,
            effective_area, SELECTED_IMG
        )

        results.append([idx, cam_x, cam_y, lcd_x, lcd_y])

        if not np.isnan(error):
            errors.append(error)
            iterations_list.append(iters)

        # Progress output
        if (progress_idx + 1) % 20 == 0 or progress_idx == 0:
            avg_err = np.mean(errors[-20:]) if errors else 0
            avg_iter = np.mean(iterations_list[-20:]) if iterations_list else 0
            elapsed = time.time() - calib_start
            rate = (progress_idx + 1) / elapsed if elapsed > 0 else 0
            eta = (len(valid_points) - progress_idx - 1) / rate if rate > 0 else 0
            print(f"[{progress_idx+1}/{len(valid_points)}] "
                  f"err={avg_err:.3f}px, iters={avg_iter:.1f}, ETA={eta:.0f}s")

    calib_time = time.time() - calib_start

    # Summary
    print(f"\n{'=' * 60}")
    print(f"CALIBRATION RESULTS - img{SELECTED_IMG+1}")
    print(f"{'=' * 60}")
    print(f"  Points calibrated:  {len(errors)}")

    if errors:
        print(f"\n  --- Error Statistics ---")
        print(f"  Average error:  {np.mean(errors):.3f} px")
        print(f"  Max error:      {np.max(errors):.3f} px")
        print(f"  Min error:      {np.min(errors):.3f} px")
        print(f"  Median error:   {np.median(errors):.3f} px")
        print(f"\n  --- Timing Statistics ---")
        print(f"  Gray code time:     {start_time - calib_start + calib_time:.1f}s")
        print(f"  Refinement time:    {calib_time:.2f}s")
        print(f"  Avg iterations:     {np.mean(iterations_list):.1f}")
    print(f"{'=' * 60}")

    # Save results
    output_dir = os.path.join(os.path.dirname(__file__), "calibration_output")
    save_results(results, output_dir, SELECTED_IMG)

    # Show results
    show_results(camera, display_mgr, results, SELECTED_IMG)

    total_time = time.time() - start_time
    print(f"\nTOTAL EXECUTION TIME: {total_time:.2f} seconds")

    camera.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
