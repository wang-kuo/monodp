# -- coding: utf-8 --
"""
Debug Task 6 - Randomly show points on projector with their target positions

This script:
1. Loads projector and ground truth positions (row-aligned)
2. Randomly selects a subset of points to display
3. Shows those points on projector
4. Overlays corresponding ground truth positions on camera view
5. Allows cycling through different random subsets

Controls:
- 'r' or SPACE: Show new random subset of points
- '+'/'-': Increase/decrease number of points shown
- 'q': Quit
- 's': Save current frame
"""

import sys
import os
import numpy as np
import cv2
from screeninfo import get_monitors
from ctypes import *
import random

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

DEFAULT_EXPOSURE = 50000.0  # 50ms in microseconds
DEFAULT_GAIN = 22.0

# Display centers for img1-img4 on the monochrome display
IM_CENTERS = [(885, 385), (885, 1235), (1745, 385), (1745, 1235)]

# Gaussian kernel parameters
GAUSSIAN_SIGMA = 1.0

# Image size after pad_resize (same as display.py imsize)
IMSIZE = 640

# Debug settings
DEFAULT_NUM_POINTS = 10  # Number of points to show
SHOW_FIRST_N = False  # If True, show first N valid points instead of random
POINT_RANGE = None  # Range of valid points to show (start, end), None for all


# ============== Display Functions ==============
def monochrome_to_rgb(image):
    """Convert monochrome display image (height*3) to RGB format for display"""
    h, w = image.shape
    scaled_image = np.zeros((h // 3, w, 3), dtype=np.uint8)
    scaled_image[:, :, 0] = image[::3, :]    # R
    scaled_image[:, :, 1] = image[1::3, :]   # G
    scaled_image[:, :, 2] = image[2::3, :]   # B
    return scaled_image


def render_gaussian_point(img, center_x, center_y, sigma=1.0, intensity=255):
    """Render a Gaussian subpixel point on the image."""
    h, w = img.shape[:2]
    cx_int = int(round(center_x))
    cy_int = int(round(center_y))

    for i in range(-1, 2):
        for j in range(-1, 2):
            px = cx_int + j
            py = cy_int + i

            if 0 <= px < w and 0 <= py < h:
                dist_x = (px - center_x)
                dist_y = (py - center_y)
                dist_sq = dist_x ** 2 + dist_y ** 2
                weight = np.exp(-dist_sq / (2 * sigma ** 2))
                pixel_value = int(intensity * weight)
                img[py, px] = max(img[py, px], pixel_value)

    return img


def load_aligned_dots(projector_csv, ground_truth_csv):
    """
    Load projector and ground truth dots while keeping row alignment.
    Returns list of tuples: (index, projector_xy, ground_truth_xy)
    Only includes rows where both are valid (not -1 or 0).
    """
    aligned_dots = []

    # Read both files
    with open(projector_csv, 'r') as pf, open(ground_truth_csv, 'r') as gf:
        for idx, (p_line, g_line) in enumerate(zip(pf, gf)):
            p_line = p_line.strip()
            g_line = g_line.strip()

            if p_line and g_line:
                p_parts = p_line.split(',')
                g_parts = g_line.split(',')

                if len(p_parts) >= 2 and len(g_parts) >= 2:
                    px, py = float(p_parts[0]), float(p_parts[1])
                    gx, gy = int(g_parts[0]), int(g_parts[1])

                    # Only include if both are valid
                    # projector: -1 means invalid
                    # ground truth: 0 means invalid
                    projector_valid = (px >= 0) and (py >= 0)
                    gt_valid = (gx != 0 or gy != 0)

                    if projector_valid and gt_valid:
                        aligned_dots.append((idx, (px, py), (gx, gy)))

    print(f"Loaded {len(aligned_dots)} valid aligned dot pairs")
    return aligned_dots


def create_projector_image_for_dots(dots, width=LCD_WINDOW_WIDTH, height=LCD_WINDOW_HEIGHT):
    """Create projector image with only the specified dots."""
    img = np.zeros((height, width), dtype=np.uint8)

    valid_count = 0
    for x, y in dots:
        if 0 <= x < width and 0 <= y < height:
            render_gaussian_point(img, x, y, sigma=GAUSSIAN_SIGMA, intensity=255)
            valid_count += 1

    return img, valid_count


def center_crop_image(image, target_size=IMSIZE):
    """
    Center crop image to target_size x target_size.
    """
    h, w = image.shape[:2]
    # Calculate crop region
    start_x = (w - target_size) // 2
    start_y = (h - target_size) // 2

    # Handle case where image is smaller than target
    if start_x < 0 or start_y < 0:
        # Create black canvas and center the image
        cropped = np.zeros((target_size, target_size), dtype=np.uint8)
        paste_x = max(0, -start_x)
        paste_y = max(0, -start_y)
        src_x = max(0, start_x)
        src_y = max(0, start_y)
        copy_w = min(w, target_size)
        copy_h = min(h, target_size)
        cropped[paste_y:paste_y+copy_h, paste_x:paste_x+copy_w] = image[src_y:src_y+copy_h, src_x:src_x+copy_w]
        return cropped

    # Normal center crop
    return image[start_y:start_y+target_size, start_x:start_x+target_size]


def create_fullscreen_display(projector_img, display_width=2560, display_height=540, img_index=0):
    """
    Create full display image with projector image placed at img position.
    Process: center_crop 640x640 -> rotate 90° CW -> place at center.
    """
    mono_height = display_height * 3
    mono_display = np.zeros((mono_height, display_width), dtype=np.uint8)

    center_x, center_y = IM_CENTERS[img_index]

    # Step 1: Center crop to 640x640
    cropped_img = center_crop_image(projector_img, IMSIZE)

    # Step 2: Rotate 90 degrees clockwise
    rotated_img = cv2.rotate(cropped_img, cv2.ROTATE_90_CLOCKWISE)

    # Step 3: Place at center position
    h, w = rotated_img.shape[:2]
    pos_x = center_x - w // 2
    pos_y = center_y - h // 2

    if 0 <= pos_x and pos_x + w <= display_width and 0 <= pos_y and pos_y + h <= mono_height:
        mono_display[pos_y:pos_y + h, pos_x:pos_x + w] = rotated_img
    else:
        src_x1 = max(0, -pos_x)
        src_y1 = max(0, -pos_y)
        src_x2 = min(w, display_width - pos_x)
        src_y2 = min(h, mono_height - pos_y)
        dst_x1 = max(0, pos_x)
        dst_y1 = max(0, pos_y)
        dst_x2 = min(display_width, pos_x + w)
        dst_y2 = min(mono_height, pos_y + h)
        if dst_x2 > dst_x1 and dst_y2 > dst_y1:
            mono_display[dst_y1:dst_y2, dst_x1:dst_x2] = rotated_img[src_y1:src_y2, src_x1:src_x2]

    rgb_display = monochrome_to_rgb(mono_display)
    return rgb_display


# ============== Camera Functions ==============
def enum_devices():
    """Enumerate all connected devices"""
    deviceList = MV_CC_DEVICE_INFO_LIST()
    tlayerType = MV_GIGE_DEVICE | MV_USB_DEVICE

    ret = MvCamera.MV_CC_EnumDevices(tlayerType, deviceList)
    if ret != 0:
        print(f"Enum devices failed! ret[0x{ret:x}]")
        return None

    if deviceList.nDeviceNum == 0:
        print("No device found!")
        return None

    print(f"Found {deviceList.nDeviceNum} device(s)")
    return deviceList


# Color palette for distinguishing points
COLORS = [
    (0, 0, 255),    # Red
    (0, 255, 0),    # Green
    (255, 0, 0),    # Blue
    (0, 255, 255),  # Yellow
    (255, 0, 255),  # Magenta
    (255, 255, 0),  # Cyan
    (128, 0, 255),  # Orange
    (255, 128, 0),  # Light Blue
    (0, 128, 255),  # Light Orange
    (128, 255, 0),  # Lime
]


def main():
    print("=" * 60)
    print("Debug Task 6 - Random Points with Ground Truth")
    print("=" * 60)

    # Load aligned dots
    projector_csv = os.path.join(os.path.dirname(__file__), "debug", "decoded_coordinates.csv")
    ground_truth_csv = os.path.join(os.path.dirname(__file__), "debug", "origin.csv")

    if not os.path.exists(projector_csv):
        print(f"Error: Projector CSV not found: {projector_csv}")
        return

    if not os.path.exists(ground_truth_csv):
        print(f"Error: Ground truth CSV not found: {ground_truth_csv}")
        return

    aligned_dots = load_aligned_dots(projector_csv, ground_truth_csv)

    if len(aligned_dots) == 0:
        print("Error: No valid aligned dots found!")
        return

    # Get monitor info
    monitors = get_monitors()
    print(f"\nFound {len(monitors)} monitor(s):")
    for i, m in enumerate(monitors):
        print(f"  [{i}] {m.name}: {m.width}x{m.height} at ({m.x}, {m.y})")

    # Select projector display
    projector_display_id = 1 if len(monitors) > 1 else 0
    for i, m in enumerate(monitors):
        if m.width == 2560 and m.height == 540:
            projector_display_id = i
            print(f"\nAuto-detected projector display: {i}")
            break

    projector_monitor = monitors[projector_display_id]
    print(f"\nUsing display {projector_display_id}: {projector_monitor.width}x{projector_monitor.height}")

    # Create projector window
    projector_window = "Projector - Debug"
    cv2.namedWindow(projector_window, cv2.WINDOW_NORMAL)
    cv2.moveWindow(projector_window, projector_monitor.x, projector_monitor.y)
    cv2.setWindowProperty(projector_window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # Initialize camera
    print("\n--- Initializing Camera ---")
    MvCamera.MV_CC_Initialize()

    deviceList = enum_devices()
    if deviceList is None:
        MvCamera.MV_CC_Finalize()
        cv2.destroyAllWindows()
        return

    nConnectionNum = 0
    print(f"Using device {nConnectionNum}")

    cam = MvCamera()
    stDeviceList = cast(deviceList.pDeviceInfo[nConnectionNum], POINTER(MV_CC_DEVICE_INFO)).contents

    ret = cam.MV_CC_CreateHandle(stDeviceList)
    if ret != 0:
        print(f"Create handle failed! ret[0x{ret:x}]")
        MvCamera.MV_CC_Finalize()
        cv2.destroyAllWindows()
        return

    ret = cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
    if ret != 0:
        print(f"Open device failed! ret[0x{ret:x}]")
        cam.MV_CC_DestroyHandle()
        MvCamera.MV_CC_Finalize()
        cv2.destroyAllWindows()
        return

    print("Camera opened successfully!")

    # Set camera parameters
    cam.MV_CC_SetEnumValue("ExposureAuto", 0)
    cam.MV_CC_SetFloatValue("ExposureTime", DEFAULT_EXPOSURE)
    cam.MV_CC_SetEnumValue("GainAuto", 0)
    cam.MV_CC_SetFloatValue("Gain", DEFAULT_GAIN)
    cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)

    print(f"Exposure: {DEFAULT_EXPOSURE/1000:.1f}ms, Gain: {DEFAULT_GAIN}dB")

    # Get image size
    stIntValue = MVCC_INTVALUE_EX()
    memset(byref(stIntValue), 0, sizeof(MVCC_INTVALUE_EX))
    cam.MV_CC_GetIntValueEx("Width", stIntValue)
    nWidth = stIntValue.nCurValue
    cam.MV_CC_GetIntValueEx("Height", stIntValue)
    nHeight = stIntValue.nCurValue
    print(f"Camera resolution: {nWidth} x {nHeight}")

    stOutFrame = MV_FRAME_OUT()
    memset(byref(stOutFrame), 0, sizeof(stOutFrame))

    ret = cam.MV_CC_StartGrabbing()
    if ret != 0:
        print(f"Start grabbing failed! ret[0x{ret:x}]")
        cam.MV_CC_CloseDevice()
        cam.MV_CC_DestroyHandle()
        MvCamera.MV_CC_Finalize()
        cv2.destroyAllWindows()
        return

    print("\n--- Debug Mode Started ---")
    print("Controls:")
    print("  'r' or SPACE: Show new random subset of points")
    print("  '+'/'-' or UP/DOWN: Increase/decrease number of points")
    print("  's': Save current frame")
    print("  'q': Quit")
    print()

    camera_window = "Camera - Debug View"
    cv2.namedWindow(camera_window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(camera_window, DISPLAY_WIDTH, DISPLAY_HEIGHT)

    num_points = DEFAULT_NUM_POINTS
    current_selection = []
    frame_count = 0
    need_update_projector = True

    def select_points():
        """Select points from aligned dots (range or random)."""
        if SHOW_FIRST_N and POINT_RANGE:
            start, end = POINT_RANGE
            return aligned_dots[start:end]
        elif SHOW_FIRST_N:
            n = min(num_points, len(aligned_dots))
            return aligned_dots[:n]
        else:
            n = min(num_points, len(aligned_dots))
            return random.sample(aligned_dots, n)

    current_selection = select_points()

    try:
        while True:
            # Update projector if needed
            if need_update_projector:
                projector_dots = [dot[1] for dot in current_selection]  # Extract projector positions
                projector_img, valid_count = create_projector_image_for_dots(projector_dots)
                display_img = create_fullscreen_display(
                    projector_img,
                    display_width=projector_monitor.width,
                    display_height=projector_monitor.height,
                    img_index=0
                )
                cv2.imshow(projector_window, display_img)
                print(f"\nShowing {len(current_selection)} points on projector")
                for i, (idx, proj, gt) in enumerate(current_selection):
                    color_name = ['Red', 'Green', 'Blue', 'Yellow', 'Magenta', 'Cyan', 'Orange', 'LtBlue', 'LtOrange', 'Lime'][i % 10]
                    print(f"  [{i}] {color_name}: idx={idx}, projector=({proj[0]:.1f}, {proj[1]:.1f}), target=({gt[0]}, {gt[1]})")
                need_update_projector = False

            # Get camera frame
            ret = cam.MV_CC_GetImageBuffer(stOutFrame, 1000)
            if ret == 0 and stOutFrame.pBufAddr is not None:
                nWidth = stOutFrame.stFrameInfo.nWidth
                nHeight = stOutFrame.stFrameInfo.nHeight
                nFrameLen = stOutFrame.stFrameInfo.nFrameLen
                enPixelType = stOutFrame.stFrameInfo.enPixelType

                pData = (c_ubyte * nFrameLen)()
                cdll.msvcrt.memcpy(byref(pData), stOutFrame.pBufAddr, nFrameLen)

                if enPixelType == PixelType_Gvsp_Mono8:
                    image = np.frombuffer(pData, dtype=np.uint8).reshape(nHeight, nWidth)
                elif enPixelType == PixelType_Gvsp_Mono10 or enPixelType == PixelType_Gvsp_Mono12:
                    image = np.frombuffer(pData, dtype=np.uint16).reshape(nHeight, nWidth)
                    image = (image / 16).astype(np.uint8)
                else:
                    image = np.frombuffer(pData, dtype=np.uint8)[:nWidth * nHeight].reshape(nHeight, nWidth)

                display_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

                # Draw ground truth positions with colored circles and labels
                for i, (idx, proj, gt) in enumerate(current_selection):
                    gx, gy = gt
                    color = COLORS[i % len(COLORS)]
                    if 0 <= gx < nWidth and 0 <= gy < nHeight:
                        # Draw crosshair at target position
                        cv2.circle(display_image, (gx, gy), 15, color, 2)
                        cv2.line(display_image, (gx - 20, gy), (gx + 20, gy), color, 1)
                        cv2.line(display_image, (gx, gy - 20), (gx, gy + 20), color, 1)
                        # Label with index
                        cv2.putText(display_image, f"{i}", (gx + 18, gy - 5),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # Resize for display
                display_image = cv2.resize(display_image, (DISPLAY_WIDTH, DISPLAY_HEIGHT),
                                          interpolation=cv2.INTER_LINEAR)

                # Add info overlay
                frame_count += 1
                info_text = f"Points: {len(current_selection)} | 'r'/SPACE: new random | +/-: change count | 'q': quit"
                cv2.putText(display_image, info_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                cv2.imshow(camera_window, display_image)
                cam.MV_CC_FreeImageBuffer(stOutFrame)

            # Handle keyboard
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r') or key == ord(' '):
                current_selection = select_points()
                need_update_projector = True
            elif key == ord('+') or key == ord('=') or key == 82:  # UP arrow
                num_points = min(num_points + 1, min(20, len(aligned_dots)))
                current_selection = select_points()
                need_update_projector = True
                print(f"Number of points: {num_points}")
            elif key == ord('-') or key == ord('_') or key == 84:  # DOWN arrow
                num_points = max(1, num_points - 1)
                current_selection = select_points()
                need_update_projector = True
                print(f"Number of points: {num_points}")
            elif key == ord('s'):
                filename = f"debug_task6_frame_{frame_count}.png"
                cv2.imwrite(filename, display_image)
                print(f"Saved: {filename}")

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        cv2.destroyAllWindows()
        cam.MV_CC_StopGrabbing()
        cam.MV_CC_CloseDevice()
        cam.MV_CC_DestroyHandle()
        MvCamera.MV_CC_Finalize()
        print("\nCamera closed successfully!")


if __name__ == "__main__":
    main()
