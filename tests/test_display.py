# -- coding: utf-8 --
"""
Test Display - Display image on projector and show ground truth on camera

This script:
1. Loads a 765x640 PNG image and displays it on the projector at img1 position
2. Loads ground truth positions from CSV
3. Opens the camera and overlays red circles on the ground truth positions

Usage:
    python test_display.py [image_path] [ground_truth_csv]

Arguments:
    image_path       - Path to 765x640 PNG image (default: output.png)
    ground_truth_csv - Path to ground truth CSV file (default: debug/origin.csv)
"""

import sys
import os
import numpy as np
import cv2
from screeninfo import get_monitors
from ctypes import *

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


# ============== Display Functions ==============
def monochrome_to_rgb(image):
    """Convert monochrome display image (height*3) to RGB format for display"""
    h, w = image.shape
    scaled_image = np.zeros((h // 3, w, 3), dtype=np.uint8)
    scaled_image[:, :, 0] = image[::3, :]    # R
    scaled_image[:, :, 1] = image[1::3, :]   # G
    scaled_image[:, :, 2] = image[2::3, :]   # B
    return scaled_image


def load_ground_truth_dots(csv_path):
    """Load ground truth camera positions from CSV file"""
    dots = []
    with open(csv_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split(',')
                if len(parts) >= 2:
                    try:
                        x = int(float(parts[0]))
                        y = int(float(parts[1]))
                        # Skip invalid points (negative or zero coordinates)
                        if x > 0 and y > 0:
                            dots.append((x, y))
                    except ValueError:
                        continue
    print(f"Loaded {len(dots)} valid ground truth dots from {csv_path}")
    return dots


def create_fullscreen_display(projector_img, display_width=2560, display_height=540, img_index=0):
    """
    Create full display image with projector image placed at specified position.

    The display is 2560x540 RGB which maps to 2560x1620 monochrome.
    """
    # Create monochrome display (3x height for RGB->Mono conversion)
    mono_height = display_height * 3  # 1620
    mono_display = np.zeros((mono_height, display_width), dtype=np.uint8)

    # Get center position
    center_x, center_y = IM_CENTERS[img_index]

    # Rotate image 90 degrees clockwise (like display.py does)
    rotated_img = cv2.rotate(projector_img, cv2.ROTATE_90_CLOCKWISE)
    h, w = rotated_img.shape[:2]

    # Calculate top-left position
    pos_x = center_x - w // 2
    pos_y = center_y - h // 2

    # Place the image
    if 0 <= pos_x and pos_x + w <= display_width and 0 <= pos_y and pos_y + h <= mono_height:
        mono_display[pos_y:pos_y + h, pos_x:pos_x + w] = rotated_img
    else:
        # Handle boundary cases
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

    # Convert to RGB for display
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


def main():
    print("=" * 60)
    print("Test Display - Show Image and Ground Truth Overlay")
    print("=" * 60)

    # Parse arguments
    if len(sys.argv) >= 2:
        image_path = sys.argv[1]
    else:
        image_path = os.path.join(os.path.dirname(__file__), "output.png")

    if len(sys.argv) >= 3:
        ground_truth_csv = sys.argv[2]
    else:
        ground_truth_csv = os.path.join(os.path.dirname(__file__), "debug", "origin_dots.csv")

    # Check files exist
    if not os.path.exists(image_path):
        print(f"Error: Image not found: {image_path}")
        return

    if not os.path.exists(ground_truth_csv):
        print(f"Error: Ground truth CSV not found: {ground_truth_csv}")
        return

    print(f"Image: {image_path}")
    print(f"Ground Truth: {ground_truth_csv}")

    # Load projector image
    projector_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if projector_img is None:
        print(f"Error: Could not load image: {image_path}")
        return

    h, w = projector_img.shape
    print(f"Loaded image: {w}x{h}")

    # Resize if needed
    if w != LCD_WINDOW_WIDTH or h != LCD_WINDOW_HEIGHT:
        print(f"Resizing image from {w}x{h} to {LCD_WINDOW_WIDTH}x{LCD_WINDOW_HEIGHT}")
        projector_img = cv2.resize(projector_img, (LCD_WINDOW_WIDTH, LCD_WINDOW_HEIGHT))

    # Load ground truth dots
    ground_truth_dots = load_ground_truth_dots(ground_truth_csv)

    # Get monitor info
    monitors = get_monitors()
    print(f"\nFound {len(monitors)} monitor(s):")
    for i, m in enumerate(monitors):
        print(f"  [{i}] {m.name}: {m.width}x{m.height} at ({m.x}, {m.y})")

    # Auto-detect the projector display by resolution (2560x540)
    projector_display_id = 1 if len(monitors) > 1 else 0
    for i, m in enumerate(monitors):
        if m.width == 2560 and m.height == 540:
            projector_display_id = i
            print(f"\nAuto-detected projector display: {i}")
            break

    projector_monitor = monitors[projector_display_id]
    print(f"Using display {projector_display_id}: {projector_monitor.width}x{projector_monitor.height}")

    # Create fullscreen display image
    display_img = create_fullscreen_display(
        projector_img,
        display_width=projector_monitor.width,
        display_height=projector_monitor.height,
        img_index=0  # img1
    )

    # Create projector window
    projector_window = "Projector - Test Display"
    cv2.namedWindow(projector_window, cv2.WINDOW_NORMAL)
    cv2.moveWindow(projector_window, projector_monitor.x, projector_monitor.y)
    cv2.setWindowProperty(projector_window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.imshow(projector_window, display_img)
    cv2.waitKey(100)  # Brief wait for display to update

    print("\nProjector display updated.")

    # Initialize camera
    print("\n--- Initializing Camera ---")
    MvCamera.MV_CC_Initialize()

    deviceList = enum_devices()
    if deviceList is None:
        MvCamera.MV_CC_Finalize()
        cv2.destroyAllWindows()
        return

    # Select first device
    nConnectionNum = 0
    print(f"Using device {nConnectionNum}")

    # Create camera object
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

    # Initialize frame output
    stOutFrame = MV_FRAME_OUT()
    memset(byref(stOutFrame), 0, sizeof(stOutFrame))

    # Start grabbing
    ret = cam.MV_CC_StartGrabbing()
    if ret != 0:
        print(f"Start grabbing failed! ret[0x{ret:x}]")
        cam.MV_CC_CloseDevice()
        cam.MV_CC_DestroyHandle()
        MvCamera.MV_CC_Finalize()
        cv2.destroyAllWindows()
        return

    print("\n--- Live View Started ---")
    print("Press 'q' to quit")
    print("Press 's' to save current frame")
    print("Press 't' to toggle ground truth overlay")

    # Create camera window
    camera_window = "Camera - Ground Truth Overlay"
    cv2.namedWindow(camera_window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(camera_window, DISPLAY_WIDTH, DISPLAY_HEIGHT)

    show_ground_truth = True
    frame_count = 0

    try:
        while True:
            # Get image buffer
            ret = cam.MV_CC_GetImageBuffer(stOutFrame, 1000)
            if ret == 0 and stOutFrame.pBufAddr is not None:
                nWidth = stOutFrame.stFrameInfo.nWidth
                nHeight = stOutFrame.stFrameInfo.nHeight
                nFrameLen = stOutFrame.stFrameInfo.nFrameLen
                enPixelType = stOutFrame.stFrameInfo.enPixelType

                # Convert to numpy array
                pData = (c_ubyte * nFrameLen)()
                cdll.msvcrt.memcpy(byref(pData), stOutFrame.pBufAddr, nFrameLen)

                # Process based on pixel format
                if enPixelType == PixelType_Gvsp_Mono8:
                    image = np.frombuffer(pData, dtype=np.uint8).reshape(nHeight, nWidth)
                elif enPixelType == PixelType_Gvsp_Mono10 or enPixelType == PixelType_Gvsp_Mono12:
                    image = np.frombuffer(pData, dtype=np.uint16).reshape(nHeight, nWidth)
                    image = (image / 16).astype(np.uint8)
                else:
                    image = np.frombuffer(pData, dtype=np.uint8)[:nWidth * nHeight].reshape(nHeight, nWidth)

                # Convert to BGR for colored overlay
                display_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

                # Draw ground truth dots as red circles
                if show_ground_truth:
                    for x, y in ground_truth_dots:
                        if 0 <= x < nWidth and 0 <= y < nHeight:
                            cv2.circle(display_image, (x, y), 3, (0, 0, 255), 1)

                # Resize for display
                display_image = cv2.resize(display_image, (DISPLAY_WIDTH, DISPLAY_HEIGHT),
                                          interpolation=cv2.INTER_LINEAR)

                # Add info overlay
                frame_count += 1
                info_text = f"Frame: {frame_count} | GT: {'ON' if show_ground_truth else 'OFF'} | Press 't' to toggle"
                cv2.putText(display_image, info_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                cv2.imshow(camera_window, display_image)

                # Release buffer
                cam.MV_CC_FreeImageBuffer(stOutFrame)
            else:
                if ret != 0x80000007:  # MV_E_NODATA
                    print(f"Get image failed! ret[0x{ret:x}]")

            # Handle keyboard
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('t'):
                show_ground_truth = not show_ground_truth
                print(f"Ground truth overlay: {'ON' if show_ground_truth else 'OFF'}")
            elif key == ord('s'):
                filename = f"test_display_capture_{frame_count}.png"
                cv2.imwrite(filename, display_image)
                print(f"Saved: {filename}")

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        cv2.destroyAllWindows()

        # Cleanup camera
        cam.MV_CC_StopGrabbing()
        cam.MV_CC_CloseDevice()
        cam.MV_CC_DestroyHandle()
        MvCamera.MV_CC_Finalize()

        print("\nCamera closed successfully!")


if __name__ == "__main__":
    main()
