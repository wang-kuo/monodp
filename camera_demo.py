# -- coding: utf-8 --
"""
HiKvision Camera OpenCV Demo
- Connects to HiKvision MV-CS050-10UM camera
- Displays live video using OpenCV
- Supports gamma correction and gain control
"""

import sys
import os
import argparse
import numpy as np
import cv2
from ctypes import *

# Add the HiKvision SDK path
sys.path.append(os.path.join(os.path.dirname(__file__), "Python", "MvImport"))
from MvCameraControl_class import *


def parse_args():
    parser = argparse.ArgumentParser(description="HiKvision Camera OpenCV Demo")
    parser.add_argument("--gain", type=float, default=0.0,
                        help="Gain value (dB). Camera specific range.")
    parser.add_argument("--gamma", type=float, default=2.2,
                        help="Gamma correction value (0.1 to 4.0). Default: 1.0 (no correction)")
    parser.add_argument("--gamma_enable", action="store_true",
                        help="Enable gamma correction on the camera")
    parser.add_argument("--exposure", type=float, default=10000.0,
                        help="Exposure time in microseconds. Default: 10000")
    parser.add_argument("--width", type=int, default=1280,
                        help="Display window width. Default: 1280 (fits 1920x1080 screen)")
    parser.add_argument("--height", type=int, default=1024,
                        help="Display window height. Default: 1024 (fits 1920x1080 screen with taskbar)")
    parser.add_argument("--cam_width", type=int, default=0,
                        help="Camera capture width. 0=max resolution. Set lower for faster capture.")
    parser.add_argument("--cam_height", type=int, default=0,
                        help="Camera capture height. 0=max resolution. Set lower for faster capture.")
    parser.add_argument("--trigger", action="store_true",
                        help="Enable hardware trigger mode")
    parser.add_argument("--trigger_source", type=int, default=0,
                        help="Trigger source line number (0=Line0, 1=Line1, 2=Line2). Default: 0")
    parser.add_argument("--trigger_edge", type=str, default="falling",
                        choices=["rising", "falling"],
                        help="Trigger activation edge. Default: falling")
    return parser.parse_args()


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

    print(f"Found {deviceList.nDeviceNum} device(s):")
    for i in range(deviceList.nDeviceNum):
        mvcc_dev_info = cast(deviceList.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO)).contents
        if mvcc_dev_info.nTLayerType == MV_USB_DEVICE:
            print(f"  [{i}] USB Device:")
            strModeName = ''.join([chr(c) for c in mvcc_dev_info.SpecialInfo.stUsb3VInfo.chModelName if c != 0])
            print(f"      Model: {strModeName}")
            strSerialNumber = ''.join([chr(c) for c in mvcc_dev_info.SpecialInfo.stUsb3VInfo.chSerialNumber if c != 0])
            print(f"      Serial: {strSerialNumber}")
        elif mvcc_dev_info.nTLayerType == MV_GIGE_DEVICE:
            print(f"  [{i}] GigE Device:")
            strModeName = ''.join([chr(c) for c in mvcc_dev_info.SpecialInfo.stGigEInfo.chModelName if c != 0])
            print(f"      Model: {strModeName}")
            nip1 = (mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0xff000000) >> 24
            nip2 = (mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x00ff0000) >> 16
            nip3 = (mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x0000ff00) >> 8
            nip4 = mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x000000ff
            print(f"      IP: {nip1}.{nip2}.{nip3}.{nip4}")

    return deviceList


def set_gain(cam, gain_value):
    """Set the camera gain value"""
    # Disable auto gain first
    ret = cam.MV_CC_SetEnumValue("GainAuto", 0)
    if ret != 0:
        print(f"Warning: Set GainAuto off failed! ret[0x{ret:x}]")

    # Set gain value
    ret = cam.MV_CC_SetFloatValue("Gain", float(gain_value))
    if ret != 0:
        print(f"Set gain failed! ret[0x{ret:x}]")
        return ret
    print(f"Gain set to: {gain_value} dB")
    return 0


def set_gamma(cam, gamma_value, enable=True):
    """Enable and set gamma correction on the camera"""
    if enable:
        # Enable gamma correction
        ret = cam.MV_CC_SetBoolValue("GammaEnable", True)
        if ret != 0:
            print(f"Warning: Enable gamma failed! ret[0x{ret:x}]")
            print("Gamma correction may not be supported by this camera.")
            return ret

        # Set gamma value (valid range: 0.1 to 4.0)
        gamma_value = max(0.1, min(4.0, gamma_value))
        ret = cam.MV_CC_SetFloatValue("Gamma", float(gamma_value))
        if ret != 0:
            print(f"Warning: Set gamma value failed! ret[0x{ret:x}]")
            return ret
        print(f"Gamma correction enabled with value: {gamma_value}")
    else:
        ret = cam.MV_CC_SetBoolValue("GammaEnable", False)
        if ret != 0:
            print(f"Warning: Disable gamma failed! ret[0x{ret:x}]")
        else:
            print("Gamma correction disabled")
    return 0


def set_exposure(cam, exposure_time):
    """Set the camera exposure time"""
    # Disable auto exposure first
    ret = cam.MV_CC_SetEnumValue("ExposureAuto", 0)
    if ret != 0:
        print(f"Warning: Set ExposureAuto off failed! ret[0x{ret:x}]")

    # Set exposure time
    ret = cam.MV_CC_SetFloatValue("ExposureTime", float(exposure_time))
    if ret != 0:
        print(f"Set exposure time failed! ret[0x{ret:x}]")
        return ret
    print(f"Exposure time set to: {exposure_time} us")
    return 0


def set_trigger_mode(cam, enable=True, source_line=0, edge="falling"):
    """
    Configure hardware trigger mode

    Args:
        cam: Camera object
        enable: True to enable trigger mode, False for continuous mode
        source_line: Trigger source line (0=Line0, 1=Line1, 2=Line2, 7=Software)
        edge: Trigger edge - "rising" or "falling"
    """
    if not enable:
        # Disable trigger mode (continuous acquisition)
        ret = cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
        if ret != 0:
            print(f"Disable trigger mode failed! ret[0x{ret:x}]")
            return ret
        print("Trigger mode: OFF (continuous)")
        return 0

    # Enable trigger mode
    ret = cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_ON)
    if ret != 0:
        print(f"Enable trigger mode failed! ret[0x{ret:x}]")
        return ret

    # Set trigger source
    # Line0=0, Line1=1, Line2=2, Line3=3, Counter0=4, Software=7, FrequencyConverter=8
    ret = cam.MV_CC_SetEnumValue("TriggerSource", source_line)
    if ret != 0:
        print(f"Set trigger source failed! ret[0x{ret:x}]")
        return ret

    # Set trigger activation edge
    # RisingEdge=0, FallingEdge=1, LevelHigh=2, LevelLow=3
    edge_value = 1 if edge.lower() == "falling" else 0
    ret = cam.MV_CC_SetEnumValue("TriggerActivation", edge_value)
    if ret != 0:
        print(f"Set trigger activation failed! ret[0x{ret:x}]")
        return ret

    source_names = {0: "Line0", 1: "Line1", 2: "Line2", 3: "Line3", 7: "Software"}
    source_name = source_names.get(source_line, f"Unknown({source_line})")
    print(f"Trigger mode: ON")
    print(f"  Source: {source_name}")
    print(f"  Edge: {edge.capitalize()}")
    return 0


def set_camera_resolution(cam, width, height):
    """
    Set camera capture resolution (ROI)

    Args:
        cam: Camera object
        width: Desired width (0 = max)
        height: Desired height (0 = max)
    """
    if width == 0 and height == 0:
        print("Camera resolution: Using maximum (default)")
        return 0

    # Get max resolution
    stIntValue = MVCC_INTVALUE_EX()
    memset(byref(stIntValue), 0, sizeof(MVCC_INTVALUE_EX))

    ret = cam.MV_CC_GetIntValueEx("WidthMax", stIntValue)
    max_width = stIntValue.nCurValue if ret == 0 else 2448

    ret = cam.MV_CC_GetIntValueEx("HeightMax", stIntValue)
    max_height = stIntValue.nCurValue if ret == 0 else 2048

    # Use max if 0 specified
    target_width = width if width > 0 else max_width
    target_height = height if height > 0 else max_height

    # Ensure within bounds
    target_width = min(target_width, max_width)
    target_height = min(target_height, max_height)

    # Width/Height often need to be multiples of certain values (e.g., 4 or 8)
    target_width = (target_width // 8) * 8
    target_height = (target_height // 8) * 8

    # Center the ROI (set offset)
    offset_x = ((max_width - target_width) // 2 // 8) * 8
    offset_y = ((max_height - target_height) // 2 // 8) * 8

    # Set offset first (must be done before changing width/height)
    ret = cam.MV_CC_SetIntValueEx("OffsetX", offset_x)
    if ret != 0:
        print(f"Warning: Set OffsetX failed! ret[0x{ret:x}]")

    ret = cam.MV_CC_SetIntValueEx("OffsetY", offset_y)
    if ret != 0:
        print(f"Warning: Set OffsetY failed! ret[0x{ret:x}]")

    # Set width and height
    ret = cam.MV_CC_SetIntValueEx("Width", target_width)
    if ret != 0:
        print(f"Set Width failed! ret[0x{ret:x}]")
        return ret

    ret = cam.MV_CC_SetIntValueEx("Height", target_height)
    if ret != 0:
        print(f"Set Height failed! ret[0x{ret:x}]")
        return ret

    print(f"Camera resolution set to: {target_width} x {target_height}")
    return 0


def get_current_parameters(cam):
    """Get and display current camera parameters"""
    # Get frame rate
    stFloatParam = MVCC_FLOATVALUE()
    memset(byref(stFloatParam), 0, sizeof(MVCC_FLOATVALUE))
    ret = cam.MV_CC_GetFloatValue("AcquisitionFrameRate", stFloatParam)
    if ret == 0:
        print(f"Current Frame Rate: {stFloatParam.fCurValue:.2f} fps")

    # Get exposure time
    ret = cam.MV_CC_GetFloatValue("ExposureTime", stFloatParam)
    if ret == 0:
        print(f"Current Exposure Time: {stFloatParam.fCurValue:.2f} us")

    # Get gain
    ret = cam.MV_CC_GetFloatValue("Gain", stFloatParam)
    if ret == 0:
        print(f"Current Gain: {stFloatParam.fCurValue:.2f} dB")

    # Get gamma (if supported)
    ret = cam.MV_CC_GetFloatValue("Gamma", stFloatParam)
    if ret == 0:
        print(f"Current Gamma: {stFloatParam.fCurValue:.2f}")


def main():
    args = parse_args()

    print("=" * 50)
    print("HiKvision Camera OpenCV Demo")
    print("=" * 50)

    # Initialize SDK
    MvCamera.MV_CC_Initialize()

    # Enumerate devices
    deviceList = enum_devices()
    if deviceList is None:
        MvCamera.MV_CC_Finalize()
        return

    # Select device (use first device by default)
    if deviceList.nDeviceNum == 1:
        nConnectionNum = 0
    else:
        try:
            nConnectionNum = int(input("Select device number: "))
            if nConnectionNum >= deviceList.nDeviceNum:
                print("Invalid selection!")
                MvCamera.MV_CC_Finalize()
                return
        except ValueError:
            print("Invalid input!")
            MvCamera.MV_CC_Finalize()
            return

    # Create camera object
    cam = MvCamera()

    # Get device info
    stDeviceList = cast(deviceList.pDeviceInfo[nConnectionNum], POINTER(MV_CC_DEVICE_INFO)).contents

    # Create handle
    ret = cam.MV_CC_CreateHandle(stDeviceList)
    if ret != 0:
        print(f"Create handle failed! ret[0x{ret:x}]")
        MvCamera.MV_CC_Finalize()
        return

    # Open device
    ret = cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
    if ret != 0:
        print(f"Open device failed! ret[0x{ret:x}]")
        cam.MV_CC_DestroyHandle()
        MvCamera.MV_CC_Finalize()
        return

    print("\nCamera opened successfully!")

    # Set optimal packet size for GigE cameras
    if stDeviceList.nTLayerType == MV_GIGE_DEVICE:
        nPacketSize = cam.MV_CC_GetOptimalPacketSize()
        if int(nPacketSize) > 0:
            ret = cam.MV_CC_SetIntValue("GevSCPSPacketSize", nPacketSize)
            if ret != 0:
                print(f"Warning: Set packet size failed! ret[0x{ret:x}]")

    # Set camera parameters
    print("\n--- Setting Camera Parameters ---")
    set_camera_resolution(cam, args.cam_width, args.cam_height)
    set_exposure(cam, args.exposure)
    set_gain(cam, args.gain)
    if args.gamma_enable:
        set_gamma(cam, args.gamma, enable=True)

    # Set trigger mode
    if args.trigger:
        set_trigger_mode(cam, enable=True, source_line=args.trigger_source, edge=args.trigger_edge)
    else:
        set_trigger_mode(cam, enable=False)

    print("\n--- Current Camera Parameters ---")
    get_current_parameters(cam)

    # Get image size info
    stIntValue = MVCC_INTVALUE_EX()
    memset(byref(stIntValue), 0, sizeof(MVCC_INTVALUE_EX))
    ret = cam.MV_CC_GetIntValueEx("Width", stIntValue)
    nWidth = stIntValue.nCurValue if ret == 0 else 2448

    ret = cam.MV_CC_GetIntValueEx("Height", stIntValue)
    nHeight = stIntValue.nCurValue if ret == 0 else 2048

    print(f"\nImage Size: {nWidth} x {nHeight}")

    # Initialize frame output structure
    stOutFrame = MV_FRAME_OUT()
    memset(byref(stOutFrame), 0, sizeof(stOutFrame))

    # Start grabbing
    ret = cam.MV_CC_StartGrabbing()
    if ret != 0:
        print(f"Start grabbing failed! ret[0x{ret:x}]")
        cam.MV_CC_CloseDevice()
        cam.MV_CC_DestroyHandle()
        MvCamera.MV_CC_Finalize()
        return

    print("\n--- Live View Started ---")
    print("Press 'q' to quit")
    print("Press 'g' to increase gain, 'G' to decrease gain")
    print("Press 'e' to increase exposure, 'E' to decrease exposure")
    print("Press 'r' to reset to default settings")
    print("Press 's' to save current frame")
    if args.trigger:
        print("Press 't' to send software trigger (if source is Software)")

    # Create OpenCV window
    cv2.namedWindow("HiKvision Camera", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("HiKvision Camera", args.width, args.height)

    current_gain = args.gain
    current_exposure = args.exposure
    frame_count = 0

    try:
        while True:
            # Get image buffer
            ret = cam.MV_CC_GetImageBuffer(stOutFrame, 1000)
            if ret == 0 and stOutFrame.pBufAddr is not None:
                # Get frame info
                nWidth = stOutFrame.stFrameInfo.nWidth
                nHeight = stOutFrame.stFrameInfo.nHeight
                nFrameLen = stOutFrame.stFrameInfo.nFrameLen
                enPixelType = stOutFrame.stFrameInfo.enPixelType

                # Convert to numpy array
                pData = (c_ubyte * nFrameLen)()
                cdll.msvcrt.memcpy(byref(pData), stOutFrame.pBufAddr, nFrameLen)

                # Check pixel format and convert to displayable format
                if enPixelType == PixelType_Gvsp_Mono8:
                    # Mono8 format - direct conversion
                    image = np.frombuffer(pData, dtype=np.uint8).reshape(nHeight, nWidth)
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                elif enPixelType == PixelType_Gvsp_Mono10 or enPixelType == PixelType_Gvsp_Mono12:
                    # Mono10/12 format - need to convert to 8-bit
                    image = np.frombuffer(pData, dtype=np.uint16).reshape(nHeight, nWidth)
                    image = (image / 16).astype(np.uint8)  # Convert 12-bit to 8-bit
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                else:
                    # For other formats, try to use SDK pixel conversion
                    # Allocate buffer for converted image
                    nConvertSize = nWidth * nHeight * 3
                    pConvertData = (c_ubyte * nConvertSize)()

                    stConvertParam = MV_CC_PIXEL_CONVERT_PARAM_EX()
                    memset(byref(stConvertParam), 0, sizeof(stConvertParam))
                    stConvertParam.nWidth = nWidth
                    stConvertParam.nHeight = nHeight
                    stConvertParam.pSrcData = stOutFrame.pBufAddr
                    stConvertParam.nSrcDataLen = nFrameLen
                    stConvertParam.enSrcPixelType = enPixelType
                    stConvertParam.enDstPixelType = PixelType_Gvsp_BGR8_Packed
                    stConvertParam.pDstBuffer = pConvertData
                    stConvertParam.nDstBufferSize = nConvertSize

                    ret = cam.MV_CC_ConvertPixelTypeEx(stConvertParam)
                    if ret == 0:
                        image = np.frombuffer(pConvertData, dtype=np.uint8).reshape(nHeight, nWidth, 3)
                    else:
                        # Fallback: try as Mono8
                        image = np.frombuffer(pData, dtype=np.uint8)[:nWidth*nHeight].reshape(nHeight, nWidth)
                        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

                # Resize image to fit display window while maintaining aspect ratio
                img_h, img_w = image.shape[:2]
                scale = min(args.width / img_w, args.height / img_h)
                new_w = int(img_w * scale)
                new_h = int(img_h * scale)
                display_image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

                # Add info overlay
                frame_count += 1
                fps_text = f"Frame: {frame_count} | Gain: {current_gain:.1f}dB | Exp: {current_exposure:.0f}us | {img_w}x{img_h}"
                cv2.putText(display_image, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # Display image
                cv2.imshow("HiKvision Camera", display_image)

                # Release buffer
                cam.MV_CC_FreeImageBuffer(stOutFrame)
            else:
                # 0x80000007 = MV_E_NODATA (no data, normal in trigger mode)
                if ret != 0x80000007:
                    print(f"Get image failed! ret[0x{ret:x}]")

            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('g'):
                current_gain = min(current_gain + 1.0, 24.0)
                set_gain(cam, current_gain)
            elif key == ord('G'):
                current_gain = max(current_gain - 1.0, 0.0)
                set_gain(cam, current_gain)
            elif key == ord('e'):
                current_exposure = min(current_exposure * 1.2, 1000000.0)
                set_exposure(cam, current_exposure)
            elif key == ord('E'):
                current_exposure = max(current_exposure / 1.2, 100.0)
                set_exposure(cam, current_exposure)
            elif key == ord('r'):
                current_gain = 0.0
                current_exposure = 10000.0
                set_gain(cam, current_gain)
                set_exposure(cam, current_exposure)
            elif key == ord('s'):
                filename = f"capture_{frame_count}.png"
                cv2.imwrite(filename, image)
                print(f"Saved: {filename}")
            elif key == ord('t') and args.trigger:
                # Send software trigger command
                ret = cam.MV_CC_SetCommandValue("TriggerSoftware")
                if ret == 0:
                    print("Software trigger sent")
                else:
                    print(f"Software trigger failed! ret[0x{ret:x}]")

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        # Cleanup
        cv2.destroyAllWindows()

        # Stop grabbing
        ret = cam.MV_CC_StopGrabbing()
        if ret != 0:
            print(f"Stop grabbing failed! ret[0x{ret:x}]")

        # Close device
        ret = cam.MV_CC_CloseDevice()
        if ret != 0:
            print(f"Close device failed! ret[0x{ret:x}]")

        # Destroy handle
        ret = cam.MV_CC_DestroyHandle()
        if ret != 0:
            print(f"Destroy handle failed! ret[0x{ret:x}]")

        # Finalize SDK
        MvCamera.MV_CC_Finalize()

        print("\nCamera closed successfully!")


if __name__ == "__main__":
    main()
