# -- coding: utf-8 --
"""
HiKvision Camera Class
- Connects to HiKvision MV-CS050-10UM camera
- Supports configuration from JSON file
- Supports gamma correction, gain control, and trigger mode
"""

import sys
import os
import json
import numpy as np
import cv2
from ctypes import *

# Add the HiKvision SDK path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "vendor", "MvImport"))
from MvCameraControl_class import *


class Camera:
    """
    HiKvision Camera wrapper class with JSON configuration support.

    Note: Camera always captures at full resolution (2448x2048).
    The display_window setting only affects the preview window size for viewing.
    """

    # Fixed capture resolution (not configurable)
    CAPTURE_WIDTH = 2448
    CAPTURE_HEIGHT = 2048

    DEFAULT_CONFIG = {
        "exposure_time": 10000.0,
        "gain": 0.0,
        "gamma": 2.2,
        "gamma_enable": False,
        "trigger": {
            "enable": False,
            "source": 0,
            "edge": "falling"
        },
        "preview": {
            "width": 1280,
            "height": 1024
        }
    }

    def __init__(self, config_path: str = None, device_index: int = None):
        """
        Initialize the camera.

        Args:
            config_path: Path to JSON configuration file. If None, uses default config.
            device_index: Camera device index. If None, auto-selects (first if only one).
        """
        self.config = self._load_config(config_path)
        self.cam = None
        self.device_list = None
        self.device_index = device_index
        self.is_grabbing = False
        self.frame_out = None
        self.width = 0
        self.height = 0

    def _load_config(self, config_path: str) -> dict:
        """Load configuration from JSON file."""
        config = self.DEFAULT_CONFIG.copy()
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                loaded = json.load(f)
                # Deep merge for nested dicts
                for key, value in loaded.items():
                    if isinstance(value, dict) and key in config:
                        config[key].update(value)
                    else:
                        config[key] = value
        return config

    def save_config(self, config_path: str):
        """Save current configuration to JSON file."""
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=4)

    @staticmethod
    def enum_devices():
        """Enumerate all connected devices."""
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
        devices = []
        for i in range(deviceList.nDeviceNum):
            mvcc_dev_info = cast(deviceList.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO)).contents
            device_info = {"index": i}
            if mvcc_dev_info.nTLayerType == MV_USB_DEVICE:
                device_info["type"] = "USB"
                device_info["model"] = ''.join([chr(c) for c in mvcc_dev_info.SpecialInfo.stUsb3VInfo.chModelName if c != 0])
                device_info["serial"] = ''.join([chr(c) for c in mvcc_dev_info.SpecialInfo.stUsb3VInfo.chSerialNumber if c != 0])
                print(f"  [{i}] USB Device: {device_info['model']} (SN: {device_info['serial']})")
            elif mvcc_dev_info.nTLayerType == MV_GIGE_DEVICE:
                device_info["type"] = "GigE"
                device_info["model"] = ''.join([chr(c) for c in mvcc_dev_info.SpecialInfo.stGigEInfo.chModelName if c != 0])
                nip1 = (mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0xff000000) >> 24
                nip2 = (mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x00ff0000) >> 16
                nip3 = (mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x0000ff00) >> 8
                nip4 = mvcc_dev_info.SpecialInfo.stGigEInfo.nCurrentIp & 0x000000ff
                device_info["ip"] = f"{nip1}.{nip2}.{nip3}.{nip4}"
                print(f"  [{i}] GigE Device: {device_info['model']} (IP: {device_info['ip']})")
            devices.append(device_info)
        return deviceList, devices

    def open(self, device_index: int = None) -> bool:
        """
        Open and initialize the camera.

        Args:
            device_index: Camera device index. Overrides constructor value.

        Returns:
            True if successful, False otherwise.
        """
        # Initialize SDK
        MvCamera.MV_CC_Initialize()

        # Enumerate devices
        result = self.enum_devices()
        if result is None:
            MvCamera.MV_CC_Finalize()
            return False

        self.device_list, devices = result

        # Select device
        if device_index is not None:
            self.device_index = device_index

        if self.device_index is None:
            if self.device_list.nDeviceNum == 1:
                self.device_index = 0
            else:
                try:
                    self.device_index = int(input("Select device number: "))
                except ValueError:
                    print("Invalid input!")
                    MvCamera.MV_CC_Finalize()
                    return False

        if self.device_index >= self.device_list.nDeviceNum:
            print("Invalid device index!")
            MvCamera.MV_CC_Finalize()
            return False

        # Create camera object
        self.cam = MvCamera()

        # Get device info
        stDeviceList = cast(self.device_list.pDeviceInfo[self.device_index],
                           POINTER(MV_CC_DEVICE_INFO)).contents

        # Create handle
        ret = self.cam.MV_CC_CreateHandle(stDeviceList)
        if ret != 0:
            print(f"Create handle failed! ret[0x{ret:x}]")
            MvCamera.MV_CC_Finalize()
            return False

        # Open device
        ret = self.cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
        if ret != 0:
            print(f"Open device failed! ret[0x{ret:x}]")
            self.cam.MV_CC_DestroyHandle()
            MvCamera.MV_CC_Finalize()
            return False

        print("\nCamera opened successfully!")

        # Set optimal packet size for GigE cameras
        if stDeviceList.nTLayerType == MV_GIGE_DEVICE:
            nPacketSize = self.cam.MV_CC_GetOptimalPacketSize()
            if int(nPacketSize) > 0:
                ret = self.cam.MV_CC_SetIntValue("GevSCPSPacketSize", nPacketSize)
                if ret != 0:
                    print(f"Warning: Set packet size failed! ret[0x{ret:x}]")

        # Apply configuration
        self._apply_config()

        # Get image dimensions
        self._update_dimensions()

        # Initialize frame output structure
        self.frame_out = MV_FRAME_OUT()
        memset(byref(self.frame_out), 0, sizeof(self.frame_out))

        return True

    def _apply_config(self):
        """Apply configuration settings to camera."""
        print("\n--- Applying Camera Configuration ---")

        # Camera always uses full resolution
        print(f"Capture resolution: {self.CAPTURE_WIDTH} x {self.CAPTURE_HEIGHT} (fixed)")

        # Set exposure
        self.set_exposure(self.config.get("exposure_time", 10000.0))

        # Set gain
        self.set_gain(self.config.get("gain", 0.0))

        # Set gamma
        if self.config.get("gamma_enable", False):
            self.set_gamma(self.config.get("gamma", 2.2), enable=True)

        # Set trigger mode
        trigger = self.config.get("trigger", {})
        if trigger.get("enable", False):
            self.set_trigger_mode(
                enable=True,
                source_line=trigger.get("source", 0),
                edge=trigger.get("edge", "falling")
            )
        else:
            self.set_trigger_mode(enable=False)

    def _update_dimensions(self):
        """Update stored image dimensions from camera."""
        stIntValue = MVCC_INTVALUE_EX()
        memset(byref(stIntValue), 0, sizeof(MVCC_INTVALUE_EX))
        ret = self.cam.MV_CC_GetIntValueEx("Width", stIntValue)
        self.width = stIntValue.nCurValue if ret == 0 else 2448

        ret = self.cam.MV_CC_GetIntValueEx("Height", stIntValue)
        self.height = stIntValue.nCurValue if ret == 0 else 2048

        print(f"Image Size: {self.width} x {self.height}")

    def set_gain(self, gain_value: float) -> int:
        """Set the camera gain value."""
        # Disable auto gain first
        ret = self.cam.MV_CC_SetEnumValue("GainAuto", 0)
        if ret != 0:
            print(f"Warning: Set GainAuto off failed! ret[0x{ret:x}]")

        # Set gain value
        ret = self.cam.MV_CC_SetFloatValue("Gain", float(gain_value))
        if ret != 0:
            print(f"Set gain failed! ret[0x{ret:x}]")
            return ret

        self.config["gain"] = gain_value
        print(f"Gain set to: {gain_value} dB")
        return 0

    def set_gamma(self, gamma_value: float, enable: bool = True) -> int:
        """Enable and set gamma correction on the camera."""
        if enable:
            ret = self.cam.MV_CC_SetBoolValue("GammaEnable", True)
            if ret != 0:
                print(f"Warning: Enable gamma failed! ret[0x{ret:x}]")
                return ret

            gamma_value = max(0.1, min(4.0, gamma_value))
            ret = self.cam.MV_CC_SetFloatValue("Gamma", float(gamma_value))
            if ret != 0:
                print(f"Warning: Set gamma value failed! ret[0x{ret:x}]")
                return ret
            print(f"Gamma correction enabled with value: {gamma_value}")
        else:
            ret = self.cam.MV_CC_SetBoolValue("GammaEnable", False)
            if ret != 0:
                print(f"Warning: Disable gamma failed! ret[0x{ret:x}]")
            else:
                print("Gamma correction disabled")

        self.config["gamma"] = gamma_value
        self.config["gamma_enable"] = enable
        return 0

    def set_exposure(self, exposure_time: float) -> int:
        """Set the camera exposure time in microseconds."""
        ret = self.cam.MV_CC_SetEnumValue("ExposureAuto", 0)
        if ret != 0:
            print(f"Warning: Set ExposureAuto off failed! ret[0x{ret:x}]")

        ret = self.cam.MV_CC_SetFloatValue("ExposureTime", float(exposure_time))
        if ret != 0:
            print(f"Set exposure time failed! ret[0x{ret:x}]")
            return ret

        self.config["exposure_time"] = exposure_time
        print(f"Exposure time set to: {exposure_time} us")
        return 0

    def set_trigger_mode(self, enable: bool = True, source_line: int = 0, edge: str = "falling") -> int:
        """
        Configure hardware trigger mode.

        Args:
            enable: True to enable trigger mode, False for continuous mode
            source_line: Trigger source line (0=Line0, 1=Line1, 2=Line2, 7=Software)
            edge: Trigger edge - "rising" or "falling"
        """
        if not enable:
            ret = self.cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
            if ret != 0:
                print(f"Disable trigger mode failed! ret[0x{ret:x}]")
                return ret
            print("Trigger mode: OFF (continuous)")
            self.config["trigger"]["enable"] = False
            return 0

        ret = self.cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_ON)
        if ret != 0:
            print(f"Enable trigger mode failed! ret[0x{ret:x}]")
            return ret

        ret = self.cam.MV_CC_SetEnumValue("TriggerSource", source_line)
        if ret != 0:
            print(f"Set trigger source failed! ret[0x{ret:x}]")
            return ret

        edge_value = 1 if edge.lower() == "falling" else 0
        ret = self.cam.MV_CC_SetEnumValue("TriggerActivation", edge_value)
        if ret != 0:
            print(f"Set trigger activation failed! ret[0x{ret:x}]")
            return ret

        source_names = {0: "Line0", 1: "Line1", 2: "Line2", 3: "Line3", 7: "Software"}
        source_name = source_names.get(source_line, f"Unknown({source_line})")
        print(f"Trigger mode: ON (Source: {source_name}, Edge: {edge.capitalize()})")

        self.config["trigger"]["enable"] = True
        self.config["trigger"]["source"] = source_line
        self.config["trigger"]["edge"] = edge
        return 0

    def get_preview_size(self) -> tuple:
        """
        Get the preview window size from config.

        Returns:
            Tuple of (width, height) for preview display
        """
        preview = self.config.get("preview", {})
        return (preview.get("width", 1280), preview.get("height", 1024))

    def set_preview_size(self, width: int, height: int):
        """
        Set the preview window size (only affects display, not capture).

        Args:
            width: Preview window width
            height: Preview window height
        """
        if "preview" not in self.config:
            self.config["preview"] = {}
        self.config["preview"]["width"] = width
        self.config["preview"]["height"] = height
        print(f"Preview size set to: {width} x {height}")

    def start_grabbing(self) -> bool:
        """Start image acquisition."""
        ret = self.cam.MV_CC_StartGrabbing()
        if ret != 0:
            print(f"Start grabbing failed! ret[0x{ret:x}]")
            return False
        self.is_grabbing = True
        print("Grabbing started")
        return True

    def stop_grabbing(self) -> bool:
        """Stop image acquisition."""
        ret = self.cam.MV_CC_StopGrabbing()
        if ret != 0:
            print(f"Stop grabbing failed! ret[0x{ret:x}]")
            return False
        self.is_grabbing = False
        print("Grabbing stopped")
        return True

    def grab_frame(self, timeout_ms: int = 1000) -> np.ndarray:
        """
        Grab a single frame from the camera.

        Args:
            timeout_ms: Timeout in milliseconds

        Returns:
            Image as numpy array (BGR), or None on failure
        """
        if not self.is_grabbing:
            return None

        ret = self.cam.MV_CC_GetImageBuffer(self.frame_out, timeout_ms)
        if ret != 0 or self.frame_out.pBufAddr is None:
            if ret != 0x80000007:  # MV_E_NODATA
                print(f"Get image failed! ret[0x{ret:x}]")
            return None

        nWidth = self.frame_out.stFrameInfo.nWidth
        nHeight = self.frame_out.stFrameInfo.nHeight
        nFrameLen = self.frame_out.stFrameInfo.nFrameLen
        enPixelType = self.frame_out.stFrameInfo.enPixelType

        pData = (c_ubyte * nFrameLen)()
        cdll.msvcrt.memcpy(byref(pData), self.frame_out.pBufAddr, nFrameLen)

        if enPixelType == PixelType_Gvsp_Mono8:
            image = np.frombuffer(pData, dtype=np.uint8).reshape(nHeight, nWidth)
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif enPixelType == PixelType_Gvsp_Mono10 or enPixelType == PixelType_Gvsp_Mono12:
            image = np.frombuffer(pData, dtype=np.uint16).reshape(nHeight, nWidth)
            image = (image / 16).astype(np.uint8)
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            nConvertSize = nWidth * nHeight * 3
            pConvertData = (c_ubyte * nConvertSize)()

            stConvertParam = MV_CC_PIXEL_CONVERT_PARAM_EX()
            memset(byref(stConvertParam), 0, sizeof(stConvertParam))
            stConvertParam.nWidth = nWidth
            stConvertParam.nHeight = nHeight
            stConvertParam.pSrcData = self.frame_out.pBufAddr
            stConvertParam.nSrcDataLen = nFrameLen
            stConvertParam.enSrcPixelType = enPixelType
            stConvertParam.enDstPixelType = PixelType_Gvsp_BGR8_Packed
            stConvertParam.pDstBuffer = pConvertData
            stConvertParam.nDstBufferSize = nConvertSize

            ret = self.cam.MV_CC_ConvertPixelTypeEx(stConvertParam)
            if ret == 0:
                image = np.frombuffer(pConvertData, dtype=np.uint8).reshape(nHeight, nWidth, 3)
            else:
                image = np.frombuffer(pData, dtype=np.uint8)[:nWidth*nHeight].reshape(nHeight, nWidth)
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        self.cam.MV_CC_FreeImageBuffer(self.frame_out)
        return image

    def grab_frame_gray(self, timeout_ms: int = 1000) -> np.ndarray:
        """
        Grab a single frame from the camera and return as grayscale.

        Args:
            timeout_ms: Timeout in milliseconds

        Returns:
            Image as numpy array (grayscale), or None on failure
        """
        if not self.is_grabbing:
            return None

        ret = self.cam.MV_CC_GetImageBuffer(self.frame_out, timeout_ms)
        if ret != 0 or self.frame_out.pBufAddr is None:
            if ret != 0x80000007:  # MV_E_NODATA
                print(f"Get image failed! ret[0x{ret:x}]")
            return None

        nWidth = self.frame_out.stFrameInfo.nWidth
        nHeight = self.frame_out.stFrameInfo.nHeight
        nFrameLen = self.frame_out.stFrameInfo.nFrameLen
        enPixelType = self.frame_out.stFrameInfo.enPixelType

        pData = (c_ubyte * nFrameLen)()
        cdll.msvcrt.memcpy(byref(pData), self.frame_out.pBufAddr, nFrameLen)

        if enPixelType == PixelType_Gvsp_Mono8:
            image = np.frombuffer(pData, dtype=np.uint8).reshape(nHeight, nWidth)
        elif enPixelType == PixelType_Gvsp_Mono10 or enPixelType == PixelType_Gvsp_Mono12:
            image = np.frombuffer(pData, dtype=np.uint16).reshape(nHeight, nWidth)
            image = (image / 16).astype(np.uint8)
        else:
            # For color images, convert to grayscale
            image = np.frombuffer(pData, dtype=np.uint8)[:nWidth*nHeight].reshape(nHeight, nWidth)

        self.cam.MV_CC_FreeImageBuffer(self.frame_out)
        return image.copy()

    def send_software_trigger(self) -> bool:
        """Send a software trigger command."""
        ret = self.cam.MV_CC_SetCommandValue("TriggerSoftware")
        if ret == 0:
            return True
        print(f"Software trigger failed! ret[0x{ret:x}]")
        return False

    def get_parameters(self) -> dict:
        """Get current camera parameters."""
        params = {}
        stFloatParam = MVCC_FLOATVALUE()
        memset(byref(stFloatParam), 0, sizeof(MVCC_FLOATVALUE))

        ret = self.cam.MV_CC_GetFloatValue("AcquisitionFrameRate", stFloatParam)
        if ret == 0:
            params["frame_rate"] = stFloatParam.fCurValue

        ret = self.cam.MV_CC_GetFloatValue("ExposureTime", stFloatParam)
        if ret == 0:
            params["exposure_time"] = stFloatParam.fCurValue

        ret = self.cam.MV_CC_GetFloatValue("Gain", stFloatParam)
        if ret == 0:
            params["gain"] = stFloatParam.fCurValue

        ret = self.cam.MV_CC_GetFloatValue("Gamma", stFloatParam)
        if ret == 0:
            params["gamma"] = stFloatParam.fCurValue

        return params

    def close(self):
        """Close the camera and release resources."""
        if self.is_grabbing:
            self.stop_grabbing()

        if self.cam:
            self.cam.MV_CC_CloseDevice()
            self.cam.MV_CC_DestroyHandle()

        MvCamera.MV_CC_Finalize()
        print("Camera closed successfully!")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
        return False


def main():
    """Demo: Interactive camera view with keyboard controls."""
    import argparse

    parser = argparse.ArgumentParser(description="HiKvision Camera Demo")
    parser.add_argument("--config", type=str, default="configs/cam_config.json",
                        help="Path to camera configuration file")
    parser.add_argument("--device", type=int, default=None,
                        help="Camera device index")
    args = parser.parse_args()

    camera = Camera(config_path=args.config, device_index=args.device)

    if not camera.open():
        return

    camera.start_grabbing()

    print("\n--- Live View Started ---")
    print("Press 'q' to quit")
    print("Press 'g/G' to increase/decrease gain")
    print("Press 'e/E' to increase/decrease exposure")
    print("Press 's' to save current frame")

    cv2.namedWindow("Camera", cv2.WINDOW_NORMAL)
    preview_w, preview_h = camera.get_preview_size()
    cv2.resizeWindow("Camera", preview_w, preview_h)

    frame_count = 0

    try:
        while True:
            frame = camera.grab_frame()
            if frame is not None:
                frame_count += 1
                params = camera.get_parameters()
                info = f"Frame: {frame_count} | Gain: {params.get('gain', 0):.1f}dB | Exp: {params.get('exposure_time', 0):.0f}us"

                display = cv2.resize(frame, (preview_w, preview_h))
                cv2.putText(display, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("Camera", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('g'):
                camera.set_gain(min(camera.config["gain"] + 1.0, 24.0))
            elif key == ord('G'):
                camera.set_gain(max(camera.config["gain"] - 1.0, 0.0))
            elif key == ord('e'):
                camera.set_exposure(min(camera.config["exposure_time"] * 1.2, 1000000.0))
            elif key == ord('E'):
                camera.set_exposure(max(camera.config["exposure_time"] / 1.2, 100.0))
            elif key == ord('s') and frame is not None:
                filename = f"capture_{frame_count}.png"
                cv2.imwrite(filename, frame)
                print(f"Saved: {filename}")
            elif key == ord('t'):
                camera.send_software_trigger()

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        cv2.destroyAllWindows()
        camera.close()


if __name__ == "__main__":
    main()
