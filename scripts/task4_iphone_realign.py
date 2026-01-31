# -- coding: utf-8 --
"""
iPhone Realignment Tool (iphone_realign.py)

Features:
- Camera in trigger mode (Line 0 falling edge)
- Exposure: 10ms, Gain: 22
- Display scaled to 1224x1024
- Toggle to show dots from img1_dots.csv
"""

import sys
import os
import threading
import tkinter as tk
from tkinter import ttk
import numpy as np
import cv2
from PIL import Image, ImageTk
from ctypes import *

# Add the HiKvision SDK path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "vendor", "MvImport"))
from MvCameraControl_class import *  # noqa

# ============== Constants ==============
CAMERA_WIDTH = 2448
CAMERA_HEIGHT = 2048
DISPLAY_WIDTH = 1224
DISPLAY_HEIGHT = 1024

DEFAULT_EXPOSURE = 10000.0  # 10ms in microseconds
DEFAULT_GAIN = 22.0


# ============== Camera Class ==============
class HiKTriggerCamera:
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

    def open(self, device_index=0, exposure=DEFAULT_EXPOSURE, gain=DEFAULT_GAIN):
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

        # Enable trigger mode with Line 0 falling edge
        ret = self.cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_ON)
        if ret != 0:
            print(f"Enable trigger mode failed! ret[0x{ret:x}]")

        # Set trigger source to Line0
        ret = self.cam.MV_CC_SetEnumValue("TriggerSource", 0)  # Line0
        if ret != 0:
            print(f"Set trigger source failed! ret[0x{ret:x}]")

        # Set trigger activation to falling edge (1 = FallingEdge)
        ret = self.cam.MV_CC_SetEnumValue("TriggerActivation", 1)
        if ret != 0:
            print(f"Set trigger activation failed! ret[0x{ret:x}]")

        print("Trigger mode: ON (Line0, Falling Edge)")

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

    def get_frame(self, timeout=1000):
        if not self.is_grabbing:
            return None

        ret = self.cam.MV_CC_GetImageBuffer(self.frame_out, timeout)
        if ret != 0 or self.frame_out.pBufAddr is None:
            # 0x80000007 = MV_E_NODATA (no data, normal in trigger mode)
            return None

        n_width = self.frame_out.stFrameInfo.nWidth
        n_height = self.frame_out.stFrameInfo.nHeight
        n_frame_len = self.frame_out.stFrameInfo.nFrameLen
        en_pixel_type = self.frame_out.stFrameInfo.enPixelType

        p_data = (c_ubyte * n_frame_len)()
        cdll.msvcrt.memcpy(byref(p_data), self.frame_out.pBufAddr, n_frame_len)

        if en_pixel_type == PixelType_Gvsp_Mono8:
            image = np.frombuffer(p_data, dtype=np.uint8).reshape(n_height, n_width)
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif en_pixel_type in (PixelType_Gvsp_Mono10, PixelType_Gvsp_Mono12):
            image = np.frombuffer(p_data, dtype=np.uint16).reshape(n_height, n_width)
            image = (image / 16).astype(np.uint8)
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            image = np.frombuffer(p_data, dtype=np.uint8)[:n_width * n_height].reshape(n_height, n_width)
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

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


# ============== Main Application ==============
class IPhoneRealignApp:
    def __init__(self):
        self.camera = HiKTriggerCamera()
        self.camera_running = False
        self.camera_thread = None

        self.display_width = DISPLAY_WIDTH
        self.display_height = DISPLAY_HEIGHT

        self.last_frame = None  # Store last triggered frame
        self.show_dots = False
        self.dots = []

        self.running = True
        self.photo_image = None

        # Load dots from CSV
        self.load_dots()

        self.create_ui()

    def load_dots(self, csv_path="imgs/img1_dots.csv"):
        if not os.path.exists(csv_path):
            print(f"Dots file not found: {csv_path}")
            return
        try:
            data = np.loadtxt(csv_path, delimiter=',')
            self.dots = data.tolist()
            print(f"Loaded {len(self.dots)} dots from {csv_path}")
        except Exception as e:
            print(f"Error loading dots: {e}")

    def create_ui(self):
        self.root = tk.Tk()
        self.root.title("iPhone Realignment Tool - Trigger Mode")
        self.root.geometry("1600x1080")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        main_frame = ttk.Frame(self.root, padding="5")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Left side - Camera display
        left_frame = ttk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        cam_frame = ttk.LabelFrame(left_frame, text="Camera View (1224x1024) - Trigger Mode", padding="5")
        cam_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        self.camera_canvas = tk.Canvas(cam_frame, width=self.display_width,
                                       height=self.display_height, bg="gray20")
        self.camera_canvas.pack(pady=5)

        self.cam_info_var = tk.StringVar(value="Press 'Start Camera' to begin")
        ttk.Label(cam_frame, textvariable=self.cam_info_var).pack(pady=2)

        # Right side - Controls
        right_frame = ttk.Frame(main_frame, width=350)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=5)
        right_frame.pack_propagate(False)

        # Camera controls
        camera_ctrl_frame = ttk.LabelFrame(right_frame, text="Camera Controls", padding="10")
        camera_ctrl_frame.pack(fill=tk.X, pady=10)

        self.camera_btn = ttk.Button(camera_ctrl_frame, text="Start Camera",
                                     command=self.toggle_camera)
        self.camera_btn.pack(fill=tk.X, pady=5)

        ttk.Separator(camera_ctrl_frame, orient="horizontal").pack(fill=tk.X, pady=5)

        info_frame = ttk.Frame(camera_ctrl_frame)
        info_frame.pack(fill=tk.X, pady=5)
        ttk.Label(info_frame, text="Exposure:", font=("TkDefaultFont", 9, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(info_frame, text="10ms (10000us)").grid(row=0, column=1, sticky="w", padx=10)
        ttk.Label(info_frame, text="Gain:", font=("TkDefaultFont", 9, "bold")).grid(row=1, column=0, sticky="w")
        ttk.Label(info_frame, text="22 dB").grid(row=1, column=1, sticky="w", padx=10)
        ttk.Label(info_frame, text="Trigger:", font=("TkDefaultFont", 9, "bold")).grid(row=2, column=0, sticky="w")
        ttk.Label(info_frame, text="Line0 Falling Edge").grid(row=2, column=1, sticky="w", padx=10)

        # Display options
        options_frame = ttk.LabelFrame(right_frame, text="Display Options", padding="10")
        options_frame.pack(fill=tk.X, pady=10)

        self.dots_var = tk.BooleanVar(value=False)
        self.dots_btn = ttk.Checkbutton(
            options_frame,
            text="Show img1_dots.csv (red dots)",
            variable=self.dots_var,
            command=self.toggle_dots
        )
        self.dots_btn.pack(fill=tk.X, pady=5)

        ttk.Label(options_frame, text=f"Dots loaded: {len(self.dots)}",
                  foreground="green").pack(pady=5)

        # Status frame
        status_frame = ttk.LabelFrame(right_frame, text="Status", padding="10")
        status_frame.pack(fill=tk.X, pady=10)

        self.status_var = tk.StringVar(value="Ready - Waiting for trigger signal")
        status_label = ttk.Label(status_frame, textvariable=self.status_var,
                                 font=("TkDefaultFont", 9), wraplength=300)
        status_label.pack(pady=5)

        # Instructions
        help_frame = ttk.LabelFrame(right_frame, text="Instructions", padding="10")
        help_frame.pack(fill=tk.X, pady=10)

        help_text = """1. Click 'Start Camera' to begin
2. Camera waits for trigger signal
3. Each trigger captures one frame
4. Toggle dots to overlay img1_dots.csv
5. Stop camera to freeze last frame"""
        ttk.Label(help_frame, text=help_text, justify=tk.LEFT,
                  font=("TkDefaultFont", 8)).pack()

        # Initial display
        self.update_canvas_placeholder()

    def update_canvas_placeholder(self):
        """Show placeholder when no frame is available"""
        placeholder = np.zeros((self.display_height, self.display_width, 3), dtype=np.uint8)
        cv2.putText(placeholder, "Waiting for trigger...",
                    (self.display_width // 2 - 150, self.display_height // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (100, 100, 100), 2)
        self.display_frame(placeholder)

    def toggle_dots(self):
        self.show_dots = self.dots_var.get()
        if self.show_dots:
            self.status_var.set(f"Showing {len(self.dots)} dots from img1_dots.csv")
        else:
            self.status_var.set("Dots overlay OFF")
        # Update display if we have a frame
        if self.last_frame is not None:
            self.update_display(self.last_frame)

    def toggle_camera(self):
        if self.camera_running:
            self.camera_running = False
            self.camera_btn.config(text="Start Camera")
            self.status_var.set("Camera stopped - Last frame preserved")
        else:
            if self.start_camera():
                self.camera_btn.config(text="Stop Camera")

    def start_camera(self):
        if not self.camera.initialize():
            self.status_var.set("Camera initialization failed")
            return False

        if not self.camera.open(0, DEFAULT_EXPOSURE, DEFAULT_GAIN):
            self.status_var.set("Camera open failed")
            return False

        if not self.camera.start_grabbing():
            self.status_var.set("Camera start failed")
            return False

        self.camera_running = True
        self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)
        self.camera_thread.start()
        self.status_var.set("Camera running - Waiting for trigger signal")
        return True

    def camera_loop(self):
        frame_count = 0
        while self.camera_running and self.running:
            frame = self.camera.get_frame(timeout=100)
            if frame is not None:
                frame_count += 1
                self.last_frame = frame.copy()
                self.cam_info_var.set(f"Triggered frame #{frame_count} | {self.camera.width}x{self.camera.height} -> {self.display_width}x{self.display_height}")

                try:
                    self.root.after(0, self.update_display, frame)
                except Exception:
                    break

        self.camera.close()

    def update_display(self, frame):
        """Scale frame and optionally draw dots"""
        if not self.running:
            return

        # Scale to display size
        scaled_frame = cv2.resize(frame, (self.display_width, self.display_height))

        # Draw dots if enabled
        if self.show_dots and self.dots:
            scale_x = self.display_width / CAMERA_WIDTH
            scale_y = self.display_height / CAMERA_HEIGHT
            for dot in self.dots:
                x = int(dot[0] * scale_x)
                y = int(dot[1] * scale_y)
                if 0 <= x < self.display_width and 0 <= y < self.display_height:
                    cv2.circle(scaled_frame, (x, y), 2, (0, 0, 255), -1)  # Red dots

        self.display_frame(scaled_frame)

    def display_frame(self, frame):
        """Display frame on canvas"""
        if not self.running:
            return
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)
            self.photo_image = ImageTk.PhotoImage(image=pil_image)
            self.camera_canvas.delete("all")
            self.camera_canvas.create_image(0, 0, anchor=tk.NW, image=self.photo_image)
        except Exception:
            pass

    def on_close(self):
        self.running = False
        self.camera_running = False
        if self.camera_thread:
            self.camera_thread.join(timeout=2.0)
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    app = IPhoneRealignApp()
    app.run()


if __name__ == "__main__":
    main()
