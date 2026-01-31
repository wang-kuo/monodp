# -- coding: utf-8 --
"""
Main Alignment Application - Two-Step Workflow

Step 1: Trapezoidal (Keystone) Correction
- Display calibration rectangle on projector
- Adjust 4 corners for perspective correction
- Save calibration configs for each image position (img1-img4)

Step 2: Alignment Verification
- Apply saved transforms to dot pattern
- Display on projector and camera view for verification
"""

import sys
import os
import json
import threading
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import cv2
from PIL import Image, ImageTk
from screeninfo import get_monitors
from ctypes import *

# Add the HiKvision SDK path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "vendor", "MvImport"))
from MvCameraControl_class import *

# ============== Constants ==============
CAMERA_WIDTH = 2448
CAMERA_HEIGHT = 2048
PROJECTOR_IMG_HEIGHT = 640  # Target height for projector
DISPLAY_WIDTH = 1920
DISPLAY_HEIGHT = 1080

# ============== Config Management ==============

def get_config_path(img_index):
    """Get config file path for image index (1-4)"""
    return f"configs/img{img_index}_calibration.json"


def save_calibration_config(img_index, config):
    """Save calibration config to file"""
    os.makedirs("configs", exist_ok=True)
    path = get_config_path(img_index)
    with open(path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"Saved calibration to {path}")


def load_calibration_config(img_index):
    """Load calibration config from file"""
    path = get_config_path(img_index)
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return None


def get_default_config():
    """Get default calibration config (no transform)"""
    return {
        "src_points": [[0, 0], [640, 0], [640, 640], [0, 640]],  # Original corners
        "dst_points": [[0, 0], [640, 0], [640, 640], [0, 640]],  # Transformed corners
        "scale": 1.0,
        "rotation": 0.0,
        "tx": 0.0,
        "ty": 0.0
    }


# ============== Image Generation ==============

def calculate_perspective_transform(src_points, dst_points):
    """Calculate perspective transform matrix from 4 point correspondences"""
    src = np.array(src_points, dtype=np.float32)
    dst = np.array(dst_points, dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return M


def generate_calibration_rectangle(size=640, rect_size=320):
    """
    Generate a calibration rectangle centered in the image.

    Args:
        size: Full image size (640)
        rect_size: Size of the centered rectangle (320)
    """
    img = np.zeros((size, size), dtype=np.uint8)

    # Calculate centered rectangle bounds
    offset = (size - rect_size) // 2  # 160 for 640 with 320 rect
    x1, y1 = offset, offset
    x2, y2 = offset + rect_size, offset + rect_size

    # Draw centered rectangle
    cv2.rectangle(img, (x1, y1), (x2, y2), 255, 2)

    # Draw corner markers at rectangle corners (not image corners)
    marker_size = 20
    corners = [
        (x1, y1),  # Top-left
        (x2, y1),  # Top-right
        (x2, y2),  # Bottom-right
        (x1, y2)   # Bottom-left
    ]

    for i, (cx, cy) in enumerate(corners):
        # Draw cross at each corner
        cv2.line(img, (cx - marker_size, cy), (cx + marker_size, cy), 255, 2)
        cv2.line(img, (cx, cy - marker_size), (cx, cy + marker_size), 255, 2)
        # Draw corner number
        cv2.putText(img, str(i + 1), (cx + 5, cy - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 2)

    # Draw center cross for alignment
    center = size // 2
    cv2.line(img, (center - 30, center), (center + 30, center), 255, 2)
    cv2.line(img, (center, center - 30), (center, center + 30), 255, 2)
    cv2.circle(img, (center, center), 15, 255, 2)
    cv2.circle(img, (center, center), 3, 255, -1)

    return img, corners


def apply_perspective_to_image(img, src_points, dst_points, output_size=640):
    """Apply perspective transform to image"""
    src = np.array(src_points, dtype=np.float32)
    dst = np.array(dst_points, dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    result = cv2.warpPerspective(img, M, (output_size, output_size),
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return result


def generate_dot_image_with_calibration(dots_path, config, output_size=640):
    """
    Generate dot pattern image with calibration applied.

    Args:
        dots_path: Path to CSV with dot coordinates (in 2448x2048 resolution)
        config: Calibration config with perspective transform points
        output_size: Output image size (default 640)
    """
    # Load dots from CSV (in camera resolution 2448x2048)
    dots = np.loadtxt(dots_path, delimiter=',')

    # Scale factor from camera to projector height
    # Camera: 2448x2048, Projector: scaled to height 640
    scale_factor = output_size / CAMERA_HEIGHT  # 640 / 2048

    # Create base image at output size
    # Aspect ratio: 2448/2048 = 1.195
    img_width = int(output_size * CAMERA_WIDTH / CAMERA_HEIGHT)
    img = np.zeros((output_size, img_width), dtype=np.uint8)

    # Get perspective transform if available
    src_points = config.get("src_points", [[0, 0], [output_size, 0],
                                            [output_size, output_size], [0, output_size]])
    dst_points = config.get("dst_points", src_points)

    # Scale dots to projector resolution and draw
    for dot in dots:
        x_scaled = dot[0] * scale_factor
        y_scaled = dot[1] * scale_factor

        if 0 <= int(x_scaled) < img_width and 0 <= int(y_scaled) < output_size:
            cv2.circle(img, (int(x_scaled), int(y_scaled)), 1, 255, -1)

    # Center crop to square
    start_x = img_width // 2 - output_size // 2
    img = img[:, start_x:start_x + output_size]

    # Apply perspective transform
    if src_points != dst_points:
        img = apply_perspective_to_image(img, src_points, dst_points, output_size)

    # Add alignment sign at center
    center = output_size // 2
    cv2.line(img, (center - 40, center), (center + 40, center), 255, 2)
    cv2.line(img, (center, center - 40), (center, center + 40), 255, 2)
    cv2.circle(img, (center, center), 20, 255, 2)

    return img


# ============== Display Functions ==============

class MonochromeDisplay:
    """Handle the monochrome display conversion (from display.py)"""

    @staticmethod
    def monochrome_to_rgb(image):
        h, w = image.shape
        scaled_image = np.zeros((h // 3, w, 3), dtype=np.uint8)
        scaled_image[:, :, 0] = image[::3, :]  # R
        scaled_image[:, :, 1] = image[1::3, :]  # G
        scaled_image[:, :, 2] = image[2::3, :]  # B
        return scaled_image

    @staticmethod
    def draw_grid_image(height, width, grid_size=50):
        rows = height // grid_size
        cols = width // grid_size
        image = np.zeros((height, width), dtype=np.uint8)
        for i in range(rows):
            for j in range(cols):
                if (i + j) % 2 == 0:
                    image[i*grid_size:(i+1)*grid_size, j*grid_size:(j+1)*grid_size] = 255
        return image


# ============== Camera Functions ==============

class HiKCamera:
    """HiKvision camera wrapper"""

    def __init__(self):
        self.cam = None
        self.device_list = None
        self.is_grabbing = False
        self.frame_out = None
        self.width = 0
        self.height = 0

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

    def open(self, device_index=0, exposure=10000.0, gain=0.0):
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

        self.cam.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
        self.cam.MV_CC_SetEnumValue("ExposureAuto", 0)
        self.cam.MV_CC_SetFloatValue("ExposureTime", float(exposure))
        self.cam.MV_CC_SetEnumValue("GainAuto", 0)
        self.cam.MV_CC_SetFloatValue("Gain", float(gain))

        st_int = MVCC_INTVALUE_EX()
        memset(byref(st_int), 0, sizeof(MVCC_INTVALUE_EX))
        ret = self.cam.MV_CC_GetIntValueEx("Width", st_int)
        self.width = st_int.nCurValue if ret == 0 else CAMERA_WIDTH
        ret = self.cam.MV_CC_GetIntValueEx("Height", st_int)
        self.height = st_int.nCurValue if ret == 0 else CAMERA_HEIGHT

        print(f"Camera opened: {self.width}x{self.height}")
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
            image = np.frombuffer(p_data, dtype=np.uint8)[:n_width*n_height].reshape(n_height, n_width)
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

class AlignmentApp:
    """Main application with two-step alignment workflow"""

    def __init__(self):
        # Paths
        self.dots_csv_path = "imgs/img1_dots.csv"
        self.circle_annotation_path = "imgs/img1_dot.csv"
        self.img_paths = ["imgs/img1.png", "imgs/img2.png", "imgs/img3.png", "imgs/img4.png"]

        # Image centers on monochrome display (from display.py)
        self.im_centers = [(885, 385), (885, 1235), (1745, 385), (1745, 1235)]
        self.imsize = PROJECTOR_IMG_HEIGHT  # 640

        # Calibration configs for each image
        self.configs = [get_default_config() for _ in range(4)]
        self.load_all_configs()

        # Current state
        self.selected_image = 0  # 0-indexed
        self.current_step = 1  # 1 = Calibration, 2 = Verification

        # Rectangle size for calibration (320x320 centered in 640x640)
        self.rect_size = 320
        self.rect_offset = (self.imsize - self.rect_size) // 2  # 160

        # Corner points for perspective adjustment (centered rectangle corners)
        # Default: 320x320 rectangle centered at (160,160) to (480,480)
        self.corner_points = [
            [self.rect_offset, self.rect_offset],  # Top-left (160, 160)
            [self.rect_offset + self.rect_size, self.rect_offset],  # Top-right (480, 160)
            [self.rect_offset + self.rect_size, self.rect_offset + self.rect_size],  # Bottom-right (480, 480)
            [self.rect_offset, self.rect_offset + self.rect_size]  # Bottom-left (160, 480)
        ]
        self.dragging_corner = -1

        # Camera
        self.camera = HiKCamera()
        self.camera_running = False
        self.camera_thread = None

        # Display info
        self.monitors = get_monitors()
        self.display_id = 1 if len(self.monitors) > 1 else 0

        # Canvas sizes
        self.preview_size = 400
        self.cam_display_width = 640
        self.cam_display_height = 480

        # OpenCV window
        self.display_window = "Projector Display"

        # Running state
        self.running = True
        self.photo_image = None
        self.preview_photo = None

        # Load dots for camera overlay
        self.dots = self.load_dots(self.dots_csv_path)
        self.circle_annotations = self.load_circle_annotations(self.circle_annotation_path)

        # Create UI
        self.create_ui()

    def load_dots(self, csv_path):
        """Load dot positions from CSV"""
        dots = []
        try:
            data = np.loadtxt(csv_path, delimiter=',')
            dots = data.tolist()
            print(f"Loaded {len(dots)} dot positions")
        except Exception as e:
            print(f"Error loading dots: {e}")
        return dots

    def load_circle_annotations(self, csv_path):
        """Load circle annotations (x1,y1,x2,y2 format)"""
        if not os.path.exists(csv_path):
            return []
        try:
            data = np.loadtxt(csv_path, delimiter=',')
            if data.size == 0:
                return []
            if data.ndim == 1:
                data = data.reshape(1, -1)
            return data.tolist()
        except:
            return []

    def load_all_configs(self):
        """Load all saved calibration configs"""
        for i in range(4):
            config = load_calibration_config(i + 1)
            if config:
                self.configs[i] = config
                print(f"Loaded config for img{i + 1}")

    def create_ui(self):
        """Create the tkinter UI"""
        self.root = tk.Tk()
        self.root.title("Alignment Tool - Step 1: Keystone Correction")
        self.root.geometry("1400x900")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # Main container
        main_frame = ttk.Frame(self.root, padding="5")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Left side: Camera view (always visible for alignment)
        left_frame = ttk.LabelFrame(main_frame, text="Camera View", padding="5")
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        # Camera canvas - always visible for seeing projected rectangle
        self.camera_canvas = tk.Canvas(left_frame, width=self.cam_display_width,
                                       height=self.cam_display_height, bg="gray20")
        self.camera_canvas.pack(pady=5)

        # Camera info
        self.cam_info_var = tk.StringVar(value="Start camera to see projected rectangle")
        ttk.Label(left_frame, textvariable=self.cam_info_var).pack(pady=2)

        # Preview canvas for calibration pattern (smaller, below camera)
        preview_frame = ttk.LabelFrame(left_frame, text="Projector Pattern Preview", padding="5")
        preview_frame.pack(pady=5)

        self.preview_canvas = tk.Canvas(preview_frame, width=self.preview_size,
                                        height=self.preview_size, bg="black")
        self.preview_canvas.pack(pady=5)
        self.preview_canvas.bind("<Button-1>", self.on_canvas_click)
        self.preview_canvas.bind("<B1-Motion>", self.on_canvas_drag)
        self.preview_canvas.bind("<ButtonRelease-1>", self.on_canvas_release)

        # Info label
        self.preview_info = tk.StringVar(value="Drag corners on preview to adjust projector image")
        ttk.Label(preview_frame, textvariable=self.preview_info).pack(pady=2)

        # Right side: Controls
        right_frame = ttk.Frame(main_frame, width=350)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=5)
        right_frame.pack_propagate(False)

        # Step selection
        step_frame = ttk.LabelFrame(right_frame, text="Workflow Step", padding="5")
        step_frame.pack(fill=tk.X, pady=5)

        self.step_var = tk.IntVar(value=1)
        ttk.Radiobutton(step_frame, text="Step 1: Keystone Correction",
                       variable=self.step_var, value=1,
                       command=self.on_step_change).pack(anchor="w")
        ttk.Radiobutton(step_frame, text="Step 2: Alignment Verification",
                       variable=self.step_var, value=2,
                       command=self.on_step_change).pack(anchor="w")

        # Display settings
        display_frame = ttk.LabelFrame(right_frame, text="Display Settings", padding="5")
        display_frame.pack(fill=tk.X, pady=5)

        ttk.Label(display_frame, text="Display ID:").grid(row=0, column=0, sticky="w")
        self.display_var = tk.IntVar(value=self.display_id)
        ttk.Spinbox(display_frame, from_=0, to=len(self.monitors)-1,
                   textvariable=self.display_var, width=5).grid(row=0, column=1, padx=5)

        # Image selection
        img_frame = ttk.LabelFrame(right_frame, text="Image Position", padding="5")
        img_frame.pack(fill=tk.X, pady=5)

        self.img_var = tk.IntVar(value=1)
        for i in range(4):
            ttk.Radiobutton(img_frame, text=f"Image {i+1}", variable=self.img_var,
                           value=i+1, command=self.on_image_select).grid(row=0, column=i, padx=2)

        # Corner adjustment (Step 1)
        self.corner_frame = ttk.LabelFrame(right_frame, text="Corner Adjustment", padding="5")
        self.corner_frame.pack(fill=tk.X, pady=5)

        self.corner_vars = []
        corners_labels = ["Top-Left", "Top-Right", "Bottom-Right", "Bottom-Left"]
        for i, label in enumerate(corners_labels):
            ttk.Label(self.corner_frame, text=f"{label}:").grid(row=i, column=0, sticky="w")
            x_var = tk.IntVar(value=self.corner_points[i][0])
            y_var = tk.IntVar(value=self.corner_points[i][1])
            self.corner_vars.append((x_var, y_var))
            ttk.Entry(self.corner_frame, textvariable=x_var, width=6).grid(row=i, column=1, padx=2)
            ttk.Entry(self.corner_frame, textvariable=y_var, width=6).grid(row=i, column=2, padx=2)

        btn_row = len(corners_labels)
        ttk.Button(self.corner_frame, text="Apply Corners",
                  command=self.apply_corner_values).grid(row=btn_row, column=0, columnspan=3, pady=5)
        ttk.Button(self.corner_frame, text="Reset Corners",
                  command=self.reset_corners).grid(row=btn_row+1, column=0, columnspan=3, pady=2)

        # Calibration controls
        calib_frame = ttk.LabelFrame(right_frame, text="Calibration", padding="5")
        calib_frame.pack(fill=tk.X, pady=5)

        ttk.Button(calib_frame, text="Save Calibration",
                  command=self.save_calibration).pack(fill=tk.X, pady=2)
        ttk.Button(calib_frame, text="Load Calibration",
                  command=self.load_calibration).pack(fill=tk.X, pady=2)
        ttk.Button(calib_frame, text="Show on Projector",
                  command=self.show_on_projector).pack(fill=tk.X, pady=2)

        # Camera controls (Step 2)
        self.camera_frame = ttk.LabelFrame(right_frame, text="Camera Controls", padding="5")
        self.camera_frame.pack(fill=tk.X, pady=5)

        self.camera_btn = ttk.Button(self.camera_frame, text="Start Camera",
                                    command=self.toggle_camera)
        self.camera_btn.pack(fill=tk.X, pady=2)

        exp_frame = ttk.Frame(self.camera_frame)
        exp_frame.pack(fill=tk.X)
        ttk.Label(exp_frame, text="Exposure:").pack(side=tk.LEFT)
        self.exposure_var = tk.DoubleVar(value=10000.0)
        ttk.Entry(exp_frame, textvariable=self.exposure_var, width=10).pack(side=tk.LEFT, padx=5)

        # Generation controls
        gen_frame = ttk.LabelFrame(right_frame, text="Generate Images", padding="5")
        gen_frame.pack(fill=tk.X, pady=5)

        ttk.Button(gen_frame, text="Regenerate img1.png with Calibration",
                  command=self.regenerate_image).pack(fill=tk.X, pady=2)
        ttk.Button(gen_frame, text="Show All Images on Projector",
                  command=self.show_all_images).pack(fill=tk.X, pady=2)

        # Status
        self.status_var = tk.StringVar(value="Ready - Step 1: Keystone Correction")
        ttk.Label(right_frame, textvariable=self.status_var,
                 font=("TkDefaultFont", 9, "bold")).pack(pady=10)

        # Initial preview update
        self.update_preview()

    def on_step_change(self):
        """Handle step change"""
        self.current_step = self.step_var.get()

        if self.current_step == 1:
            self.root.title("Alignment Tool - Step 1: Keystone Correction")
            self.corner_frame.pack(fill=tk.X, pady=5)
            self.preview_info.set("Drag corners on preview to adjust projector image")
            self.status_var.set("Step 1: Show on projector, then adjust corners to match camera view")
            self.update_preview()
        else:
            self.root.title("Alignment Tool - Step 2: Alignment Verification")
            self.corner_frame.pack_forget()
            self.preview_info.set("Verify alignment with camera")
            self.status_var.set("Step 2: Verify alignment - dots should align with projected image")

    def on_image_select(self):
        """Handle image selection change"""
        self.selected_image = self.img_var.get() - 1
        config = self.configs[self.selected_image]

        # Default corners for centered 320x320 rectangle
        default_corners = [
            [self.rect_offset, self.rect_offset],
            [self.rect_offset + self.rect_size, self.rect_offset],
            [self.rect_offset + self.rect_size, self.rect_offset + self.rect_size],
            [self.rect_offset, self.rect_offset + self.rect_size]
        ]
        # Update corner points from config
        dst_points = config.get("dst_points", default_corners)
        self.corner_points = [list(p) for p in dst_points]

        # Update UI
        for i, (x_var, y_var) in enumerate(self.corner_vars):
            x_var.set(self.corner_points[i][0])
            y_var.set(self.corner_points[i][1])

        self.update_preview()
        self.status_var.set(f"Selected Image {self.selected_image + 1}")

    def on_canvas_click(self, event):
        """Handle canvas click for corner dragging"""
        if self.current_step != 1:
            return

        # Scale from canvas to image coordinates
        scale = self.imsize / self.preview_size
        x = event.x * scale
        y = event.y * scale

        # Find closest corner
        min_dist = 30  # Pixel threshold
        self.dragging_corner = -1

        for i, (cx, cy) in enumerate(self.corner_points):
            dist = np.sqrt((x - cx)**2 + (y - cy)**2)
            if dist < min_dist:
                min_dist = dist
                self.dragging_corner = i

    def on_canvas_drag(self, event):
        """Handle corner dragging"""
        if self.dragging_corner < 0 or self.current_step != 1:
            return

        scale = self.imsize / self.preview_size
        x = int(event.x * scale)
        y = int(event.y * scale)

        # Clamp to image bounds
        x = max(0, min(self.imsize - 1, x))
        y = max(0, min(self.imsize - 1, y))

        self.corner_points[self.dragging_corner] = [x, y]

        # Update UI
        self.corner_vars[self.dragging_corner][0].set(x)
        self.corner_vars[self.dragging_corner][1].set(y)

        self.update_preview()

    def on_canvas_release(self, event):
        """Handle mouse release"""
        self.dragging_corner = -1

    def apply_corner_values(self):
        """Apply corner values from entry fields"""
        for i, (x_var, y_var) in enumerate(self.corner_vars):
            self.corner_points[i] = [x_var.get(), y_var.get()]
        self.update_preview()

    def reset_corners(self):
        """Reset corners to default centered rectangle (320x320)"""
        self.corner_points = [
            [self.rect_offset, self.rect_offset],  # Top-left (160, 160)
            [self.rect_offset + self.rect_size, self.rect_offset],  # Top-right (480, 160)
            [self.rect_offset + self.rect_size, self.rect_offset + self.rect_size],  # Bottom-right (480, 480)
            [self.rect_offset, self.rect_offset + self.rect_size]  # Bottom-left (160, 480)
        ]
        for i, (x_var, y_var) in enumerate(self.corner_vars):
            x_var.set(self.corner_points[i][0])
            y_var.set(self.corner_points[i][1])
        self.update_preview()

    def update_preview(self):
        """Update the calibration preview"""
        if self.current_step != 1:
            return

        # Generate calibration rectangle (320x320 centered)
        img, src_corners = generate_calibration_rectangle(self.imsize, self.rect_size)

        # Source points are the original rectangle corners
        src_points = [list(c) for c in src_corners]

        # Apply perspective transform preview if corners have been moved
        if self.corner_points != src_points:
            img = apply_perspective_to_image(img, src_points, self.corner_points, self.imsize)

        # Draw corner markers on preview
        img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
        for i, (x, y) in enumerate(self.corner_points):
            cv2.circle(img_color, (x, y), 10, colors[i], -1)
            cv2.putText(img_color, str(i + 1), (x - 5, y + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        # Resize for canvas
        preview = cv2.resize(img_color, (self.preview_size, self.preview_size))

        # Convert to PhotoImage
        preview_rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(preview_rgb)
        self.preview_photo = ImageTk.PhotoImage(image=pil_image)

        self.preview_canvas.delete("all")
        self.preview_canvas.create_image(0, 0, anchor=tk.NW, image=self.preview_photo)

    def save_calibration(self):
        """Save current calibration config"""
        # Source points are the centered rectangle corners
        src_points = [
            [self.rect_offset, self.rect_offset],
            [self.rect_offset + self.rect_size, self.rect_offset],
            [self.rect_offset + self.rect_size, self.rect_offset + self.rect_size],
            [self.rect_offset, self.rect_offset + self.rect_size]
        ]
        config = {
            "src_points": src_points,
            "dst_points": [list(p) for p in self.corner_points],
            "image_size": self.imsize,
            "rect_size": self.rect_size
        }
        self.configs[self.selected_image] = config
        save_calibration_config(self.selected_image + 1, config)
        self.status_var.set(f"Saved calibration for Image {self.selected_image + 1}")

    def load_calibration(self):
        """Load calibration config for selected image"""
        config = load_calibration_config(self.selected_image + 1)
        if config:
            self.configs[self.selected_image] = config
            # Default corners for centered rectangle
            default_corners = [
                [self.rect_offset, self.rect_offset],
                [self.rect_offset + self.rect_size, self.rect_offset],
                [self.rect_offset + self.rect_size, self.rect_offset + self.rect_size],
                [self.rect_offset, self.rect_offset + self.rect_size]
            ]
            dst_points = config.get("dst_points", default_corners)
            self.corner_points = [list(p) for p in dst_points]
            for i, (x_var, y_var) in enumerate(self.corner_vars):
                x_var.set(self.corner_points[i][0])
                y_var.set(self.corner_points[i][1])
            self.update_preview()
            self.status_var.set(f"Loaded calibration for Image {self.selected_image + 1}")
        else:
            self.status_var.set(f"No saved calibration for Image {self.selected_image + 1}")

    def show_on_projector(self):
        """Show calibration pattern on projector"""
        self.display_id = self.display_var.get()
        if self.display_id >= len(self.monitors):
            self.status_var.set("Invalid display ID")
            return

        m = self.monitors[self.display_id]
        width, height = m.width, m.height

        # Create monochrome image
        mono_image = MonochromeDisplay.draw_grid_image(height * 3, width, grid_size=50)

        # Generate calibration rectangle (320x320 centered)
        calib_img, src_corners = generate_calibration_rectangle(self.imsize, self.rect_size)
        src_points = [list(c) for c in src_corners]

        # Apply perspective transform if corners have been moved
        if self.corner_points != src_points:
            calib_img = apply_perspective_to_image(calib_img, src_points,
                                                    self.corner_points, self.imsize)

        # Add to selected position
        center = self.im_centers[self.selected_image]
        rotated = cv2.rotate(calib_img, cv2.ROTATE_90_CLOCKWISE)
        x = center[0] - self.imsize // 2
        y = center[1] - self.imsize // 2
        mono_image[y:y+self.imsize, x:x+self.imsize] = rotated

        # Convert and display
        display_image = MonochromeDisplay.monochrome_to_rgb(mono_image)

        cv2.namedWindow(self.display_window, cv2.WINDOW_NORMAL)
        cv2.moveWindow(self.display_window, m.x, m.y)
        cv2.setWindowProperty(self.display_window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow(self.display_window, display_image)
        cv2.waitKey(1)

        self.status_var.set(f"Showing calibration pattern at position {self.selected_image + 1}")

    def regenerate_image(self):
        """Regenerate img1.png with calibration applied"""
        self.status_var.set("Regenerating img1.png...")
        self.root.update()

        try:
            config = self.configs[0]  # img1 config
            img = generate_dot_image_with_calibration(self.dots_csv_path, config, self.imsize)
            cv2.imwrite(self.img_paths[0], img)
            self.status_var.set("Regenerated img1.png with calibration applied")
        except Exception as e:
            self.status_var.set(f"Error: {str(e)}")
            print(f"Error: {e}")

    def show_all_images(self):
        """Show all images on projector"""
        self.display_id = self.display_var.get()
        if self.display_id >= len(self.monitors):
            return

        m = self.monitors[self.display_id]
        width, height = m.width, m.height

        mono_image = MonochromeDisplay.draw_grid_image(height * 3, width, grid_size=50)

        for i, (img_path, center) in enumerate(zip(self.img_paths, self.im_centers)):
            if os.path.exists(img_path):
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    img = cv2.resize(img, (self.imsize, self.imsize))
                    rotated = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                    x = center[0] - self.imsize // 2
                    y = center[1] - self.imsize // 2
                    mono_image[y:y+self.imsize, x:x+self.imsize] = rotated

        display_image = MonochromeDisplay.monochrome_to_rgb(mono_image)

        cv2.namedWindow(self.display_window, cv2.WINDOW_NORMAL)
        cv2.moveWindow(self.display_window, m.x, m.y)
        cv2.setWindowProperty(self.display_window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow(self.display_window, display_image)
        cv2.waitKey(1)

        self.status_var.set("Showing all images on projector")

    def toggle_camera(self):
        """Start/stop camera"""
        if self.camera_running:
            self.camera_running = False
            self.camera_btn.config(text="Start Camera")
        else:
            if self.start_camera():
                self.camera_btn.config(text="Stop Camera")

    def start_camera(self):
        """Initialize and start camera"""
        if not self.camera.initialize():
            self.status_var.set("Camera initialization failed")
            return False

        if not self.camera.open(0, self.exposure_var.get(), 0.0):
            self.status_var.set("Camera open failed")
            return False

        if not self.camera.start_grabbing():
            self.status_var.set("Camera start failed")
            return False

        self.camera_running = True
        self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)
        self.camera_thread.start()
        self.status_var.set("Camera running")
        return True

    def camera_loop(self):
        """Camera capture loop with overlay"""
        while self.camera_running and self.running:
            frame = self.camera.get_frame(timeout=1000)
            if frame is None:
                continue

            orig_h, orig_w = frame.shape[:2]

            # Scale for 1920x1080 display
            scale_x = DISPLAY_WIDTH / orig_w
            scale_y = DISPLAY_HEIGHT / orig_h

            # Resize frame
            scaled_frame = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

            # Draw dots from img1_dots.csv (red circles, radius 2)
            for dot in self.dots:
                x = int(dot[0] * scale_x)
                y = int(dot[1] * scale_y)
                if 0 <= x < DISPLAY_WIDTH and 0 <= y < DISPLAY_HEIGHT:
                    cv2.circle(scaled_frame, (x, y), 2, (0, 0, 255), -1)

            # Draw circle annotations from img1_dot.csv
            for ann in self.circle_annotations:
                if len(ann) >= 4:
                    cx = int((ann[0] + ann[2]) / 2 * scale_x)
                    cy = int((ann[1] + ann[3]) / 2 * scale_y)
                    cv2.circle(scaled_frame, (cx, cy), 2, (0, 0, 255), -1)

            # Add alignment sign at center
            center_x, center_y = DISPLAY_WIDTH // 2, DISPLAY_HEIGHT // 2
            cv2.line(scaled_frame, (center_x - 50, center_y), (center_x + 50, center_y), (0, 255, 0), 2)
            cv2.line(scaled_frame, (center_x, center_y - 50), (center_x, center_y + 50), (0, 255, 0), 2)
            cv2.circle(scaled_frame, (center_x, center_y), 25, (0, 255, 0), 2)

            # Resize for canvas
            display_frame = cv2.resize(scaled_frame, (self.cam_display_width, self.cam_display_height))
            rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)

            try:
                self.root.after(0, self.update_camera_canvas, rgb_frame, orig_w, orig_h)
            except:
                break

        self.camera.close()

    def update_camera_canvas(self, rgb_frame, orig_w=0, orig_h=0):
        """Update camera canvas"""
        if not self.running:
            return
        try:
            pil_image = Image.fromarray(rgb_frame)
            self.photo_image = ImageTk.PhotoImage(image=pil_image)
            self.camera_canvas.delete("all")
            self.camera_canvas.create_image(0, 0, anchor=tk.NW, image=self.photo_image)
            # Update camera info
            if orig_w > 0 and orig_h > 0:
                self.cam_info_var.set(f"Camera: {orig_w}x{orig_h} | Display: {DISPLAY_WIDTH}x{DISPLAY_HEIGHT}")
        except:
            pass

    def on_close(self):
        """Handle window close"""
        self.running = False
        self.camera_running = False
        if self.camera_thread:
            self.camera_thread.join(timeout=2.0)
        cv2.destroyAllWindows()
        self.root.destroy()

    def run(self):
        """Run the application"""
        self.root.mainloop()


def main():
    app = AlignmentApp()
    app.run()


if __name__ == "__main__":
    main()
