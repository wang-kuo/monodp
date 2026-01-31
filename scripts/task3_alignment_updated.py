# -- coding: utf-8 --
"""
Main Alignment Application (main_update.py) - Camera-Projector Pixel-Level Alignment

Fixes in this version (important for 1920x1080):
- Auto-center the preview canvas view so corner handles are visible on startup
- Recenter on preview canvas resize/configure
- More robust mouse wheel scrolling on Windows (bind_all)
- Clearer UI hints

Workflow:
1) Translation (arrow keys) + Trapezoid/Keystone correction (drag 4 colored corners)
2) Generate transformed dot image
3) Verify alignment with camera overlay
"""

import sys
import os
import json
import threading
import tkinter as tk
from tkinter import ttk
import numpy as np
import cv2
from PIL import Image, ImageTk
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
CAMERA_DISPLAY_WIDTH = 1224
CAMERA_DISPLAY_HEIGHT = 1024

TRAPEZOID_PADDING = 0
PADDED_OUTPUT_WIDTH = LCD_WINDOW_WIDTH + 2 * TRAPEZOID_PADDING   # 1365
PADDED_OUTPUT_HEIGHT = LCD_WINDOW_HEIGHT + 2 * TRAPEZOID_PADDING  # 1240


# ============== Config Management ==============

def get_config_path(img_index: int) -> str:
    return f"configs/img{img_index}_calibration.json"


def save_calibration_config(img_index: int, config: dict):
    os.makedirs("configs", exist_ok=True)
    path = get_config_path(img_index)
    with open(path, 'w', encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"Saved calibration to {path}")


def load_calibration_config(img_index: int):
    path = get_config_path(img_index)
    if os.path.exists(path):
        with open(path, 'r', encoding="utf-8") as f:
            return json.load(f)
    return None


def get_default_config() -> dict:
    pad = TRAPEZOID_PADDING
    return {
        "tx": 0.0,
        "ty": 0.0,
        "scale": 1.0,
        "src_points": [
            [pad, pad],
            [pad + LCD_WINDOW_WIDTH, pad],
            [pad + LCD_WINDOW_WIDTH, pad + LCD_WINDOW_HEIGHT],
            [pad, pad + LCD_WINDOW_HEIGHT]
        ],
        "dst_points": [
            [pad, pad],
            [pad + LCD_WINDOW_WIDTH, pad],
            [pad + LCD_WINDOW_WIDTH, pad + LCD_WINDOW_HEIGHT],
            [pad, pad + LCD_WINDOW_HEIGHT]
        ],
        "output_width": PADDED_OUTPUT_WIDTH,
        "output_height": PADDED_OUTPUT_HEIGHT,
        "lcd_width": LCD_WINDOW_WIDTH,
        "lcd_height": LCD_WINDOW_HEIGHT
    }


# ============== Image Generation ==============

def draw_grid_pattern(img, center_x, center_y, grid_size=50, num_lines=5, thickness=2, color=255):
    cx, cy = int(center_x), int(center_y)
    h, w = img.shape[:2]
    half_extent = num_lines * grid_size

    for i in range(-num_lines, num_lines + 1):
        x = cx + i * grid_size
        if 0 <= x < w:
            y_start = max(0, cy - half_extent)
            y_end = min(h, cy + half_extent)
            cv2.line(img, (x, y_start), (x, y_end), color, thickness)

    for i in range(-num_lines, num_lines + 1):
        y = cy + i * grid_size
        if 0 <= y < h:
            x_start = max(0, cx - half_extent)
            x_end = min(w, cx + half_extent)
            cv2.line(img, (x_start, y), (x_end, y), color, thickness)

    marker_size = grid_size // 2
    cv2.line(img, (cx - marker_size, cy), (cx + marker_size, cy), color, thickness + 1)
    cv2.line(img, (cx, cy - marker_size), (cx, cy + marker_size), color, thickness + 1)
    cv2.circle(img, (cx, cy), 10, color, thickness)
    cv2.circle(img, (cx, cy), 3, color, -1)
    return img


def generate_calibration_image(width, height, tx=0, ty=0, scale=1.0, grid_size=50, num_lines=5):
    img = np.zeros((height, width), dtype=np.uint8)
    center_x = width // 2 + tx
    center_y = height // 2 + ty

    # 按 scale 缩放 grid_size
    scaled_grid_size = int(grid_size * scale)
    if scaled_grid_size < 5:
        scaled_grid_size = 5

    draw_grid_pattern(img, center_x, center_y, grid_size=scaled_grid_size,
                      num_lines=num_lines, thickness=2)

    # 边框也按 scale 缩放（以中心为基准）
    border = 15
    half_w = (width - 2 * border) / 2 * scale
    half_h = (height - 2 * border) / 2 * scale
    x1 = int(center_x - half_w)
    y1 = int(center_y - half_h)
    x2 = int(center_x + half_w)
    y2 = int(center_y + half_h)
    cv2.rectangle(img, (x1, y1), (x2, y2), 255, 2)

    # 角标也按 scale 缩放
    marker_size = int(25 * scale)
    corners = [
        (x1 + marker_size, y1 + marker_size),  # 1
        (x2 - marker_size, y1 + marker_size),  # 2
        (x2 - marker_size, y2 - marker_size),  # 3
        (x1 + marker_size, y2 - marker_size)   # 4
    ]
    for i, (cx, cy) in enumerate(corners):
        line_len = int(15 * scale)
        cv2.line(img, (cx - line_len, cy), (cx + line_len, cy), 255, 2)
        cv2.line(img, (cx, cy - line_len), (cx, cy + line_len), 255, 2)
        cv2.putText(img, str(i + 1), (cx + 8, cy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)

    return img


def apply_perspective_transform(img, src_points, dst_points, output_size):
    src = np.array(src_points, dtype=np.float32)
    dst = np.array(dst_points, dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    result = cv2.warpPerspective(img, M, output_size,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return result


def transform_point(x, y, src_points, dst_points):
    src = np.array(src_points, dtype=np.float32)
    dst = np.array(dst_points, dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    pt = np.array([[[x, y]]], dtype=np.float32)
    result = cv2.perspectiveTransform(pt, M)
    return result[0, 0, 0], result[0, 0, 1]


def generate_dot_image_with_calibration(dots_path, config, output_width=None, output_height=None):
    if output_width is None:
        output_width = config.get("output_width", PADDED_OUTPUT_WIDTH)
    if output_height is None:
        output_height = config.get("output_height", PADDED_OUTPUT_HEIGHT)

    dots = np.loadtxt(dots_path, delimiter=',')

    scale_x = LCD_WINDOW_WIDTH / CAMERA_WIDTH
    scale_y = LCD_WINDOW_HEIGHT / CAMERA_HEIGHT

    tx = config.get("tx", 0)
    ty = config.get("ty", 0)
    img_scale = config.get("scale", 1.0)  # 以中心为基准的缩放
    pad = TRAPEZOID_PADDING

    # LCD 中心坐标
    center_x = LCD_WINDOW_WIDTH / 2
    center_y = LCD_WINDOW_HEIGHT / 2

    default_src = [
        [pad, pad],
        [pad + LCD_WINDOW_WIDTH, pad],
        [pad + LCD_WINDOW_WIDTH, pad + LCD_WINDOW_HEIGHT],
        [pad, pad + LCD_WINDOW_HEIGHT]
    ]
    src_points = config.get("src_points", default_src)
    dst_points = config.get("dst_points", src_points)

    remapped_dots = []
    for dot in dots:
        x_scaled = dot[0] * scale_x
        y_scaled = dot[1] * scale_y

        # 以中心为基准缩放
        x_centered = (x_scaled - center_x) * img_scale + center_x
        y_centered = (y_scaled - center_y) * img_scale + center_y

        x_translated = x_centered + tx
        y_translated = y_centered + ty

        x_padded = x_translated + pad
        y_padded = y_translated + pad

        if src_points != dst_points:
            x_final, y_final = transform_point(x_padded, y_padded, src_points, dst_points)
        else:
            x_final, y_final = x_padded, y_padded

        remapped_dots.append((x_final, y_final))

    img = np.zeros((output_height, output_width), dtype=np.uint8)
    for x, y in remapped_dots:
        ix, iy = int(round(x)), int(round(y))
        if 0 <= ix < output_width and 0 <= iy < output_height:
            cv2.circle(img, (ix, iy), 1, 255, -1)
    return img


# ============== Display Functions ==============

class MonochromeDisplay:
    @staticmethod
    def monochrome_to_rgb(image):
        h, w = image.shape
        scaled_image = np.zeros((h // 3, w, 3), dtype=np.uint8)
        scaled_image[:, :, 0] = image[::3, :]
        scaled_image[:, :, 1] = image[1::3, :]
        scaled_image[:, :, 2] = image[2::3, :]
        return scaled_image

    @staticmethod
    def draw_grid_image(height, width, grid_size=50):
        rows = height // grid_size
        cols = width // grid_size
        image = np.zeros((height, width), dtype=np.uint8)
        for i in range(rows):
            for j in range(cols):
                if (i + j) % 2 == 0:
                    image[i * grid_size:(i + 1) * grid_size, j * grid_size:(j + 1) * grid_size] = 255
        return image


# ============== Camera Functions ==============

class HiKCamera:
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

class AlignmentApp:
    def __init__(self):
        self.dots_csv_paths = [
            "imgs/img1_dots.csv",
            "imgs/img2_dots.csv",
            "imgs/img3_dots.csv",
            "imgs/img4_dots.csv"
        ]
        self.img_output_paths = [
            "imgs/img1.png",
            "imgs/img2.png",
            "imgs/img3.png",
            "imgs/img4.png"
        ]

        self.im_centers = [(885, 385), (885, 1235), (1745, 385), (1745, 1235)]

        self.lcd_width = LCD_WINDOW_WIDTH
        self.lcd_height = LCD_WINDOW_HEIGHT

        self.padded_width = PADDED_OUTPUT_WIDTH
        self.padded_height = PADDED_OUTPUT_HEIGHT
        self.padding = TRAPEZOID_PADDING

        self.configs = [get_default_config() for _ in range(4)]
        self.load_all_configs()

        self.selected_image = 0
        self.tx = 0.0
        self.ty = 0.0
        self.scale = 1.0  # 缩放比例，以中心为基准

        pad = self.padding
        self.corner_points = [
            [pad, pad],
            [pad + self.lcd_width, pad],
            [pad + self.lcd_width, pad + self.lcd_height],
            [pad, pad + self.lcd_height]
        ]
        self.dragging_corner = -1

        self.camera = HiKCamera()
        self.camera_running = False
        self.camera_thread = None

        self.monitors = get_monitors()
        self.display_id = 1 if len(self.monitors) > 1 else 0

        self.verify_mode = False

        self.preview_width = self.padded_width
        self.preview_height = self.padded_height

        # 预览固定尺寸 377 x 388
        self.scaled_preview_width = 377
        self.scaled_preview_height = 388
        self.preview_scale_x = self.scaled_preview_width / self.preview_width
        self.preview_scale_y = self.scaled_preview_height / self.preview_height

        self.cam_canvas_width = CAMERA_DISPLAY_WIDTH
        self.cam_canvas_height = CAMERA_DISPLAY_HEIGHT

        self.display_window = "Projector Display"
        self.camera_fullview_window = "Camera Calibration View (1224x1024)"
        self.show_camera_fullview = False
        self.show_green_grid = True  # Toggle for green reference grid

        self.running = True
        self.photo_image = None
        self.preview_photo = None

        self.dots = self.load_dots(self.dots_csv_paths[0])

        # --- new: flag to only auto-center once at startup (then only on resize) ---
        self._preview_centered_once = False

        self.create_ui()

    def load_dots(self, csv_path):
        if not os.path.exists(csv_path):
            print(f"Dots file not found: {csv_path}")
            return []
        try:
            data = np.loadtxt(csv_path, delimiter=',')
            print(f"Loaded {len(data)} dots from {csv_path}")
            return data.tolist()
        except Exception as e:
            print(f"Error loading dots: {e}")
            return []

    def load_all_configs(self):
        for i in range(4):
            config = load_calibration_config(i + 1)
            if config:
                self.configs[i] = config
                print(f"Loaded config for img{i + 1}")

    # --------- NEW: smart centering so corners are visible on 1920x1080 ---------
    def _center_preview_view(self, center_x=None, center_y=None):
        """
        Center the preview canvas to a target point (in scaled image coordinates),
        using canvas xview/yview fractions.
        """
        if not hasattr(self, "preview_canvas"):
            return

        # Canvas visible size (pixels)
        self.root.update_idletasks()
        vw = max(1, self.preview_canvas.winfo_width())
        vh = max(1, self.preview_canvas.winfo_height())

        # Target center defaults: center of the scaled image
        if center_x is None:
            center_x = self.scaled_preview_width / 2
        if center_y is None:
            center_y = self.scaled_preview_height / 2

        # Compute top-left such that target center is in the middle of viewport
        left = center_x - vw / 2
        top = center_y - vh / 2

        # Clamp
        left = max(0, min(self.scaled_preview_width - vw, left))
        top = max(0, min(self.scaled_preview_height - vh, top))

        # Convert to fraction
        fx = 0.0 if self.scaled_preview_width <= vw else (left / (self.scaled_preview_width - vw))
        fy = 0.0 if self.scaled_preview_height <= vh else (top / (self.scaled_preview_height - vh))

        self.preview_canvas.xview_moveto(fx)
        self.preview_canvas.yview_moveto(fy)

    def _center_preview_to_corners_bbox(self):
        """
        Center view to the bounding box of four corners (so you see the draggable markers).
        """
        xs = [p[0] * self.preview_scale_x for p in self.corner_points]
        ys = [p[1] * self.preview_scale_y for p in self.corner_points]
        cx = (min(xs) + max(xs)) / 2
        cy = (min(ys) + max(ys)) / 2
        self._center_preview_view(cx, cy)

    # --------------------------------------------------------------------------

    def create_ui(self):
        self.root = tk.Tk()
        self.root.title("Alignment Tool - Camera-Projector Calibration (main_update.py)")
        self.root.geometry("1920x1080")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.root.bind("<Left>", lambda e: self.translate(-2, 0))
        self.root.bind("<Right>", lambda e: self.translate(2, 0))
        self.root.bind("<Up>", lambda e: self.translate(0, -2))
        self.root.bind("<Down>", lambda e: self.translate(0, 2))
        self.root.bind("<Shift-Left>", lambda e: self.translate(-1, 0))
        self.root.bind("<Shift-Right>", lambda e: self.translate(1, 0))
        self.root.bind("<Shift-Up>", lambda e: self.translate(0, -1))
        self.root.bind("<Shift-Down>", lambda e: self.translate(0, 1))

        main_frame = ttk.Frame(self.root, padding="5")
        main_frame.pack(fill=tk.BOTH, expand=True)

        left_frame = ttk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        cam_frame = ttk.LabelFrame(left_frame, text="Camera View - FIXED Reference Grid (方格)", padding="5")
        cam_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        self.camera_canvas = tk.Canvas(cam_frame, width=self.cam_canvas_width,
                                       height=self.cam_canvas_height, bg="gray20")
        self.camera_canvas.pack(pady=5)

        self.cam_info_var = tk.StringVar(value="Press 'Start Camera' to begin")
        ttk.Label(cam_frame, textvariable=self.cam_info_var).pack(pady=2)

        # Right side controls
        right_container = ttk.Frame(main_frame, width=420)
        right_container.pack(side=tk.RIGHT, fill=tk.Y, padx=5)
        right_container.pack_propagate(False)

        right_canvas = tk.Canvas(right_container, width=400)
        right_scrollbar = ttk.Scrollbar(right_container, orient="vertical", command=right_canvas.yview)
        right_frame = ttk.Frame(right_canvas)

        right_frame.bind("<Configure>", lambda e: right_canvas.configure(scrollregion=right_canvas.bbox("all")))
        right_canvas.create_window((0, 0), window=right_frame, anchor="nw")
        right_canvas.configure(yscrollcommand=right_scrollbar.set)

        right_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        right_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        def on_mousewheel_right(event):
            right_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        right_canvas.bind_all("<Control-MouseWheel>", on_mousewheel_right)

        display_frame = ttk.LabelFrame(right_frame, text="Display Settings", padding="5")
        display_frame.pack(fill=tk.X, pady=5)

        ttk.Label(display_frame, text="Display ID:").grid(row=0, column=0, sticky="w")
        self.display_var = tk.IntVar(value=self.display_id)
        ttk.Spinbox(display_frame, from_=0, to=len(self.monitors) - 1,
                    textvariable=self.display_var, width=5).grid(row=0, column=1, padx=5)

        img_frame = ttk.LabelFrame(right_frame, text="Image Position (Select Window)", padding="5")
        img_frame.pack(fill=tk.X, pady=5)

        self.img_var = tk.IntVar(value=1)
        for i in range(4):
            ttk.Radiobutton(img_frame, text=f"img{i + 1}", variable=self.img_var,
                            value=i + 1, command=self.on_image_select).grid(row=0, column=i, padx=5)

        trans_frame = ttk.LabelFrame(right_frame, text="Step 1a: Translation & Scale", padding="5")
        trans_frame.pack(fill=tk.X, pady=5)

        ttk.Label(trans_frame, text="TX:").grid(row=0, column=0, sticky="w")
        self.tx_var = tk.DoubleVar(value=0.0)
        self.tx_entry = ttk.Entry(trans_frame, textvariable=self.tx_var, width=6)
        self.tx_entry.grid(row=0, column=1, padx=2)

        ttk.Label(trans_frame, text="TY:").grid(row=0, column=2, sticky="w")
        self.ty_var = tk.DoubleVar(value=0.0)
        self.ty_entry = ttk.Entry(trans_frame, textvariable=self.ty_var, width=6)
        self.ty_entry.grid(row=0, column=3, padx=2)

        ttk.Label(trans_frame, text="Scale:").grid(row=0, column=4, sticky="w")
        self.scale_var = tk.DoubleVar(value=1.0)
        self.scale_entry = ttk.Entry(trans_frame, textvariable=self.scale_var, width=6)
        self.scale_entry.grid(row=0, column=5, padx=2)

        ttk.Button(trans_frame, text="Apply", command=self.apply_translation).grid(row=0, column=6, padx=5)

        trans_btn_frame = ttk.Frame(trans_frame)
        trans_btn_frame.grid(row=1, column=0, columnspan=7, pady=5)
        ttk.Button(trans_btn_frame, text="Reset", command=self.reset_translation).pack(side=tk.LEFT, padx=2)

        ttk.Label(trans_frame, text="Use arrow keys to translate (Shift for fine adjustment)",
                  font=("TkDefaultFont", 8)).grid(row=2, column=0, columnspan=5)

        calib_frame = ttk.LabelFrame(right_frame, text="Calibration Actions", padding="5")
        calib_frame.pack(fill=tk.X, pady=5)

        ttk.Button(calib_frame, text="Save Calibration to ./configs",
                   command=self.save_calibration).pack(fill=tk.X, pady=2)
        ttk.Button(calib_frame, text="Load Calibration",
                   command=self.load_calibration).pack(fill=tk.X, pady=2)
        ttk.Button(calib_frame, text="Show on Projector",
                   command=self.show_on_projector).pack(fill=tk.X, pady=2)

        self.live_projector_var = tk.BooleanVar(value=False)
        self.live_projector_btn = ttk.Checkbutton(
            calib_frame,
            text="Live update projector (real-time calibration)",
            variable=self.live_projector_var,
            command=self.toggle_live_projector
        )
        self.live_projector_btn.pack(fill=tk.X, pady=2)

        camera_frame = ttk.LabelFrame(right_frame, text="Camera Controls", padding="5")
        camera_frame.pack(fill=tk.X, pady=5)

        self.camera_btn = ttk.Button(camera_frame, text="Start Camera",
                                     command=self.toggle_camera)
        self.camera_btn.pack(fill=tk.X, pady=2)

        self.fullview_var = tk.BooleanVar(value=False)
        self.fullview_btn = ttk.Checkbutton(
            camera_frame,
            text="Show 1224x1024 Camera Window (for calibration)",
            variable=self.fullview_var,
            command=self.toggle_fullview
        )
        self.fullview_btn.pack(fill=tk.X, pady=2)

        self.green_grid_var = tk.BooleanVar(value=True)
        self.green_grid_btn = ttk.Checkbutton(
            camera_frame,
            text="Show Green Reference Grid",
            variable=self.green_grid_var,
            command=self.toggle_green_grid
        )
        self.green_grid_btn.pack(fill=tk.X, pady=2)

        exp_frame = ttk.Frame(camera_frame)
        exp_frame.pack(fill=tk.X)
        ttk.Label(exp_frame, text="Exposure (us):").pack(side=tk.LEFT)
        self.exposure_var = tk.DoubleVar(value=100000.0)
        ttk.Entry(exp_frame, textvariable=self.exposure_var, width=10).pack(side=tk.LEFT, padx=5)

        gain_frame = ttk.Frame(camera_frame)
        gain_frame.pack(fill=tk.X)
        ttk.Label(gain_frame, text="Gain (dB):").pack(side=tk.LEFT)
        self.gain_var = tk.DoubleVar(value=22.0)
        ttk.Entry(gain_frame, textvariable=self.gain_var, width=10).pack(side=tk.LEFT, padx=5)

        gen_frame = ttk.LabelFrame(right_frame, text="Step 2: Generate Transformed Image", padding="5")
        gen_frame.pack(fill=tk.X, pady=5)
        ttk.Button(gen_frame, text="Generate & Save imgX.png with Calibration",
                   command=self.regenerate_image).pack(fill=tk.X, pady=2)

        verify_frame = ttk.LabelFrame(right_frame, text="Step 3: Verify Alignment", padding="5")
        verify_frame.pack(fill=tk.X, pady=5)

        ttk.Button(verify_frame, text="Show Generated Dots on Projector",
                   command=lambda: self.show_generated_image_on_projector()).pack(fill=tk.X, pady=2)

        self.verify_var = tk.BooleanVar(value=False)
        self.verify_btn = ttk.Checkbutton(
            verify_frame,
            text="Show original dots on camera (red overlay)",
            variable=self.verify_var,
            command=self.toggle_verify
        )
        self.verify_btn.pack(fill=tk.X, pady=2)

        ttk.Label(verify_frame, text="Compare: projector dots should align with camera red dots",
                  font=("TkDefaultFont", 8)).pack()

        finetune_frame = ttk.Frame(verify_frame)
        finetune_frame.pack(fill=tk.X, pady=5)
        ttk.Label(finetune_frame, text="If not aligned, adjust in Step 1 and regenerate:",
                  font=("TkDefaultFont", 8)).pack()
        ttk.Button(finetune_frame, text="Regenerate & Show on Projector",
                   command=self.regenerate_and_show).pack(fill=tk.X, pady=2)

        # Trapezoidal/Keystone Correction - 鼠标控制梯形校正界面（放在右栏最下方）
        corner_frame = ttk.LabelFrame(right_frame, text="Trapezoidal/Keystone Correction (拖动角点校正)", padding="5")
        corner_frame.pack(fill=tk.X, pady=5)

        self.corner_vars = []
        corners_labels = ["Top-Left", "Top-Right", "Bottom-Right", "Bottom-Left"]
        for i, label in enumerate(corners_labels):
            row = i // 2
            col = (i % 2) * 3
            ttk.Label(corner_frame, text=f"{label}:").grid(row=row, column=col, sticky="w")
            x_var = tk.IntVar(value=self.corner_points[i][0])
            y_var = tk.IntVar(value=self.corner_points[i][1])
            self.corner_vars.append((x_var, y_var))
            ttk.Entry(corner_frame, textvariable=x_var, width=5).grid(row=row, column=col + 1, padx=1)
            ttk.Entry(corner_frame, textvariable=y_var, width=5).grid(row=row, column=col + 2, padx=1)

        corner_btn_frame = ttk.Frame(corner_frame)
        corner_btn_frame.grid(row=2, column=0, columnspan=6, pady=5)
        ttk.Button(corner_btn_frame, text="Apply Corners", command=self.apply_corner_values).pack(side=tk.LEFT, padx=2)
        ttk.Button(corner_btn_frame, text="Reset Corners", command=self.reset_corners).pack(side=tk.LEFT, padx=2)

        ttk.Label(corner_frame, text="Drag corners on preview to adjust",
                  font=("TkDefaultFont", 8)).grid(row=3, column=0, columnspan=6)

        # 梯形校正预览画布 - 放在右栏最下方，可拖动角点
        preview_label_frame = ttk.LabelFrame(right_frame, text="Trapezoid Preview (拖动彩色角点调整)", padding="5")
        preview_label_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        preview_frame = tk.Frame(preview_label_frame, width=390, height=400, bg="gray30")
        preview_frame.pack(fill=tk.BOTH, expand=True)
        preview_frame.pack_propagate(False)

        self.preview_canvas = tk.Canvas(
            preview_frame,
            bg="black",
            scrollregion=(0, 0, self.scaled_preview_width, self.scaled_preview_height)
        )

        v_scroll = tk.Scrollbar(preview_frame, orient=tk.VERTICAL, command=self.preview_canvas.yview)
        h_scroll = tk.Scrollbar(preview_frame, orient=tk.HORIZONTAL, command=self.preview_canvas.xview)
        self.preview_canvas.configure(xscrollcommand=h_scroll.set, yscrollcommand=v_scroll.set)

        v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        h_scroll.pack(side=tk.BOTTOM, fill=tk.X)
        self.preview_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Bind mouse events for corner dragging
        self.preview_canvas.bind("<Button-1>", self.on_canvas_click)
        self.preview_canvas.bind("<B1-Motion>", self.on_canvas_drag)
        self.preview_canvas.bind("<ButtonRelease-1>", self.on_canvas_release)

        # Mouse wheel scrolling
        def on_preview_mousewheel(event):
            delta = int(-1 * (event.delta / 120))
            self.preview_canvas.yview_scroll(delta, "units")

        def on_preview_shift_mousewheel(event):
            delta = int(-1 * (event.delta / 120))
            self.preview_canvas.xview_scroll(delta, "units")

        self.preview_canvas.bind("<MouseWheel>", on_preview_mousewheel)
        self.preview_canvas.bind("<Shift-MouseWheel>", on_preview_shift_mousewheel)

        # Recenter on resize
        def _on_preview_configure(_evt):
            self._center_preview_to_corners_bbox()

        self.preview_canvas.bind("<Configure>", _on_preview_configure)

        self.status_var = tk.StringVar(value="Ready - Select image and calibrate")
        status_label = ttk.Label(right_frame, textvariable=self.status_var,
                                 font=("TkDefaultFont", 9, "bold"), wraplength=380)
        status_label.pack(pady=10)

        # Initial preview update
        self.update_preview()

        # --- NEW: ensure we center once after first draw (so user sees corners immediately) ---
        self.root.after(50, self._center_preview_to_corners_bbox)

    def translate(self, dx, dy):
        self.tx += dx
        self.ty += dy
        self.tx_var.set(self.tx)
        self.ty_var.set(self.ty)
        self.update_preview()
        self.update_current_config()
        if self.live_projector_var.get():
            self.show_on_projector()
        self.status_var.set(f"Translation: TX={self.tx:.1f}, TY={self.ty:.1f}")

    def apply_translation(self):
        self.tx = self.tx_var.get()
        self.ty = self.ty_var.get()
        self.scale = self.scale_var.get()
        self.update_preview()
        self.update_current_config()
        if self.live_projector_var.get():
            self.show_on_projector()
        self.status_var.set(f"Applied: TX={self.tx:.1f}, TY={self.ty:.1f}, Scale={self.scale:.3f}")

    def reset_translation(self):
        self.tx = 0.0
        self.ty = 0.0
        self.scale = 1.0
        self.tx_var.set(0.0)
        self.ty_var.set(0.0)
        self.scale_var.set(1.0)
        self.update_preview()
        self.update_current_config()
        self.status_var.set("Reset: TX=0, TY=0, Scale=1.0")

    def on_image_select(self):
        self.selected_image = self.img_var.get() - 1
        config = self.configs[self.selected_image]

        self.tx = config.get("tx", 0.0)
        self.ty = config.get("ty", 0.0)
        self.scale = config.get("scale", 1.0)
        self.tx_var.set(self.tx)
        self.ty_var.set(self.ty)
        self.scale_var.set(self.scale)

        pad = self.padding
        default_corners = [
            [pad, pad],
            [pad + self.lcd_width, pad],
            [pad + self.lcd_width, pad + self.lcd_height],
            [pad, pad + self.lcd_height]
        ]
        dst_points = config.get("dst_points", default_corners)
        self.corner_points = [list(p) for p in dst_points]

        for i, (x_var, y_var) in enumerate(self.corner_vars):
            x_var.set(int(self.corner_points[i][0]))
            y_var.set(int(self.corner_points[i][1]))

        csv_path = self.dots_csv_paths[self.selected_image]
        if os.path.exists(csv_path):
            self.dots = self.load_dots(csv_path)
        else:
            self.dots = self.load_dots(self.dots_csv_paths[0])

        self.update_preview()
        self.status_var.set(f"Selected img{self.selected_image + 1}")
        self.root.after(50, self._center_preview_to_corners_bbox)

    def on_canvas_click(self, event):
        canvas_x = self.preview_canvas.canvasx(event.x)
        canvas_y = self.preview_canvas.canvasy(event.y)
        # 转换回原始坐标
        x = canvas_x / self.preview_scale_x
        y = canvas_y / self.preview_scale_y

        min_dist = 50
        self.dragging_corner = -1

        for i, (cx, cy) in enumerate(self.corner_points):
            dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
            if dist < min_dist:
                min_dist = dist
                self.dragging_corner = i

    def on_canvas_drag(self, event):
        if self.dragging_corner < 0:
            return

        canvas_x = self.preview_canvas.canvasx(event.x)
        canvas_y = self.preview_canvas.canvasy(event.y)

        # 转换回原始坐标
        x = int(canvas_x / self.preview_scale_x)
        y = int(canvas_y / self.preview_scale_y)

        x = max(0, min(self.padded_width - 1, x))
        y = max(0, min(self.padded_height - 1, y))

        self.corner_points[self.dragging_corner] = [x, y]
        self.corner_vars[self.dragging_corner][0].set(x)
        self.corner_vars[self.dragging_corner][1].set(y)

        self.update_preview()
        self.update_current_config()
        if self.live_projector_var.get():
            self.show_on_projector()

        corner_names = ["Top-Left", "Top-Right", "Bottom-Right", "Bottom-Left"]
        self.status_var.set(f"Dragging {corner_names[self.dragging_corner]}: ({x}, {y})")

    def on_canvas_release(self, event):
        self.dragging_corner = -1

    def apply_corner_values(self):
        for i, (x_var, y_var) in enumerate(self.corner_vars):
            self.corner_points[i] = [x_var.get(), y_var.get()]
        self.update_preview()
        self.update_current_config()
        self.root.after(50, self._center_preview_to_corners_bbox)

    def reset_corners(self):
        pad = self.padding
        self.corner_points = [
            [pad, pad],
            [pad + self.lcd_width, pad],
            [pad + self.lcd_width, pad + self.lcd_height],
            [pad, pad + self.lcd_height]
        ]
        for i, (x_var, y_var) in enumerate(self.corner_vars):
            x_var.set(int(self.corner_points[i][0]))
            y_var.set(int(self.corner_points[i][1]))
        self.update_preview()
        self.update_current_config()
        self.status_var.set("Corners reset to default (300px padding)")
        self.root.after(50, self._center_preview_to_corners_bbox)

    def update_preview(self):
        pad = self.padding
        scale_x = self.preview_scale_x
        scale_y = self.preview_scale_y

        calib_img = generate_calibration_image(self.lcd_width, self.lcd_height,
                                               int(self.tx), int(self.ty), self.scale)

        img = np.zeros((self.padded_height, self.padded_width), dtype=np.uint8)
        img[pad:pad + self.lcd_height, pad:pad + self.lcd_width] = calib_img

        cv2.rectangle(img, (pad, pad), (pad + self.lcd_width, pad + self.lcd_height), 128, 2)

        src_points = [
            [pad, pad],
            [pad + self.lcd_width, pad],
            [pad + self.lcd_width, pad + self.lcd_height],
            [pad, pad + self.lcd_height]
        ]

        if self.corner_points != src_points:
            img = apply_perspective_transform(img, src_points, self.corner_points,
                                              (self.padded_width, self.padded_height))

        # 缩放图片到 377 x 388
        img_scaled = cv2.resize(img, (self.scaled_preview_width, self.scaled_preview_height))
        img_color = cv2.cvtColor(img_scaled, cv2.COLOR_GRAY2RGB)

        # 在缩放后的图上绘制角点
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
        for i, (x, y) in enumerate(self.corner_points):
            sx, sy = int(x * scale_x), int(y * scale_y)
            cv2.circle(img_color, (sx, sy), 10, colors[i], -1)
            cv2.circle(img_color, (sx, sy), 12, (255, 255, 255), 2)
            cv2.putText(img_color, str(i + 1), (sx + 6, sy - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # 绘制边界参考线（缩放后）
        spad_x = int(pad * scale_x)
        spad_y = int(pad * scale_y)
        slcd_w = int(self.lcd_width * scale_x)
        slcd_h = int(self.lcd_height * scale_y)
        cv2.line(img_color, (spad_x, 0), (spad_x, self.scaled_preview_height), (64, 64, 64), 1)
        cv2.line(img_color, (spad_x + slcd_w, 0), (spad_x + slcd_w, self.scaled_preview_height), (64, 64, 64), 1)
        cv2.line(img_color, (0, spad_y), (self.scaled_preview_width, spad_y), (64, 64, 64), 1)
        cv2.line(img_color, (0, spad_y + slcd_h), (self.scaled_preview_width, spad_y + slcd_h), (64, 64, 64), 1)

        preview_rgb = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(preview_rgb)
        self.preview_photo = ImageTk.PhotoImage(image=pil_image)

        self.preview_canvas.delete("all")
        self.preview_canvas.create_image(0, 0, anchor=tk.NW, image=self.preview_photo)
        self.preview_canvas.config(scrollregion=(0, 0, self.scaled_preview_width, self.scaled_preview_height))

        # --- NEW: auto-center once after first draw, so user sees the handles immediately ---
        if not self._preview_centered_once:
            self._preview_centered_once = True
            self.root.after(10, self._center_preview_to_corners_bbox)

    def save_calibration(self):
        pad = self.padding
        src_points = [
            [pad, pad],
            [pad + self.lcd_width, pad],
            [pad + self.lcd_width, pad + self.lcd_height],
            [pad, pad + self.lcd_height]
        ]
        config = {
            "tx": self.tx,
            "ty": self.ty,
            "scale": self.scale,
            "src_points": src_points,
            "dst_points": [list(p) for p in self.corner_points],
            "output_width": self.padded_width,
            "output_height": self.padded_height,
            "lcd_width": self.lcd_width,
            "lcd_height": self.lcd_height
        }
        self.configs[self.selected_image] = config
        save_calibration_config(self.selected_image + 1, config)
        self.status_var.set(f"Saved calibration for img{self.selected_image + 1} to ./configs")

    def load_calibration(self):
        config = load_calibration_config(self.selected_image + 1)
        if config:
            self.configs[self.selected_image] = config

            self.tx = config.get("tx", 0.0)
            self.ty = config.get("ty", 0.0)
            self.scale = config.get("scale", 1.0)
            self.tx_var.set(self.tx)
            self.ty_var.set(self.ty)
            self.scale_var.set(self.scale)

            pad = self.padding
            default_corners = [
                [pad, pad],
                [pad + self.lcd_width, pad],
                [pad + self.lcd_width, pad + self.lcd_height],
                [pad, pad + self.lcd_height]
            ]
            dst_points = config.get("dst_points", default_corners)
            self.corner_points = [list(p) for p in dst_points]
            for i, (x_var, y_var) in enumerate(self.corner_vars):
                x_var.set(int(self.corner_points[i][0]))
                y_var.set(int(self.corner_points[i][1]))

            self.update_preview()
            self.status_var.set(f"Loaded calibration for img{self.selected_image + 1}")
            self.root.after(50, self._center_preview_to_corners_bbox)
        else:
            self.status_var.set(f"No saved calibration for img{self.selected_image + 1}")

    def show_on_projector(self):
        self.display_id = self.display_var.get()
        if self.display_id >= len(self.monitors):
            self.status_var.set("Invalid display ID")
            return

        m = self.monitors[self.display_id]
        width, height = m.width, m.height

        mono_image = MonochromeDisplay.draw_grid_image(height * 3, width, grid_size=50)
        pad = self.padding

        calib_content = generate_calibration_image(self.lcd_width, self.lcd_height,
                                                   int(self.tx), int(self.ty), self.scale)

        calib_img = np.zeros((self.padded_height, self.padded_width), dtype=np.uint8)
        calib_img[pad:pad + self.lcd_height, pad:pad + self.lcd_width] = calib_content

        src_points = [
            [pad, pad],
            [pad + self.lcd_width, pad],
            [pad + self.lcd_width, pad + self.lcd_height],
            [pad, pad + self.lcd_height]
        ]

        if self.corner_points != src_points:
            calib_img = apply_perspective_transform(calib_img, src_points,
                                                    self.corner_points,
                                                    (self.padded_width, self.padded_height))

        display_size = 640
        aspect = self.padded_width / self.padded_height
        if aspect > 1:
            new_w = display_size
            new_h = int(display_size / aspect)
        else:
            new_h = display_size
            new_w = int(display_size * aspect)

        calib_resized = cv2.resize(calib_img, (new_w, new_h))

        square_img = np.zeros((display_size, display_size), dtype=np.uint8)
        x_offset = (display_size - new_w) // 2
        y_offset = (display_size - new_h) // 2
        square_img[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = calib_resized

        rotated = cv2.rotate(square_img, cv2.ROTATE_90_CLOCKWISE)

        center = self.im_centers[self.selected_image]
        x = center[0] - display_size // 2
        y = center[1] - display_size // 2

        y_end = min(y + display_size, mono_image.shape[0])
        x_end = min(x + display_size, mono_image.shape[1])
        mono_image[y:y_end, x:x_end] = rotated[:y_end - y, :x_end - x]

        display_image = MonochromeDisplay.monochrome_to_rgb(mono_image)

        cv2.namedWindow(self.display_window, cv2.WINDOW_NORMAL)
        cv2.moveWindow(self.display_window, m.x, m.y)
        cv2.setWindowProperty(self.display_window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow(self.display_window, display_image)
        cv2.waitKey(1)

        self.status_var.set(f"Showing calibration pattern at img{self.selected_image + 1}")

    def regenerate_image(self):
        self.status_var.set(f"Generating img{self.selected_image + 1}...")
        self.root.update()

        try:
            config = self.configs[self.selected_image]
            csv_path = self.dots_csv_paths[self.selected_image]

            if not os.path.exists(csv_path):
                csv_path = self.dots_csv_paths[0]
                self.status_var.set(f"Using {csv_path} (original not found)")

            img = generate_dot_image_with_calibration(csv_path, config,
                                                      self.lcd_width, self.lcd_height)

            output_path = self.img_output_paths[self.selected_image]
            cv2.imwrite(output_path, img)

            self.status_var.set(f"Saved {output_path} - use Step 3 to show on projector")
        except Exception as e:
            self.status_var.set(f"Error: {str(e)}")
            print(f"Error generating image: {e}")

    def show_generated_image_on_projector(self, img=None):
        self.display_id = self.display_var.get()
        if self.display_id >= len(self.monitors):
            self.status_var.set("Invalid display ID")
            return

        m = self.monitors[self.display_id]
        width, height = m.width, m.height
        mono_image = MonochromeDisplay.draw_grid_image(height * 3, width, grid_size=50)

        if img is None:
            output_path = self.img_output_paths[self.selected_image]
            if os.path.exists(output_path):
                img = cv2.imread(output_path, cv2.IMREAD_GRAYSCALE)
            else:
                self.status_var.set(f"Generated image not found: {output_path}")
                return

        display_size = 640
        aspect = self.padded_width / self.padded_height
        if aspect > 1:
            new_w = display_size
            new_h = int(display_size / aspect)
        else:
            new_h = display_size
            new_w = int(display_size * aspect)

        img_resized = cv2.resize(img, (new_w, new_h))

        square_img = np.zeros((display_size, display_size), dtype=np.uint8)
        x_offset = (display_size - new_w) // 2
        y_offset = (display_size - new_h) // 2
        square_img[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = img_resized

        rotated = cv2.rotate(square_img, cv2.ROTATE_90_CLOCKWISE)

        center = self.im_centers[self.selected_image]
        x = center[0] - display_size // 2
        y = center[1] - display_size // 2

        y_end = min(y + display_size, mono_image.shape[0])
        x_end = min(x + display_size, mono_image.shape[1])
        mono_image[y:y_end, x:x_end] = rotated[:y_end - y, :x_end - x]

        display_image = MonochromeDisplay.monochrome_to_rgb(mono_image)

        cv2.namedWindow(self.display_window, cv2.WINDOW_NORMAL)
        cv2.moveWindow(self.display_window, m.x, m.y)
        cv2.setWindowProperty(self.display_window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow(self.display_window, display_image)
        cv2.waitKey(1)

    def toggle_verify(self):
        self.verify_mode = self.verify_var.get()
        if self.verify_mode:
            self.status_var.set("Showing original dots (red) on camera - compare with projected dots")
        else:
            self.status_var.set("Verification OFF")

    def update_current_config(self):
        pad = self.padding
        src_points = [
            [pad, pad],
            [pad + self.lcd_width, pad],
            [pad + self.lcd_width, pad + self.lcd_height],
            [pad, pad + self.lcd_height]
        ]
        self.configs[self.selected_image] = {
            "tx": self.tx,
            "ty": self.ty,
            "scale": self.scale,
            "src_points": src_points,
            "dst_points": [list(p) for p in self.corner_points],
            "output_width": self.padded_width,
            "output_height": self.padded_height,
            "lcd_width": self.lcd_width,
            "lcd_height": self.lcd_height
        }

    def regenerate_and_show(self):
        self.update_current_config()
        save_calibration_config(self.selected_image + 1, self.configs[self.selected_image])
        self.regenerate_image()
        self.show_generated_image_on_projector()
        self.status_var.set(f"Calibration saved, img{self.selected_image + 1} regenerated and displayed on projector")

    def toggle_live_projector(self):
        if self.live_projector_var.get():
            self.show_on_projector()
            self.status_var.set("Live projector update ON - adjustments update projector in real-time")
        else:
            self.status_var.set("Live projector update OFF")

    def toggle_fullview(self):
        self.show_camera_fullview = self.fullview_var.get()
        if self.show_camera_fullview:
            cv2.namedWindow(self.camera_fullview_window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.camera_fullview_window, CAMERA_DISPLAY_WIDTH, CAMERA_DISPLAY_HEIGHT)
            self.status_var.set("1224x1024 camera window opened for calibration")
        else:
            try:
                cv2.destroyWindow(self.camera_fullview_window)
            except Exception:
                pass
            self.status_var.set("1224x1024 camera window closed")

    def toggle_green_grid(self):
        self.show_green_grid = self.green_grid_var.get()
        if self.show_green_grid:
            self.status_var.set("Green reference grid ON")
        else:
            self.status_var.set("Green reference grid OFF")

    def toggle_camera(self):
        if self.camera_running:
            self.camera_running = False
            self.camera_btn.config(text="Start Camera")
        else:
            if self.start_camera():
                self.camera_btn.config(text="Stop Camera")

    def start_camera(self):
        if not self.camera.initialize():
            self.status_var.set("Camera initialization failed")
            return False

        if not self.camera.open(0, self.exposure_var.get(), self.gain_var.get()):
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
        while self.camera_running and self.running:
            frame = self.camera.get_frame(timeout=1000)
            if frame is None:
                continue

            orig_h, orig_w = frame.shape[:2]
            scaled_frame = cv2.resize(frame, (CAMERA_DISPLAY_WIDTH, CAMERA_DISPLAY_HEIGHT))

            scale_factor = CAMERA_DISPLAY_WIDTH / LCD_WINDOW_WIDTH
            grid_size = int(50 * scale_factor)
            num_lines = 5

            center_x = CAMERA_DISPLAY_WIDTH // 2
            center_y = CAMERA_DISPLAY_HEIGHT // 2

            if self.show_green_grid:
                draw_grid_pattern(scaled_frame, center_x, center_y,
                                  grid_size=grid_size, num_lines=num_lines,
                                  thickness=2, color=(0, 255, 0))

                cv2.putText(scaled_frame, "Reference Grid (FIXED at center)",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(scaled_frame, f"LCD Translate: TX={self.tx:.1f}, TY={self.ty:.1f}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            if self.verify_mode and self.dots:
                scale_x = CAMERA_DISPLAY_WIDTH / CAMERA_WIDTH
                scale_y = CAMERA_DISPLAY_HEIGHT / CAMERA_HEIGHT
                for dot in self.dots:
                    x = int(dot[0] * scale_x)
                    y = int(dot[1] * scale_y)
                    if 0 <= x < CAMERA_DISPLAY_WIDTH and 0 <= y < CAMERA_DISPLAY_HEIGHT:
                        cv2.circle(scaled_frame, (x, y), 2, (0, 0, 255), -1)

            if self.show_camera_fullview:
                try:
                    cv2.imshow(self.camera_fullview_window, scaled_frame)
                    cv2.waitKey(1)
                except Exception:
                    pass

            display_frame = cv2.resize(scaled_frame, (self.cam_canvas_width, self.cam_canvas_height))
            rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)

            try:
                self.root.after(0, self.update_camera_canvas, rgb_frame, orig_w, orig_h)
            except Exception:
                break

        self.camera.close()

    def update_camera_canvas(self, rgb_frame, orig_w=0, orig_h=0):
        if not self.running:
            return
        try:
            pil_image = Image.fromarray(rgb_frame)
            self.photo_image = ImageTk.PhotoImage(image=pil_image)
            self.camera_canvas.delete("all")
            self.camera_canvas.create_image(0, 0, anchor=tk.NW, image=self.photo_image)
            verify_status = " [VERIFY]" if self.verify_mode else ""
            self.cam_info_var.set(f"Camera: {orig_w}x{orig_h} -> {CAMERA_DISPLAY_WIDTH}x{CAMERA_DISPLAY_HEIGHT}{verify_status}")
        except Exception:
            pass

    def on_close(self):
        self.running = False
        self.camera_running = False
        self.show_camera_fullview = False
        if self.camera_thread:
            self.camera_thread.join(timeout=2.0)
        cv2.destroyAllWindows()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    app = AlignmentApp()
    app.run()


if __name__ == "__main__":
    main()
