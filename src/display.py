"""
Display Class for Monochrome LCD Screen
- The screen is connected with resolution 2560x540 in RGB mode
- Display resolution is 2560x1620 in monochrome mode
- Supports configuration from JSON file
- Supports multiple image windows at configurable positions
"""

import os
import json
import numpy as np
import cv2
from screeninfo import get_monitors
from typing import List, Tuple, Optional, Union


class Display:
    """Display wrapper class with JSON configuration support."""

    DEFAULT_CONFIG = {
        "display_id": 1,
        "image_size": {
            "width": 765,
            "height": 640
        },
        "image_positions": {
            "img1": {"center_x": 885, "center_y": 385},
            "img2": {"center_x": 885, "center_y": 1235},
            "img3": {"center_x": 1745, "center_y": 385},
            "img4": {"center_x": 1745, "center_y": 1235}
        },
        "grid_size": 50,
        "fullscreen": True
    }

    def __init__(self, config_path: str = None):
        """
        Initialize the display.

        Args:
            config_path: Path to JSON configuration file. If None, uses default config.
        """
        self.config = self._load_config(config_path)
        self.monitor = None
        self.width = 0
        self.height = 0
        self.mono_height = 0
        self.canvas = None
        self.window_name = "Display"
        self._window_created = False

    def _load_config(self, config_path: str) -> dict:
        """Load configuration from JSON file."""
        config = self.DEFAULT_CONFIG.copy()
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                loaded = json.load(f)
                # Deep merge for nested dicts
                for key, value in loaded.items():
                    if isinstance(value, dict) and key in config:
                        if isinstance(config[key], dict):
                            config[key].update(value)
                        else:
                            config[key] = value
                    else:
                        config[key] = value
        return config

    def save_config(self, config_path: str):
        """Save current configuration to JSON file."""
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=4)

    @staticmethod
    def list_monitors() -> List[dict]:
        """List all available monitors."""
        monitors = []
        for i, m in enumerate(get_monitors()):
            monitors.append({
                "id": i,
                "name": m.name,
                "width": m.width,
                "height": m.height,
                "x": m.x,
                "y": m.y,
                "is_primary": m.is_primary
            })
            print(f"  [{i}] {m.name}: {m.width}x{m.height} at ({m.x}, {m.y})"
                  f"{' (Primary)' if m.is_primary else ''}")
        return monitors

    def open(self, display_id: int = None) -> bool:
        """
        Open and initialize the display.

        Args:
            display_id: Display device ID. Overrides config value.

        Returns:
            True if successful, False otherwise.
        """
        try:
            monitors = get_monitors()
        except Exception as e:
            print(f"Failed to enumerate monitors: {e}")
            return False

        if display_id is not None:
            self.config["display_id"] = display_id

        target_id = self.config.get("display_id", 1)

        if target_id >= len(monitors):
            print(f"Display {target_id} not found. Available: 0-{len(monitors)-1}")
            return False

        self.monitor = monitors[target_id]
        self.width = self.monitor.width
        self.height = self.monitor.height
        self.mono_height = self.height * 3

        print(f"Display opened: {self.monitor.name} ({self.width}x{self.height}) "
              f"at ({self.monitor.x}, {self.monitor.y})")
        print(f"Monochrome canvas size: {self.width}x{self.mono_height}")

        # Initialize canvas with grid pattern
        self.clear()

        return True

    def clear(self, fill_value: int = 0):
        """
        Clear the canvas.

        Args:
            fill_value: Value to fill (0=black, 255=white)
        """
        self.canvas = np.full((self.mono_height, self.width), fill_value, dtype=np.uint8)

    def draw_grid(self, grid_size: int = None):
        """
        Draw a chessboard grid pattern on the canvas.

        Args:
            grid_size: Grid cell size in pixels. Uses config value if None.
        """
        if grid_size is None:
            grid_size = self.config.get("grid_size", 50)

        rows = self.mono_height // grid_size
        cols = self.width // grid_size

        for i in range(rows):
            for j in range(cols):
                if (i + j) % 2 == 0:
                    self.canvas[i*grid_size:(i+1)*grid_size, j*grid_size:(j+1)*grid_size] = 255
                # Add grid index text
                cv2.putText(self.canvas, f"{i},{j}",
                           (j*grid_size, i*grid_size + grid_size//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (128,), 1, cv2.LINE_AA)

    def draw_circle(self, center_x: int, center_y: int, radius: int,
                    color: int = 0, fill: bool = True):
        """
        Draw a circle on the canvas.

        Args:
            center_x: Circle center X coordinate
            center_y: Circle center Y coordinate
            radius: Circle radius
            color: Circle color (0=black, 255=white)
            fill: Whether to fill the circle
        """
        thickness = -1 if fill else 2
        cv2.circle(self.canvas, (center_x, center_y), radius, (color,), thickness)

    def _pad_resize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Resize image to target size while maintaining aspect ratio.

        Args:
            image: Input grayscale image

        Returns:
            Resized image matching config image_size
        """
        h, w = image.shape[:2]
        target_w = self.config["image_size"]["width"]
        target_h = self.config["image_size"]["height"]

        target_ratio = target_w / target_h
        src_ratio = w / h

        if src_ratio > target_ratio:
            # Source is wider, pad height
            new_w = w
            new_h = int(w / target_ratio)
        else:
            # Source is taller, pad width
            new_h = h
            new_w = int(h * target_ratio)

        padded_image = np.ones((new_h, new_w), dtype=np.uint8) * 255
        pad_y = (new_h - h) // 2
        pad_x = (new_w - w) // 2
        padded_image[pad_y:pad_y + h, pad_x:pad_x + w] = image

        resized_image = cv2.resize(padded_image, (target_w, target_h))
        return resized_image

    def set_image(self, slot: Union[str, int], image: np.ndarray,
                  rotate: bool = True):
        """
        Set an image at a specific slot position.

        Args:
            slot: Image slot name ("img1"-"img4") or index (0-3)
            image: Image to display (grayscale or BGR)
            rotate: Whether to rotate the image 90 degrees clockwise
        """
        # Convert slot to position key
        if isinstance(slot, int):
            slot = f"img{slot + 1}"

        positions = self.config.get("image_positions", {})
        if slot not in positions:
            print(f"Unknown slot: {slot}. Available: {list(positions.keys())}")
            return

        pos = positions[slot]
        center_x = pos["center_x"]
        center_y = pos["center_y"]

        # Convert to grayscale if needed
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Resize to target size
        image = self._pad_resize_image(image)

        # Rotate if requested
        if rotate:
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)

        h, w = image.shape[:2]
        x = center_x - w // 2
        y = center_y - h // 2

        # Ensure bounds
        y1, y2 = max(0, y), min(self.mono_height, y + h)
        x1, x2 = max(0, x), min(self.width, x + w)

        img_y1 = y1 - y
        img_y2 = img_y1 + (y2 - y1)
        img_x1 = x1 - x
        img_x2 = img_x1 + (x2 - x1)

        self.canvas[y1:y2, x1:x2] = image[img_y1:img_y2, img_x1:img_x2]

    def load_image(self, slot: Union[str, int], image_path: str,
                   rotate: bool = True):
        """
        Load an image from file and set it at a specific slot.

        Args:
            slot: Image slot name ("img1"-"img4") or index (0-3)
            image_path: Path to image file
            rotate: Whether to rotate the image 90 degrees clockwise
        """
        if not os.path.exists(image_path):
            print(f"Image not found: {image_path}")
            return

        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"Failed to load image: {image_path}")
            return

        self.set_image(slot, image, rotate)

    def get_slot_center(self, slot: Union[str, int]) -> Tuple[int, int]:
        """
        Get the center position of a slot.

        Args:
            slot: Image slot name ("img1"-"img4") or index (0-3)

        Returns:
            Tuple of (center_x, center_y)
        """
        if isinstance(slot, int):
            slot = f"img{slot + 1}"

        positions = self.config.get("image_positions", {})
        if slot not in positions:
            return (0, 0)

        pos = positions[slot]
        return (pos["center_x"], pos["center_y"])

    def render_gaussian_point(self, img: np.ndarray, center_x: float, center_y: float,
                               sigma: float = 1.0, intensity: int = 255):
        """
        Render a Gaussian subpixel point on an image.

        Args:
            img: Target grayscale image to draw on
            center_x: X coordinate of point center (can be subpixel)
            center_y: Y coordinate of point center (can be subpixel)
            sigma: Gaussian sigma parameter
            intensity: Maximum intensity (0-255)
        """
        h, w = img.shape[:2]
        cx_int = int(round(center_x))
        cy_int = int(round(center_y))

        for i in range(-2, 3):
            for j in range(-2, 3):
                px = cx_int + j
                py = cy_int + i

                if 0 <= px < w and 0 <= py < h:
                    dist_x = px - center_x
                    dist_y = py - center_y
                    dist_sq = dist_x ** 2 + dist_y ** 2
                    weight = np.exp(-dist_sq / (2 * sigma ** 2))
                    pixel_value = int(intensity * weight)
                    img[py, px] = max(img[py, px], pixel_value)

    def render_points(self, points: List[Tuple[float, float]], slot: Union[str, int] = 0,
                      sigma: float = 1.0, intensity: int = 255, show: bool = True) -> np.ndarray:
        """
        Render multiple Gaussian points on a blank LCD image and display at the specified slot.

        Args:
            points: List of (x, y) point coordinates
            slot: Image slot name ("img1"-"img4") or index (0-3)
            sigma: Gaussian sigma parameter for each point
            intensity: Maximum intensity for points (0-255)
            show: Whether to immediately show the result

        Returns:
            The LCD image with rendered points
        """
        # Get image size from config
        img_w = self.config["image_size"]["width"]
        img_h = self.config["image_size"]["height"]

        # Create blank LCD image
        lcd_image = np.zeros((img_h, img_w), dtype=np.uint8)

        # Render each point
        for x, y in points:
            if not np.isnan(x) and not np.isnan(y) and x >= 0 and y >= 0:
                if 0 <= x < img_w and 0 <= y < img_h:
                    self.render_gaussian_point(lcd_image, x, y, sigma=sigma, intensity=intensity)

        # Set image at the specified slot
        self.set_image(slot, lcd_image, rotate=True)

        # Show if requested
        if show:
            self.show(wait_key=1)

        return lcd_image

    def set_slot_position(self, slot: Union[str, int], center_x: int, center_y: int):
        """
        Update the center position of a slot.

        Args:
            slot: Image slot name ("img1"-"img4") or index (0-3)
            center_x: New center X coordinate
            center_y: New center Y coordinate
        """
        if isinstance(slot, int):
            slot = f"img{slot + 1}"

        if "image_positions" not in self.config:
            self.config["image_positions"] = {}

        self.config["image_positions"][slot] = {
            "center_x": center_x,
            "center_y": center_y
        }

    @staticmethod
    def rgb_to_monochrome(image: np.ndarray) -> np.ndarray:
        """
        Convert RGB image to monochrome format for LCD display.

        Args:
            image: RGB image (H, W, 3)

        Returns:
            Monochrome image (H*3, W)
        """
        assert len(image.shape) == 3 and image.shape[2] == 3, \
            "Input image must be in RGB format"

        h, w, _ = image.shape
        gray_image = np.zeros((h * 3, w), dtype=np.uint8)
        gray_image[::3, :] = image[:, :, 0]   # R
        gray_image[1::3, :] = image[:, :, 1]  # G
        gray_image[2::3, :] = image[:, :, 2]  # B
        return gray_image

    @staticmethod
    def monochrome_to_rgb(image: np.ndarray) -> np.ndarray:
        """
        Convert monochrome image to RGB format for display output.

        Args:
            image: Monochrome image (H*3, W)

        Returns:
            RGB image (H, W, 3)
        """
        h, w = image.shape
        scaled_image = np.zeros((h // 3, w, 3), dtype=np.uint8)
        scaled_image[:, :, 0] = image[::3, :]   # R
        scaled_image[:, :, 1] = image[1::3, :]  # G
        scaled_image[:, :, 2] = image[2::3, :]  # B
        return scaled_image

    def show(self, wait_key: int = 0, window_name: str = None) -> int:
        """
        Display the canvas on the screen.

        Args:
            wait_key: Wait time in ms for cv2.waitKey (0 = wait indefinitely)
            window_name: Optional custom window name

        Returns:
            Key code from cv2.waitKey
        """
        if window_name:
            self.window_name = window_name

        # Convert monochrome canvas to RGB for display
        display_image = self.monochrome_to_rgb(self.canvas)

        if not self._window_created:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.moveWindow(self.window_name, self.monitor.x, self.monitor.y)

            if self.config.get("fullscreen", True):
                cv2.setWindowProperty(
                    self.window_name,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN
                )
            self._window_created = True

        cv2.imshow(self.window_name, display_image)
        return cv2.waitKey(wait_key)

    def close(self):
        """Close the display window."""
        if self._window_created:
            cv2.destroyWindow(self.window_name)
            self._window_created = False
            print("Display closed")

    def get_canvas(self) -> np.ndarray:
        """
        Get the current canvas.

        Returns:
            Monochrome canvas as numpy array
        """
        return self.canvas.copy()

    def set_canvas(self, canvas: np.ndarray):
        """
        Set the canvas directly.

        Args:
            canvas: Monochrome image matching canvas dimensions
        """
        if canvas.shape != (self.mono_height, self.width):
            print(f"Canvas size mismatch. Expected {(self.mono_height, self.width)}, "
                  f"got {canvas.shape}")
            return
        self.canvas = canvas.copy()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
        return False


def main():
    """Demo: Display multiple images on the screen."""
    import argparse

    parser = argparse.ArgumentParser(description="Display Demo")
    parser.add_argument("--config", type=str, default="configs/display_config.json",
                        help="Path to display configuration file")
    parser.add_argument("--display_id", type=int, default=None,
                        help="Display device ID")
    parser.add_argument("--img1", type=str, default="imgs/img1.png",
                        help="Path to image 1")
    parser.add_argument("--img2", type=str, default="imgs/img2.png",
                        help="Path to image 2")
    parser.add_argument("--img3", type=str, default="imgs/img3.png",
                        help="Path to image 3")
    parser.add_argument("--img4", type=str, default="imgs/img4.png",
                        help="Path to image 4")
    args = parser.parse_args()

    print("Available monitors:")
    Display.list_monitors()

    display = Display(config_path=args.config)

    if not display.open(args.display_id):
        return

    # Draw grid background
    display.draw_grid()

    # Load images
    if os.path.exists(args.img1):
        display.load_image("img1", args.img1)
    if os.path.exists(args.img2):
        display.load_image("img2", args.img2)
    if os.path.exists(args.img3):
        display.load_image("img3", args.img3)
    if os.path.exists(args.img4):
        display.load_image("img4", args.img4)

    print("\nDisplaying images. Press any key to exit.")
    display.show(wait_key=0)
    display.close()


if __name__ == "__main__":
    main()
