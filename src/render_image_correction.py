# -- coding: utf-8 --
"""
Render Image Correction - Subpixel Gaussian Dot Rendering for Valid and Error Dots

This script reads dot positions from corrected_positions_with_estimated.csv and renders
only the valid dots (status=1) and large error dots (status=0) onto a 765x640 monochrome
PNG image using Gaussian subpixel rendering.

Usage:
    python render_image_correction.py [input_csv] [output_png]

Arguments:
    input_csv   - Path to input CSV file (default: debug/corrected_positions_with_estimated.csv)
    output_png  - Path to output PNG file (default: output_correction.png)
"""

import sys
import os
import numpy as np
import cv2

# Image dimensions
IMAGE_WIDTH = 765
IMAGE_HEIGHT = 640

# Gaussian kernel parameters
GAUSSIAN_SIGMA = 1.0
GAUSSIAN_INTENSITY = 255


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


def load_coordinates_with_status(csv_path):
    """
    Load dot coordinates from CSV file with status filtering.

    CSV format: cam_x, cam_y, lcd_x, lcd_y, status
    Status codes:
        1: Valid dot (good)
        0: Large error dot
        -1: Missing dot
        -10: Out of ROI

    Args:
        csv_path: Path to CSV file

    Returns:
        Tuple of (valid_dots, error_dots) where each is a list of (lcd_x, lcd_y) tuples
    """
    valid_dots = []   # status = 1
    error_dots = []   # status = 0

    with open(csv_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split(',')
                if len(parts) >= 5:
                    lcd_x = float(parts[2])
                    lcd_y = float(parts[3])
                    status = int(float(parts[4]))

                    # Skip invalid LCD coordinates
                    if lcd_x < 0 or lcd_y < 0:
                        continue

                    if status == 1:
                        valid_dots.append((lcd_x, lcd_y))
                    elif status == 0:
                        error_dots.append((lcd_x, lcd_y))

    return valid_dots, error_dots


def render_image(dots, width=IMAGE_WIDTH, height=IMAGE_HEIGHT):
    """
    Create image with Gaussian-rendered dots.

    Args:
        dots: List of (x, y) coordinate tuples
        width: Image width
        height: Image height

    Returns:
        Grayscale numpy array with rendered dots
    """
    img = np.zeros((height, width), dtype=np.uint8)

    valid_count = 0
    for x, y in dots:
        # Only render points within bounds
        if 0 <= x < width and 0 <= y < height:
            render_gaussian_point(img, x, y, sigma=GAUSSIAN_SIGMA, intensity=GAUSSIAN_INTENSITY)
            valid_count += 1

    return img, valid_count


def main():
    # Parse arguments
    if len(sys.argv) >= 2:
        input_csv = sys.argv[1]
    else:
        input_csv = os.path.join(os.path.dirname(__file__), "debug", "corrected_positions_with_estimated.csv")

    if len(sys.argv) >= 3:
        output_png = sys.argv[2]
    else:
        output_png = "output_correction.png"

    # Check input file exists
    if not os.path.exists(input_csv):
        print(f"Error: Input CSV not found: {input_csv}")
        sys.exit(1)

    print(f"Input:  {input_csv}")
    print(f"Output: {output_png}")
    print(f"Image size: {IMAGE_WIDTH}x{IMAGE_HEIGHT}")

    # Load coordinates with status filtering
    valid_dots, error_dots = load_coordinates_with_status(input_csv)
    print(f"Loaded {len(valid_dots)} valid dots (status=1)")
    print(f"Loaded {len(error_dots)} error dots (status=0)")

    # Combine valid and error dots for rendering
    all_dots = valid_dots + error_dots
    print(f"Total dots to render: {len(all_dots)}")

    # Render image
    img, rendered_count = render_image(all_dots)
    print(f"Rendered {rendered_count} dots on image")

    # Save as PNG
    cv2.imwrite(output_png, img)
    print(f"Saved: {output_png}")


if __name__ == "__main__":
    main()
