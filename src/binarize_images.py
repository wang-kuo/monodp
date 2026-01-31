import cv2
import numpy as np
from pathlib import Path

# Input and output directories
input_dir = Path("graycode_images/img1_10ms/camera_captured")
output_dir = Path("debug")

# Ensure output directory exists
output_dir.mkdir(parents=True, exist_ok=True)

# ROI from Task 5 in AGENT.MD
ROI_TOP_LEFT_X = 413
ROI_TOP_LEFT_Y = 339
ROI_BOTTOM_RIGHT_X = 1672
ROI_BOTTOM_RIGHT_Y = 1991

# Process all PNG images
for img_path in sorted(input_dir.glob("*.png")):
    # Read image in grayscale
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)

    if img is None:
        print(f"Failed to read: {img_path}")
        continue

    # Create output image (black background, same resolution as original)
    output = np.zeros_like(img)

    # Extract ROI
    roi = img[ROI_TOP_LEFT_Y:ROI_BOTTOM_RIGHT_Y, ROI_TOP_LEFT_X:ROI_BOTTOM_RIGHT_X].copy()

    # Binarize using Otsu's thresholding
    _, roi_binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Determine orientation based on filename and create appropriate structuring element
    filename = img_path.stem
    if filename.startswith('x_'):
        # X patterns have vertical lines - use vertical kernel to connect
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
    elif filename.startswith('y_'):
        # Y patterns have horizontal lines - use horizontal kernel to connect
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
    else:
        # For reference images, use a small square kernel
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    # Apply opening operation (erosion followed by dilation)
    roi_opened = cv2.morphologyEx(roi_binary, cv2.MORPH_OPEN, kernel)

    # Place processed ROI back into full resolution image
    output[ROI_TOP_LEFT_Y:ROI_BOTTOM_RIGHT_Y, ROI_TOP_LEFT_X:ROI_BOTTOM_RIGHT_X] = roi_opened

    # Save result
    output_path = output_dir / f"{img_path.stem}_binary_opened.png"
    cv2.imwrite(str(output_path), output)
    print(f"Processed: {img_path.name} -> {output_path.name}")

print(f"\nDone! Results saved to {output_dir}/")
