import cv2
import numpy as np

# Load the image
img = cv2.imread('imgs/roi.bmp', cv2.IMREAD_GRAYSCALE)
print(f"Image shape: {img.shape}")
print(f"Image dtype: {img.dtype}")
print(f"Min/Max values: {img.min()}/{img.max()}")

# Enhancement steps:
# 1. Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
enhanced = clahe.apply(img)

# 2. Apply Gaussian blur to reduce noise
denoised = cv2.GaussianBlur(enhanced, (3, 3), 0)

# 3. Apply unsharp masking for sharpening
gaussian = cv2.GaussianBlur(denoised, (0, 0), 2.0)
sharpened = cv2.addWeighted(denoised, 1.5, gaussian, -0.5, 0)

# Binarization using Otsu's method
_, binary_otsu = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# Also try adaptive thresholding for comparison
binary_adaptive = cv2.adaptiveThreshold(
    sharpened, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
)

# Save results
cv2.imwrite('imgs/roi_enhanced.png', sharpened)
cv2.imwrite('imgs/roi_binary_otsu.png', binary_otsu)
cv2.imwrite('imgs/roi_binary_adaptive.png', binary_adaptive)

print("\nSaved files:")
print("  - imgs/roi_enhanced.png (enhanced image)")
print("  - imgs/roi_binary_otsu.png (Otsu's binarization)")
print("  - imgs/roi_binary_adaptive.png (adaptive binarization)")
