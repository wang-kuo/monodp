import cv2
import numpy as np
import os
import csv
import argparse


def extract_dots(
    image: np.ndarray,
    min_area: int = 30,
    max_area: int = 100,
    k: float = 0.5,
    use_clahe: bool = True,
    max_aspect_ratio: float = 3.0,
):
    """
    Extracts dot projections from an image using a Difference of Gaussians (DoG)
    approach with adaptive thresholding and basic shape filtering.

    Processing pipeline:
        1. Load grayscale image
        2. Median blur (denoise)
        3. (Optional) CLAHE to boost local contrast
        4. DoG: Gaussian(3x3) - Gaussian(11x11)
        5. Adaptive global threshold: T = mean(dog) + k * std(dog)
        6. Morphological opening to remove small isolated noise
        7. Connected components + area + aspect-ratio filtering

    Args:
        image (np.ndarray): The input image (grayscale).
        min_area (int): Minimum area of a detected dot (in pixels).
        max_area (int): Maximum area of a detected dot (in pixels).
        k (float): Coefficient for adaptive threshold: T = mean + k * std.
        use_clahe (bool): Whether to apply CLAHE before DoG.
        max_aspect_ratio (float): Maximum allowed aspect ratio (max(w,h)/min(w,h))
                                  for a component to be considered approximately round.

    Returns:
        tuple:
            - centroids (list[tuple[int, int]]): List of (x, y) centroids of detected dots.
            - annotated_image (np.ndarray): Original image with detected dots highlighted (BGR).
            - thresh (np.ndarray): Final thresholded binary image (uint8).
    """
    # 1. Load the image in grayscale
    assert len(image.shape) == 2, "Input image must be grayscale"

    # 2. Median blur to remove salt-and-pepper noise
    image_blur = cv2.medianBlur(image, 3)

    # 3. Optional CLAHE to normalize local contrast
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        image_pre = clahe.apply(image_blur)
    else:
        image_pre = image_blur
    
    # threshold image_pre by threshold value 10
    image_pre = cv2.threshold(image_pre, 10, 255, cv2.THRESH_TOZERO)[1]

    # 4. Difference of Gaussians (DoG)
    blur1 = cv2.GaussianBlur(image_pre, (5, 5), 0)
    blur2 = cv2.GaussianBlur(image_pre, (13, 13), 0)
    dog = cv2.subtract(blur1, blur2).astype(np.float32)

    # 5. Adaptive global threshold on the DoG image
    mean_val = float(dog.mean())
    std_val = float(dog.std())
    threshold_value = mean_val + k * std_val

    # Clamp threshold to a reasonable range
    threshold_value = max(1.0, min(threshold_value, 255.0))

    _, thresh = cv2.threshold(dog, threshold_value, 255, cv2.THRESH_BINARY)
    thresh = thresh.astype(np.uint8)

    # 6. Morphological opening to remove small noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

    # 7. Connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        thresh, connectivity=8
    )

    filtered_centroids = []
    annotated_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    for i in range(1, num_labels):  # Skip background label 0
        x, y, w, h, area = stats[i]

        # Area filtering
        if not (min_area <= area <= max_area):
            continue

        # Avoid division by zero
        if w == 0 or h == 0:
            continue

        # Shape filtering: reject overly elongated components
        aspect_ratio = max(w, h) / float(min(w, h))
        if aspect_ratio > max_aspect_ratio:
            continue

        cx, cy = centroids[i]
        cx_i, cy_i = int(round(cx)), int(round(cy))

        # filtered_centroids.append((cx_i, cy_i))
        filtered_centroids.append((cx, cy))
        # Draw a circle at the centroid
        cv2.circle(annotated_image, (cx_i, cy_i), 3, (0, 0, 255), 1)

    return filtered_centroids, annotated_image, thresh


def save_dots_to_csv(image_path: str, centroids):
    """
    Saves the detected dot coordinates to a CSV file.

    Args:
        image_path (str): The path to the input image.
        centroids (list[tuple[int, int]]): List of (x, y) centroids.
    """
    # Create the output filename
    base_filename = os.path.basename(image_path)
    csv_filename = os.path.splitext(base_filename)[0] + '.csv'
    csv_path = os.path.join(os.path.dirname(image_path), csv_filename)

    # Write the coordinates to the CSV file
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['x', 'y'])
        writer.writerows(centroids)

    print(f"Saved {len(centroids)} dot coordinates to {csv_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract dot projections from an image.')
    parser.add_argument('--image_path', type=str, required=True,
                        help='Path to the input image.')
    parser.add_argument('--min_area', type=int, default=15,
                        help='Minimum connected-component area to be considered a dot.')
    parser.add_argument('--max_area', type=int, default=200,
                        help='Maximum connected-component area to be considered a dot.')
    parser.add_argument('--k', type=float, default=1.2,
                        help='Adaptive threshold coefficient: T = mean + k * std.')
    parser.add_argument('--no_clahe', action='store_true',
                        help='Disable CLAHE contrast enhancement.')
    parser.add_argument('--max_aspect_ratio', type=float, default=3.0,
                        help='Maximum allowed aspect ratio (elongation) for dot components.')

    args = parser.parse_args()
    image_path = args.image_path

    try:
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  
    

        centroids, annotated_image, thresh_image = extract_dots(
            image=image,
            min_area=args.min_area,
            max_area=args.max_area,
            k=args.k,
            use_clahe=not args.no_clahe,
            max_aspect_ratio=args.max_aspect_ratio,
        )

        # Save the dot coordinates to a CSV file
        save_dots_to_csv(image_path, centroids)

        # Save the annotated image
        base_filename = os.path.basename(image_path)
        annotated_filename = os.path.splitext(base_filename)[0] + '_annotated.png'
        annotated_path = os.path.join(os.path.dirname(image_path), annotated_filename)
        cv2.imwrite(annotated_path, annotated_image)

        print(f"Detected {len(centroids)} dots.")
        print(f"Annotated image saved to {annotated_path}")

    except FileNotFoundError as e:
        print(e)
