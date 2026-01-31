# -*- coding: utf-8 -*-
"""
Correct missing and large error points positions using nearest neighbor interpolation.
Based on the implementation in cam_lcd_dots_mapping.ipynb
"""

import numpy as np
import os

def correct_missing_positions(input_csv, output_csv):
    """
    Correct missing points (status=-1) and large error points (status=0)
    by interpolating from 3 nearest good neighbors (status=1).

    Args:
        input_csv: Path to input CSV (cam_x, cam_y, lcd_x, lcd_y, status)
        output_csv: Path to output CSV with corrected positions
    """
    # Load data
    data = np.loadtxt(input_csv, delimiter=',')
    cam_coordinates = data[:, 0:2].astype(np.float64)
    lcd_coordinates = data[:, 2:4].astype(np.float64)
    dots_type = data[:, 4].astype(np.int64)

    print(f"Loaded {len(data)} points")
    print(f"  Good points (status=1): {np.sum(dots_type == 1)}")
    print(f"  Error points (status=0): {np.sum(dots_type == 0)}")
    print(f"  Missing points (status=-1): {np.sum(dots_type == -1)}")
    print(f"  Out of ROI (status=-10): {np.sum(dots_type == -10)}")

    # Check if we have enough good points
    good_indices = np.where(dots_type == 1)[0]
    if len(good_indices) < 3:
        print("Error: Not enough good points for interpolation!")
        return

    # Find 3 nearest neighbors for each point that needs correction (status=0 or -1)
    nearest_neighbors = np.zeros((len(cam_coordinates), 3), dtype=np.int64)

    for idx, coord in enumerate(cam_coordinates):
        if dots_type[idx] == 1 or dots_type[idx] == -10:
            continue

        # Calculate distances to all good points
        dists = np.linalg.norm(cam_coordinates[good_indices] - coord, axis=1)
        nn_indices = np.argsort(dists)[:3]
        nearest_neighbors[idx] = good_indices[nn_indices]

    # Correct LCD coordinates using nearest neighbors
    corrected_lcd_coordinates = lcd_coordinates.copy()
    corrected_count = 0

    for idx, neighbors in enumerate(nearest_neighbors):
        if dots_type[idx] == 1 or dots_type[idx] == -10:
            continue

        # Get vectors between neighbors in both coordinate spaces
        vector_lcd_a = lcd_coordinates[neighbors[0]] - lcd_coordinates[neighbors[1]]
        vector_cam_a = cam_coordinates[neighbors[0]] - cam_coordinates[neighbors[1]]
        vector_lcd_b = lcd_coordinates[neighbors[0]] - lcd_coordinates[neighbors[2]]
        vector_cam_b = cam_coordinates[neighbors[0]] - cam_coordinates[neighbors[2]]

        # Vector from first neighbor to the point we're correcting (in camera space)
        vector_cam_o = cam_coordinates[idx] - cam_coordinates[neighbors[0]]

        # Represent vector_cam_o as linear combination of vector_cam_a and vector_cam_b
        A = np.stack([vector_cam_a, vector_cam_b], axis=1)

        try:
            coeffs = np.linalg.lstsq(A, vector_cam_o, rcond=None)[0]
        except np.linalg.LinAlgError:
            print(f"Warning: Could not solve linear system for idx {idx}, using mean of neighbors")
            corrected_lcd_coordinates[idx] = np.mean(lcd_coordinates[neighbors], axis=0)
            corrected_count += 1
            continue

        # Apply same linear combination in LCD space
        vector_lcd_o = coeffs[0] * vector_lcd_a + coeffs[1] * vector_lcd_b

        # Handle degenerate case where coefficients are too large
        if np.linalg.norm(vector_lcd_o) > 30:
            vector_lcd_o = vector_lcd_o / np.linalg.norm(vector_lcd_o) * 10
            print(f"Warning: Large correction vector for idx {idx}, clamping")

        corrected_lcd_coordinates[idx] = lcd_coordinates[neighbors[0]] + vector_lcd_o
        corrected_count += 1

    print(f"\nCorrected {corrected_count} points")

    # Save corrected data
    corrected_data = np.hstack([
        cam_coordinates,
        corrected_lcd_coordinates,
        dots_type.reshape(-1, 1)
    ])

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    # Save with format: cam_x, cam_y, lcd_x, lcd_y, status (all positions as float)
    np.savetxt(output_csv, corrected_data, delimiter=',',
               fmt=['%.6f', '%.6f', '%.6f', '%.6f', '%d'])

    print(f"Saved corrected positions to: {output_csv}")

    return corrected_data

import argparse


if __name__ == "__main__":
    base_dir = os.path.dirname(__file__)
    input_csv = os.path.join(base_dir, "output_50", "corrected_positions_with_errors.csv")
    output_csv = os.path.join(base_dir, "debug", "corrected_positions_with_estimated_30.csv")

    correct_missing_positions(input_csv, output_csv)
