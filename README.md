# MonoDP - Camera-Projector Calibration System

A calibration system for establishing pixel-to-pixel correspondence between a 940nm NIR camera and LCD projector. Used for structured light calibration and dot pattern alignment.

## Project Structure

```
monodp/
├── scripts/                    # Task entry points
│   ├── task2_alignment.py      # Trapezoidal correction & alignment
│   ├── task3_alignment_updated.py  # Updated camera-projector alignment
│   ├── task4_iphone_realign.py # Camera trigger mode GUI
│   ├── task5_calibration.py    # Pixel-to-pixel calibration (main)
│   ├── task5_calibration_auto.py   # Auto test variant
│   ├── task6_correct_points.py # Projector point correction
│   ├── task7_demo_ridge.py     # Ridge rendering demo
│   └── debug_task6.py          # Task 6 debugging
│
├── src/                        # Reusable library code
│   ├── camera.py               # HiKvision camera utilities
│   ├── display.py              # Display/projector functions
│   ├── render_image.py         # Gaussian subpixel rendering
│   ├── render_image_correction.py  # Correction rendering
│   ├── correct_missing_positions.py # Point interpolation
│   ├── extract_dots.py         # Dot extraction utilities
│   ├── binarize_images.py      # Image binarization
│   └── enhance_binarize.py     # Enhanced binarization
│
├── tests/                      # Test files
│   ├── test_correct_projector_points.py
│   ├── test_batch_error_visualization.py
│   ├── test_display.py
│   └── test_run.py
│
├── notebooks/                  # Jupyter notebooks
│   ├── cam_lcd_dots_mapping.ipynb
│   └── test.ipynb
│
├── configs/                    # Configuration files
│   ├── img1_calibration.json   # Calibration parameters
│   └── roi.json                # Region of Interest
│
├── vendor/                     # Third-party dependencies
│   └── MvImport/               # HiKvision camera SDK
│
├── data/                       # Data directories
│   ├── raw/                    # Raw input data
│   ├── intermediate/           # Processing intermediates
│   └── output/                 # Final outputs
│
├── debug/                      # Debug outputs
├── point_info/                 # Camera reference points
├── graycode_images/            # Graycode pattern images
├── calibration_output/         # Calibration results
├── output_projector_points/    # Projector mapping results
│
├── requirements.txt            # Python dependencies
├── AGENT.MD                    # Task specifications
└── README.md                   # This file
```

## Installation

### Prerequisites

- Python 3.8+ (conda environment `iphcab` recommended)
- HiKvision MVS software (for camera SDK)
- Windows OS (for camera SDK compatibility)

### Setup

1. Create conda environment:
```bash
conda create -n iphcab python=3.8
conda activate iphcab
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Install HiKvision MVS software from the official website.

## Task Overview

| Task | Script | Description |
|------|--------|-------------|
| 2 | `task2_alignment.py` | Trapezoidal correction and alignment setup |
| 3 | `task3_alignment_updated.py` | Updated camera-projector synchronization |
| 4 | `task4_iphone_realign.py` | Camera trigger mode configuration |
| 5 | `task5_calibration.py` | Main pixel-to-pixel calibration |
| 6 | `task6_correct_points.py` | Iterative projector point correction |
| 7 | `task7_demo_ridge.py` | Ridge rendering from depth sequence |

## Usage

Run scripts from the project root:

```bash
# Activate environment
conda activate iphcab

# Run a task (example: Task 5)
python scripts/task5_calibration.py

# Run with arguments (example: Task 6)
python scripts/task6_correct_points.py --projector debug/decoded_coordinates.csv --origin debug/origin.csv
```

## Hardware

- **Camera**: HiKvision MV-CS050-10UM (940nm NIR)
- **Resolution**: 2448 x 2048
- **Projector LCD**: 765 x 640

## Configuration

- Camera calibration: `configs/img1_calibration.json`
- Region of Interest: `configs/roi.json`
- Task parameters are defined in each script's constants section

## Output

- Debug visualizations: `debug/`
- Calibration results: `calibration_output/`
- Projector mappings: `output_projector_points/`
