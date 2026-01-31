import sys
import os
import traceback

try:
    # Add project paths
    project_root = os.path.join(os.path.dirname(__file__), "..")
    sys.path.append(project_root)
    sys.path.append(os.path.join(project_root, "vendor", "MvImport"))
    sys.path.append(os.path.join(project_root, "scripts"))

    print("Importing modules...")

    import tkinter as tk
    print("  tkinter OK")

    from tkinter import ttk
    print("  ttk OK")

    import numpy as np
    print("  numpy OK")

    import cv2
    print("  cv2 OK")

    from PIL import Image, ImageTk
    print("  PIL OK")

    from screeninfo import get_monitors
    print("  screeninfo OK")
    monitors = get_monitors()
    print(f"  Found {len(monitors)} monitors: {monitors}")

    from ctypes import *
    print("  ctypes OK")

    from MvCameraControl_class import *
    print("  MvCameraControl_class OK")

    print("\nAll imports successful!")
    print("\nNow running task3_alignment_updated.py...")

    import task3_alignment_updated
    task3_alignment_updated.main()

except Exception as e:
    print(f"\nERROR: {e}")
    traceback.print_exc()
    input("Press Enter to exit...")
