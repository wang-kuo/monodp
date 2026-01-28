import sys
import traceback

try:
    sys.path.append("Python/MvImport")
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
    print("\nNow running main_update.py...")

    import main_update
    main_update.main()

except Exception as e:
    print(f"\nERROR: {e}")
    traceback.print_exc()
    input("Press Enter to exit...")
