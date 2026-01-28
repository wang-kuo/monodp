##
# The screen is connected with resolution 2560*540. Every pixel is in RGB mode. But on the display,
# The resolution is 2560*1620 in monochrome mode. So the display driver must convert the RGB to monochrome and scale it to fit the display.
##


import numpy as np
from PIL import Image
import cv2
from screeninfo import get_monitors 
import argparse

parser = argparse.ArgumentParser(description="Display RGB image on monochrome display")
parser.add_argument(
    "--display_id", type=int, default=1, help="Display device ID (0-indexed)"
)
parser.add_argument("--img1", type=str, default="imgs/img1.png", help="Path to the first image to display")
parser.add_argument("--img2", type=str, default="imgs/img2.png", help="Path to the second image to display")
parser.add_argument("--img3", type=str, default="imgs/img3.png", help="Path to the third image to display")
parser.add_argument("--img4", type=str, default="imgs/img4.png", help="Path to the fourth image to display")
parser.add_argument("--imwidth", type=int, default=765, help="Width to resize images before display")
parser.add_argument("--imheight", type=int, default=640, help="Height to resize images before display")

args = parser.parse_args()



def rgb_to_monochrome(image):
    # Convert RGB image to grayscale
    assert len(image.shape) == 3 and image.shape[2] == 3, "Input image must be in RGB format"
    h, w, _ = image.shape   
    gray_image = np.zeros((h * 3, w), dtype=np.uint8)
    gray_image[::3, :] = image[:,:,0]  # R
    gray_image[1::3, :] = image[:,:,1]  # G
    gray_image[2::3, :] = image[:,:,2]  # B
    return gray_image

def monochrome_to_rgb(image):
    # Scale the monochrome image to fit the display resolution
    h, w = image.shape
    scaled_image = np.zeros((h // 3, w, 3), dtype=np.uint8)
    scaled_image[:, :, 0] = image[::3, :]  # R
    scaled_image[:, :, 1] = image[1::3, :]  # G
    scaled_image[:, :, 2] = image[2::3, :]  # B
    return scaled_image

# draw a chessboard grid monochrome image with grid size 50 * 50 pixels, with a index number at the center of each grid
def draw_grid_image(height, width, grid_size=50):
    rows = height // grid_size
    cols = width // grid_size
    image = np.zeros((height, width), dtype=np.uint8)
    for i in range(rows):
        for j in range(cols):
            if (i + j) % 2 == 0:
                image[i*grid_size:(i+1)*grid_size, j*grid_size:(j+1)*grid_size] = 255
            # put index number at the center of each grid
            cv2.putText(image, f"{i},{j}", (j*grid_size, i*grid_size + grid_size//2), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,), 1, cv2.LINE_AA)
            
    return image

def draw_black_circle_shape(height, width, centerx, centery, radius):
    image = np.ones((height, width), dtype=np.uint8)*255
    cv2.circle(image, (centerx, centery), radius, (0,), -1)

    return image

def pad_resize_image(image):
    h, w = image.shape[:2]
    target_w, target_h = args.imwidth, args.imheight  # 765x640
    # Calculate aspect ratio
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
    padded_image[(new_h - h) // 2:(new_h - h) // 2 + h, (new_w - w) // 2:(new_w - w) // 2 + w] = image
    resized_image = cv2.resize(padded_image, (target_w, target_h))
    return resized_image

def add_image(image, img_path, im_center):
    img = cv2.imread(img_path)
    # convert to gray
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    img = pad_resize_image(img)  # 765x640
    rotate_img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)  # After rotation: 640x765
    img = rotate_img
    h, w = img.shape[:2]  # h=765, w=640 after rotation
    # Calculate position to center the image at im_center
    x = im_center[0] - w // 2
    y = im_center[1] - h // 2
    print('position:', (x, y), 'size:', (w, h))
    image[y:y+h, x:x+w] = img
    return image

if __name__ == "__main__":
    # select display device 3
    im_center = [(885, 385), (885, 1235), (1745, 385), (1745, 1235)]
    get_monitors = get_monitors()
    m = get_monitors[args.display_id]
    # print display info
    print(f"Display {m.name}: {m.width}x{m.height}+{m.x}+{m.y}")
    
    # Create a blank RGB image
    width, height = m.width, m.height

    # Draw grid on the RGB image
    mono_image = draw_grid_image(height * 3, width, grid_size=50)
    print('mono_image shape:', mono_image.shape)
    # mono_image = draw_black_circle_shape(height * 3, width, centerx=885, centery=1235, radius=315)
    mono_image = add_image(mono_image, "imgs/img_white.png", im_center[0])  # Show debug/img4 at img1 position
    mono_image = add_image(mono_image, args.img2, im_center[1])
    mono_image = add_image(mono_image, args.img3, im_center[2])
    mono_image = add_image(mono_image, args.img4, im_center[3])
    # cv2.imshow("Monochrome Image", mono_image)
    # cv2.waitKey(0)  
    # Convert back to RGB for display purposes
    display_image = monochrome_to_rgb(mono_image)
    
    window_name = "Display Image"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # 先把窗口移到第 3 个显示器的位置
    cv2.moveWindow(window_name, m.x, m.y)

    # 再把窗口设置为全屏
    cv2.setWindowProperty(
        window_name,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN
    )

    # 4. 显示图像
    cv2.imshow(window_name, display_image)
    cv2.waitKey(0)   # 按任意键退出
    cv2.destroyAllWindows()