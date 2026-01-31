A HiKvision MV-CS050-10UM camera is connected to this computer. The computer screen resolution is 1920*1080.
Perform all the tasks use the 'monodp' conda environment.
## Task 1
Write a opencv video cam demo program using this HiK vision camera.
- Install all the necessary dependancy to the environment. 
- Enable the gamma correction.
- We can set the gain value.


## Task 2
Based on 'display.py' and 'camera_demo.py', create a new script 'main.py' to perform the following alignment tasks. Install the necessary dependancy in the environement.
- First, perform trapezoidal (keystone) correction to align the camera and the projector.
The camera’s original resolution is 2448 × 2048 (width × height). The projector displays the same image used for trapezoidal correction at the selected image positions (img1, img2, img3, img4). Because the projector has a limited resolution, the image must first be rescaled to a height of 640 pixels while preserving the aspect ratio, and then aligned. I am allowed to perform trapezoidal correction and save the correction parameters for img1, img2, img3, and img4 to ./configs. After the trapezoidal correction is completed, regenerate the scatter plot for img1. The points are stored in imgs/img1_dots.csv, where the CSV contains point coordinates in the original 2448 × 2048 resolution. After applying the scaling and trapezoidal correction, draw circles with radius 1 at the transformed positions and display the resulting image.

- Open the camera like 'camera_demo.py', display the red circle annotated in 'imgs/img1_dot.csv' (x1, y1, x2, y2) on every frame. The circle radius is 2 pixel. The resolution should adjust for this 1920*1080 screen, also adjust the dot position accordingly. Add the alignment sign also to align with the above image.


## Task 3
根据“dislay.py"和”camera_demo.py"提供的信息，建立一个新的脚本“main_update.py”进行这个对齐的工作。这个对齐工作的目的是通过投影同一张图片来实现相机与投影屏幕的像素级别的对齐。“main.py”可以作为参考，但是并不能实现需要的功能。
### 系统介绍
根据"display.py"的方式在一块大的LCD屏幕上显示单色图片，该图片被分为四个小窗口对应img1-img4，每个小窗口对应765*640的框，这个屏幕的每个小窗口都可以被投影仪投影到同一块幕布上。相机与幕布的空间位置有一定的对应关系，所以对于每一个小窗口，我们希望可以进行一次校正，并且可以把校正的参数保留在./config。

### 校正
任务的第一步是做校正，原始的图片为2448*2048 (宽*高)，在LCD的每个中心位置rescale成765*640的图片，把相机采集的图片rescale成1224*1024显示在屏幕上（在相机中心也显示米字）， 我可以通过上下左右平移使米字中心对齐，然后可以进行梯形校正使米字的每条边对齐，提供一个按钮把转换参数放在./configs中。

### 生成转换后的图
点的位置如img1_dots.csv所示，（后续有其他的csv文件校准img2-img4）这个位置是在2448*2048的图像中，读取上一步校正的转换参数，把点绘制到校正后的图像中，并把该图像存为img1, 并在屏幕上img1的位置显示该图片。

### 检测校正
设置一个开关按钮，把img1_dots.csv的点绘制到1224*1044的显示屏上，用于检测是否真的校正准确。

## Task 4
根据“display.py”, "camera_demo.py"和 “main_update.py”提供的信息，完成一个"iphone_realign.py".
- 相机开启trigger 模式，使用line 0 falling edge 做trigger。
- GUI 界面 提供选项
    - 开启相机，相机曝光时间设为10ms，gain设为22. 相机停止后停留在trigger停止的画面上。
    - 相机原始resolution为2448*2048，将其scale成1224*1024显示在gui中。
    - toggle option: 把 img1_dots.csv 原始点的坐标画在scale的画面中。

## Task 5 校准
控制camera与projector LCD屏幕进行pixel到pixel的校准，原始点的信息放在./point_info中，ncc_matches.csv中 left camera存储的是原始信息，01_remap_depth*.csv存储的是不同深度的信息, 每一行存在对应关系。camera的原始resolution为2448*2048， projector的每个点在lcd屏幕上进行高斯核subpixel渲染，原始图像的resolution是2448*2048，投影仪屏幕的resolution为765*640，实际有效显示区域会更小。投影仪的LCD屏幕img1--img4 如以上task中提及，实际有效区域为相机中心直径为640pixel的一个圆圈。计算出一个带小数的中心，1个pixel做sigma，渲染一个3*3的点.根据点的中心，算出周围3*3 pixel中心的灰度值进行显示。
1. 首先做一下camera 与 projector lcd的校准，camera中屏幕的位置在相机坐标系下为 [top_left_x: 413, top_left_y:339, bottom_right_x:1672, bottom_right_y:1991], projector首先显示一个纯白的画面，camera拍照，然后算出实际有效的显示区域，ncc_matches.csv中超出显示区域的点就不考虑。
2. 进行camera与projector的calibration，尝试用格雷码对camera与projector进行pixel与pixel的校正，可以在x方向与y方向分别使用格雷码进行找准，找出对应关系。
3. 将点打到对应的位置上，用subpixel render的方法，用相机拍一张图片，计算每一点与目标点之间的距离，如果第二部校准的准确的话，应该是最近邻的点为目标点。显示点和拍照不断迭代的方式不断修正投影仪LCD显示屏上点的显示位置，直到相机的识别位置与该点接近，该方法迭代50次，或者两次迭代的差值小于0.2个pixel就停止对该点的迭代。
4. 原始信息 left camera 记录的是0深度的平面， 然后有不同深度005--100. 相机曝光时间设为50ms，gain设为22. 可以选择img1 -- img4 进行校准。
5. 输出文件：输出每个点在每个深度上投影仪的显示中心位置，该位置应为浮点数。存成csv文件。显示最后的校准点结果，并用红圈标注ground truth的结果。


## Task 6 Test and Converge
Write a new script "correct_projector_points.py".
Inputs:
- projector dot position csv file, e.g., debug/decoded_coordinates.csv
- ground truth dot position file, e.g., debug/origin_dots.csv
- roi mask: a png file define the valid region, e.g., debug/roi_mask.png
Output:
- corrected projector dots position, e.g., output/corrected_pos_img1.csv
- corrected output img, e.g. output/corrected_dots_illustrate.png

### Step 1: 
This step only consider the points has a valid projector points and ground truth points within the ROI region.
redraw the dots in debug/decoded_coordinates.csv on the projector using the render_image.py. 
The valid region is marked in debug/roi_mask.png. We only consider the points recorded in origin_dots.csv within the valid region only. Divide the roi into 64 patches, In each region, we select one points show it on the projector use its position in decoded_coordinates.csv, we know the ground truth position or the target position in origin_dots.csv corresponding lines. The dots should appear near its target position since it has been calibrated in previous step. 
We select one points in each patch, render a 765*640 image and display it in a similar manner as test_display.py. Then we capture a frame using the camera, and correct these 64 points, which is considered as one iteration. We correct the position in 100 iterations or early stop if all the pixels have a correction of less than 0.2 pixel in this iteration. Then correct next batch until all the valid points within the roi is corrected. Put the float number position to the debug/projector_correct.csv. 

### Step 2:
 If a target dot is in the ROI region but no valid dot match with it, we need to create a new dots at a reasonable place, e.g. the projector image center, also, iteractive with the camera, use 100 steps or early stop if less than 0.2 pixel correction between iteration. This should be performed dot by dot.

## Step 3:
The dots outside the ROI are invalid and keep (-1, -1) in the output csv file.
Draw the corrected projector image based on the render_image.py, show it and also on the camera image show the ground truth position.


## Task 7: Demo a Ridge
Create "demo_ridge.py" to perform this task. Now we have the corresponding projector dots position under "output_projector_points" folder from the camera dots position "point_info". We want to render a ridge from depth 0mm to 100mm and 100mm to 0mm using the area defined in configs/roi_mask. The same line in these files means the same dot.

### Step 1: Correct the wrong points
All the within ROI dots from the camera, should have a corresponding projector dots. connect the projector dots from 0mm to 100mm. We calculate the difference vector for the projector dots between adjacent depth e.g., 000 and 005, if this vector is significantly different from the vector calculated by its nearest 5 points under the camera image, then mark it as invalid. For every depth, predict the invalid position using the three nearest valid points, use the same method in "correct_missing_position.py".
After this step, we have a table of camera points and corresponding projector points.

### Step 2: Render the ridge
We render the ridge from left to right base on the 0mm camera dots, linearly from 0 to 100mm then drop to 0mm within the ROI. In one step linearly predict the projector dots coordinates based on the corrected table generated the step 1. Render the projector dots image and show it on img1.