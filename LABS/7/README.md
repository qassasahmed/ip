# Lab 7: Detecting Lines and Circles

Image Processing  
Dr. Amr Amin  
Ahmed Alqassas  
Autumn 2026-27  

## You will learn

- How the Hough Line Transform maps edge points from $(x, y)$ image space to $(\rho, \theta)$ parameter space.
- How `cv2.HoughLines` parameters (`rho`, `theta`, `threshold`) control accuracy and runtime.
- How to detect lines step by step on `sudoku.png` in OpenCV.
- How `cv2.HoughCircles` detects circular shapes and what each parameter controls.

## Setup

```bash
pip install scikit-image matplotlib numpy opencv-python
```

## Hough Line Transform

The **Hough Line Transform** is a technique to detect straight lines in an image. It maps edge points in polar coordinates to a parameter space where potential lines can be identified (Gonzalez & Woods, Sec. 10.2; Burger & Burge, Sec. 12.2):

$$\rho = x \cdot \cos(\theta) + y \cdot \sin(\theta)$$

![Line Equation with Polar Coordinates](image-1.png)

Where:
- $\rho$: Perpendicular distance from the origin to the line.
- $\theta$: Angle between the perpendicular line and the horizontal axis.

### Algorithm

1. **Edge Detection**: Use a technique like **Canny** to detect edges in the image.
2. **Parameter Space Accumulation**:
   - For each edge point $(x, y)$:
     - Compute $\rho$ for a range of $\theta$ values.
     - Increment the accumulator at $(\rho, \theta)$.
3. **Thresholding**:
   - Identify peaks in the accumulator space that exceed a certain threshold.
4. **Line Reconstruction**:
   - Convert the detected $(\rho, \theta)$ back into line endpoints in Cartesian coordinates for visualization.

### Function

```python
lines = cv2.HoughLines(edges, 1, np.pi / 180, 200)
```

### Parameters

1. **`edges`**:
   - **Type**: Input image (binary).
   - **Description**: The binary image resulting from edge detection (e.g., Canny).
   - Edge pixels are white (non-zero), and the background is black (zero).

2. **`1` (rho resolution)**:
   - **Type**: `float`.
   - **Description**: The resolution of the accumulator in terms of the distance parameter $\rho$ (in pixels).
   - A value of `1` means the distance resolution is 1 pixel.

   > [!NOTE]
   > Since $\rho$ can take any real value, it must be **quantized** into discrete bins in the accumulator array for practical computation. Hence, the $\rho$-resolution directly affects the precision of the accumulator:

| Distance Resolution $(\rho)$ | Pros | Cons |
| --- | --- | --- |
| 1 pixel | Faster computation, sufficient for most cases | Coarser distance detection, may merge nearby lines |
| 0.5 pixels | Finer detection of closely spaced lines | Slower computation, may detect more noise |

3. **`np.pi / 180` (theta resolution)**:
   - **Type**: `float`.
   - **Description**: The resolution of the accumulator in terms of the angle parameter $\theta$ (in radians).
   - A value of `np.pi / 180` corresponds to 1 degree: $\text{radians} = \text{degrees} \times \frac{\pi}{180}$.

| Angular Resolution $(\theta)$ | Pros | Cons |
| --- | --- | --- |
| $1^\circ$ | Faster computation, sufficient for most use cases | Coarser detection, might miss subtle angles |
| $0.5^\circ$ | Finer detection, higher precision | Slower computation, may detect more noise |

4. **`200` (threshold)**:
   - **Type**: `int`.
   - **Description**: The threshold for the accumulator.
   - Only those $(\rho, \theta)$ values that have at least `200` votes in the accumulator are considered as detected lines.
   - Increasing this value reduces the number of detected lines (useful for noisy images).

> [!NOTE]
> Higher threshold decreases the number of detected lines.

### Output

- **`lines`**:
  - **Type**: array of shape `(N, 1, 2)`, where `N` is the number of detected lines.
  - **Description**: Each detected line is represented by the pair $(\rho, \theta)$:
    - $\rho$: The perpendicular distance from the origin to the line.
    - $\theta$: The angle between the line's normal (the perpendicular from the origin) and the x-axis, in radians.

### Code walkthrough

Walk through line detection on [sudoku.png](sudoku.png) using Canny edge detection followed by `cv2.HoughLines`.

#### Import required libraries

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
```

#### Load the image

Load [sudoku.png](sudoku.png) in grayscale (`0`) from the working directory.

```python
# Load the image
gray = cv2.imread('sudoku.png', 0)
```

#### Preprocessing (Canny edge detection)

Detect edges with lower threshold `50` and upper threshold `150`.

```python
edges = cv2.Canny(gray, 50, 150)
```

#### Apply Hough Line Transform and inspect output shape

Run `cv2.HoughLines` with 1-pixel $\rho$ resolution, $1^\circ$ ($\pi / 180$) $\theta$ resolution, and accumulator threshold `200`, then inspect the returned `(N, 1, 2)` array.

```python
lines = cv2.HoughLines(edges, 1, np.pi / 180, 200)
```

```python
print(lines.shape) #(27, 1, 2)
print(f'lines={lines[0:3]}') 
```

```text
(27, 1, 2)
lines=[[[361.          1.5707964]]

 [[357.          1.5707964]]

 [[304.          0.       ]]]
```

Each entry is $(\rho, \theta)$, where $\rho$ is the perpendicular distance from the origin to the line and $\theta$ is the angle between the line's normal (the perpendicular from the origin) and the x-axis, in radians.

#### Full code

> [!NOTE]
> The full code uses `cv.imshow`, which opens a desktop window and does not render inline in Jupyter.

```python
import math
import cv2 as cv
import numpy as np

src = cv.imread('sudoku.png', cv.IMREAD_GRAYSCALE)

dst = cv.Canny(src, 50, 150)

lines = cv.HoughLines(dst, 1, np.pi / 180, 150)

# Plotting
cdst = cv.cvtColor(dst, cv.COLOR_GRAY2BGR)

if lines is not None:
    for i in range(0, len(lines)):
        rho = lines[i][0][0]
        theta = lines[i][0][1]
        a = math.cos(theta)
        b = math.sin(theta)
        x0 = a * rho
        y0 = b * rho
        pt1 = (int(x0 + 1000*(-b)), int(y0 + 1000*(a)))
        pt2 = (int(x0 - 1000*(-b)), int(y0 - 1000*(a)))
        cv.line(cdst, pt1, pt2, (0,0,255), 3, cv.LINE_AA)

cv.imshow("Source", src)
cv.imshow("Detected Lines (in red) - Standard Hough Line Transform", cdst)
cv.waitKey()
```

## Hough Circle Transform

- The Hough Circle Transform identifies circular shapes in an image using edge detection and parameter space voting (Burger & Burge, Sec. 12.2; Gonzalez & Woods, Sec. 10.2).
- Detected circles are returned as $(x, y, r)$, representing the center coordinates and radius.

### Circle algorithm

1. **Edge Detection**:
   - Uses the Canny edge detector to find edges in the input image.
2. **Parameter Space Accumulation**:
   - For each edge point $(x, y)$, calculate all possible circles that could pass through the point for various radii.
   - Accumulate votes for each $(x, y, r)$ triplet in the parameter space.
3. **Thresholding**:
   - Only retain $(x, y, r)$ triplets where the number of votes exceeds the `param2` threshold.
4. **Circle Reconstruction**:
   - The function returns the $(x, y, r)$ triplets representing the detected circles.

### Circle function

```python
circles = cv2.HoughCircles(image, cv2.HOUGH_GRADIENT, 1, 20, param1=50, param2=30, minRadius=10, maxRadius=50)
```

This line detects circles in an input image using the Hough Circle Transform.

### Circle parameters

1. **`image`**:
   - **Type**: Input image (grayscale).
   - **Description**: The source image where circles are to be detected. It must be a single-channel, 8-bit image (e.g., grayscale).

2. **`cv2.HOUGH_GRADIENT`**:
   - **Type**: Detection method.
   - **Description**: Specifies the method used for detection. The only currently implemented method is `cv2.HOUGH_GRADIENT`, which uses edge detection and a circular accumulator.

3. **`1` (dp)**:
   - **Type**: `float`.
   - **Description**: The inverse ratio of the accumulator resolution to the image resolution.
     - A value of `1` means the accumulator has the same resolution as the input image.
     - A value of `2` means the accumulator resolution is half the image resolution.

4. **`20` (minDist)**:
   - **Type**: `float`.
   - **Description**: Minimum distance between the centers of detected circles.
     - Reduces the likelihood of detecting multiple circles around the same location.

5. **`param1`**:
   - **Type**: `float`.
   - **Description**: The higher threshold for the Canny edge detector. The lower threshold is half of this value.

6. **`param2`**:
   - **Type**: `float`.
   - **Description**: The accumulator threshold for circle detection.
     - Only those circles whose votes exceed this threshold will be returned.

7. **`minRadius`**:
   - **Type**: `int`.
   - **Description**: Minimum circle radius to be detected.
     - Helps avoid detecting very small or irrelevant circles.

8. **`maxRadius`**:
   - **Type**: `int`.
   - **Description**: Maximum circle radius to be detected.
     - Helps avoid detecting excessively large circles.

### Circle output

- **`circles`**:
  - **Type**: array of shape `(1, N, 3)` or `None`, where `N` is the number of detected circles.
  - **Description**: Each detected circle is represented by the tuple `(x, y, r)`:
    - `x`: X-coordinate of the circle's center.
    - `y`: Y-coordinate of the circle's center.
    - `r`: Radius of the circle.

## Key takeaways

- The Hough Line Transform parameterizes lines by $(\rho, \theta)$, where $\theta$ is the angle of the line's normal from the origin.
- Finer $\rho$ and $\theta$ resolutions detect closer lines and subtler angles at higher compute cost, while a higher accumulator threshold filters out spurious lines.
- `cv2.HoughLines` returns an `(N, 1, 2)` array of $(\rho, \theta)$ pairs, which are converted back to endpoints for drawing.
- `cv2.HoughCircles` uses `HOUGH_GRADIENT` voting to return `(1, N, 3)` triplets of `(x, y, r)` constrained by `minDist`, `param1`/`param2`, and radius bounds.

## References

- Gonzalez & Woods, *Digital Image Processing*, 4th ed. ([DIP.pdf](../../BOOKS/DIP.pdf)): Sec. 10.2.
- Burger & Burge, *Digital Image Processing: An Algorithmic Introduction* ([Digital Image Processing - An Algrithmic Introduction.pdf](../../BOOKS/Digital%20Image%20Processing%20-%20An%20Algrithmic%20Introduction.pdf)): Sec. 12.2.
- [Hough Line Transform (OpenCV)](https://docs.opencv.org/3.4/d9/db0/tutorial_hough_lines.html)
- [Hough Circle Transform (OpenCV)](https://docs.opencv.org/3.4/da/d53/tutorial_py_houghcircles.html)
- [Canny Edge Detector (OpenCV)](https://docs.opencv.org/3.4/da/d5c/tutorial_canny_detector.html)
