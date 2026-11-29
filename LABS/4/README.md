# Lab 4: Smoothing and Edge Detection

Image Processing  
Dr. Amr Amin  
Ahmed Alqassas  
Autumn 2026-27  

## You will learn

- How salt-and-pepper (impulse) noise affects images and why median filtering removes it effectively.
- How linear smoothing filters (mean and Gaussian) differ from nonlinear order-statistic filters (median).
- How gradient-based edge operators (Sobel, Scharr, Prewitt, Roberts) and Canny detect object boundaries.
- How image data types relate to intensity levels and storage size in Python.

## Setup

```bash
pip install scikit-image matplotlib numpy
```

## Smoothing filters

Smoothing filters reduce noise or detail by combining pixel values in a local neighbourhood. Salt-and-pepper (impulse) noise introduces isolated bright and dark pixels (Gonzalez & Woods, Sec. 5.2). Linear filters such as mean and Gaussian reduce noise by averaging but blur edges, whereas the nonlinear median filter removes impulse noise while better preserving edges (Gonzalez & Woods, Sec. 3.5; Burger & Burge, Sec. 4.2, Sec. 4.4).

| Filter | Purpose |
| --- | --- |
| Median | Replaces each pixel with the median of its neighborhood, removing salt-and-pepper noise without strong edge blur. |
| Mean | Averages neighboring pixels to create a simple blurring effect. |
| Gaussian | Weights nearby pixels with a Gaussian kernel to reduce high-frequency noise smoothly. |

Further reading: [Types of noise in images](https://medium.com/@Coursesteach/computer-vision-part-14-common-types-of-noise-7e6507cc763c) | [How Blurs & Filters Work (Computerphile)](https://www.youtube.com/watch?v=C_zFhWdM4ic) | [Salt-and-pepper noise example](https://en.wikipedia.org/wiki/Salt-and-pepper_noise#/media/File:Noise_salt_and_pepper.png)

## Salt-and-pepper noise and median filter

Salt-and-pepper noise appears as random black and white dots scattered across an image. Applying `filters.median` removes these extreme outliers cleanly.

> [!NOTE]
> This snippet reads [Noise_salt_and_pepper.png](Noise_salt_and_pepper.png) from the same folder.

```python
from skimage import io
from skimage import filters

import matplotlib.pyplot as plt

image = io.imread('Noise_salt_and_pepper.png', as_gray=True)
smoothed_image = filters.median(image)

titles = ['Original Image', 'Median Filtered Image']

fig, ax = plt.subplots(1, 2)

ax[0].imshow(image, cmap='gray')
ax[1].imshow(smoothed_image, cmap='gray')
for i in range(len(ax)):
    ax[i].axis('off')
    ax[i].set_title(titles[i])

plt.show()
```

![Noisy image with salt-and-pepper noise side by side with its median-filtered result](figs/salt-and-pepper-median.png)

## Median vs mean vs Gaussian

Compare a $5 \times 5$ median filter, a $5 \times 5$ mean filter, and a Gaussian filter ($\sigma = 2$) on the same noisy image. Notice how mean and Gaussian blur the impulse dots rather than eliminating them (Gonzalez & Woods, Sec. 3.5; Burger & Burge, Sec. 4.2, Sec. 4.4).

```python
from skimage import io, filters
from skimage.morphology import square
import matplotlib.pyplot as plt

footprint = square(5)
image = io.imread('Noise_salt_and_pepper.png', as_gray=True)

smoothed_median = filters.median(image, footprint)
smoothed_mean = filters.rank.mean(image, footprint) # Image dtype must be uint8, if not use util.img_as_ubyte to convert it first
smoothed_gaussian = filters.gaussian(image, sigma=2) # Higher sigma means more blurring

fig, ax = plt.subplots(1, 4, figsize=(10, 5))
ax[0].imshow(image, cmap='gray')
ax[1].imshow(smoothed_median, cmap='gray')
ax[2].imshow(smoothed_mean, cmap='gray')
ax[3].imshow(smoothed_gaussian, cmap='gray')

titles = ['Original', 'Median (5)', 'Mean (5)', 'Gaussian (Sigma=2)']
for i in range(len(ax)):
    ax[i].set_title(titles[i])
    ax[i].axis('off')

plt.tight_layout()
plt.show()
```

![Original noisy image compared with 5x5 median, 5x5 mean, and Gaussian sigma=2 filters](figs/smoothing-filters-comparison.png)

## Edge detection

Edge detection identifies object boundaries where image intensity changes sharply (large intensity gradient). Sobel, Scharr, Prewitt, and Roberts approximate the spatial gradient, while Canny adds Gaussian smoothing, non-maximum suppression, and hysteresis thresholding for thin, clean edges (Gonzalez & Woods, Sec. 10.2; Burger & Burge, Ch. 5).

![Diagram illustrating gradient-based edge detection](figs/edge-detection-diagram.png)

- **Sobel, Scharr, Prewitt**: Approximate the intensity gradient, producing bright responses where intensity changes steepest.
- **Roberts**: Uses diagonal differences for sharp edges, though it is more sensitive to noise.
- **Canny**: A multi-stage edge detector that yields cleaner, thinner edges.

> [!TIP]
> Each operator suits different needs, from quick gradient highlights (Sobel) to clean thin edge maps (Canny).

| Filter | Purpose |
| --- | --- |
| Sobel | Highlights edges by calculating the gradient of image intensity in both horizontal and vertical directions. |
| Scharr | Detects edges by approximating the gradient, emphasizing vertical and horizontal edges. |
| Prewitt | Approximates the intensity gradient in horizontal and vertical directions, similar to Sobel but with equal weights. |
| Roberts | Detects edges using diagonal gradients, often resulting in sharper edges but more sensitive to noise. |
| Canny | A multi-step edge detection process (gradient calculation, non-maximum suppression, and hysteresis thresholding), producing highly accurate edges. |

## Edge filters compared

Apply Sobel, Scharr, Prewitt, Roberts, and Canny ($\sigma = 1$) to a grayscale image and compare the resulting edge maps. Further reading: [Edge detection applications](https://www.mathworks.com/discovery/image-segmentation.html).

```python
import matplotlib.pyplot as plt
from skimage import data, filters, feature
from skimage.color import rgb2gray

image = rgb2gray(data.coffee())

sobel_edges = filters.sobel(image)
scharr_edges = filters.scharr(image)
prewitt_edges = filters.prewitt(image)
roberts_edges = filters.roberts(image)
canny_edges = feature.canny(image, sigma=1) # From feature module

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
ax = axes.ravel()

ax[0].imshow(image, cmap='gray')
ax[0].set_title("Original Image")

ax[1].imshow(sobel_edges, cmap='gray')
ax[1].set_title("Sobel Filter")

ax[2].imshow(scharr_edges, cmap='gray')
ax[2].set_title("Scharr Filter")

ax[3].imshow(prewitt_edges, cmap='gray')
ax[3].set_title("Prewitt Filter")

ax[4].imshow(roberts_edges, cmap='gray')
ax[4].set_title("Roberts Filter")

ax[5].imshow(canny_edges, cmap='gray')
ax[5].set_title("Canny Edge Detection")

for a in ax:
    a.axis('off')

plt.tight_layout()
plt.show()
```

![Grayscale coffee image compared with Sobel, Scharr, Prewitt, Roberts, and Canny edge maps](figs/edge-filters-comparison.png)

## Quiz and discussion

Review image shapes, data types, bit depths, storage sizes, and histogram matching. Reference: [scikit-image image data types](https://scikit-image.org/docs/stable/user_guide/data_types.html).

```python
from skimage import data, color, exposure
import matplotlib.pyplot as plt
import numpy as np

# 1 Convert an RGB image into grayscale image. Don’t plot
img = data.astronaut()
gray_image = color.rgb2gray(img)

# 2 Print the shape, number of intensity levels of both RGB and grayscale image.
print(f'The shape of RGB image is:{img.shape}')
print(f'\nThe shape of grayscale image is:{gray_image.shape}')

"""
Levels = 2^bitdepth
to find the bit-depth we use dtype such that:
uint8   ->  8 bits
uint16  -> 16 bits
float32 -> 32 bits
float64 -> 64 bits

Read more here: https://scikit-image.org/docs/stable/user_guide/data_types.html
"""
print(f'\nThe dtype of RGB image is: {img.dtype}') #uint8
print(f'\nThe dtype of grayscale image is: {gray_image.dtype}') #float64

print(f'\nlevels of RGB image: {2**8} levels')
print(f'\nMaximum levels of grayscale image: {2**64} levels') 
# Note: (this is not completely accurate) as float64 shall be used for more precise values, too. The true number of levels is calculated below:
print(f'\nThe true number of levels in grayscale image = {len(np.unique(gray_image))} levels')

# 3 Calculate the storage size of both images in bits.
"""
Storage size = Height * Width * Channels * bit-depth
"""
print(f'\nStorage size of RGB (uint8) = {img.shape[0]*img.shape[1]*img.shape[2]*8} bits')
print(f'\nStorage size of grayscale (float64) = {img.shape[0]*img.shape[1]*64} bits')

# 4 Apply  histogram matching on two grayscale images.
image = data.moon()
reference = data.text()
matched = exposure.match_histograms(image, reference)

# 5 Use exposure to find the histogram of the matched image.
hist, hist_bins = exposure.histogram(matched)
h, b = exposure.histogram(image)

fig, ax = plt.subplots(1, 4, figsize=(15, 5))

ax[0].imshow(image, cmap='gray')
ax[0].set_title("Original")

ax[1].imshow(reference, cmap='gray')
ax[1].set_title("Reference")

ax[2].imshow(matched, cmap='gray')
ax[2].set_title("Matched")

ax[3].plot(hist_bins, hist, color='b', label='Matched')
ax[3].plot(b, h, color='r', label='Original')
ax[3].set_title("Histogram")
ax[3].legend()

fig.tight_layout()
plt.show()
```

```text
The shape of RGB image is:(512, 512, 3)

The shape of grayscale image is:(512, 512)

The dtype of RGB image is: uint8

The dtype of grayscale image is: float64

levels of RGB image: 256 levels

Maximum levels of grayscale image: 18446744073709551616 levels

The true number of levels in grayscale image = 112094 levels

Storage size of RGB (uint8) = 6291456 bits

Storage size of grayscale (float64) = 16777216 bits
```

![Original moon image, reference text image, matched result, and original vs matched histograms](figs/quiz-histogram-matching.png)

## Key takeaways

- Median filtering is a nonlinear order-statistic filter that removes salt-and-pepper (impulse) noise while preserving edges.
- Linear filters (mean, Gaussian) smooth high-frequency noise by averaging, which blurs both noise and object edges.
- Gradient operators (Sobel, Scharr, Prewitt, Roberts) detect edges where intensity changes steepest, whereas Canny adds smoothing, non-maximum suppression, and hysteresis thresholding for clean thin edges.
- `uint8` images have 256 levels (`8` bits/pixel), while `float64` grayscale images occupy `64` bits/pixel even when derived from an 8-bit RGB image.

## References

- Gonzalez & Woods, *Digital Image Processing*, 4th ed. ([DIP.pdf](../../BOOKS/DIP.pdf)): Sec. 3.5, Sec. 5.2, Sec. 10.2.
- Burger & Burge, *Digital Image Processing: An Algorithmic Introduction* ([Digital Image Processing - An Algrithmic Introduction.pdf](../../BOOKS/Digital%20Image%20Processing%20-%20An%20Algrithmic%20Introduction.pdf)): Ch. 4 (Sec. 4.2, Sec. 4.4), Ch. 5.
