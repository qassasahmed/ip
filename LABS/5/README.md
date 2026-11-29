# Lab 5: Summary of Labs 1-4

Image Processing  
Dr. Amr Amin  
Ahmed Alqassas  
Autumn 2026-27  

> [!NOTE]
> This lab summarizes key concepts from Labs 1–4 with simplified code examples for each topic.

## You will learn

- How digital images are loaded, converted to grayscale, and inspected.
- How contrast stretching and histogram equalization improve global contrast.
- How to resize images with anti-aliasing and match histograms across images.
- How smoothing and edge detection filters clean noise and highlight boundaries.

## Setup

```bash
pip install scikit-image matplotlib numpy
```

## Lab 1: Digital Image Basics

See [Lab 1](../1/README.md) for the full walkthrough.

- Digital image structure: pixels, acquisition, sampling, and quantization.
- Image manipulation using Python libraries such as `skimage` and `matplotlib`.
- Tasks: displaying an image, converting RGB to grayscale, exploring shape and data type, and splitting RGB into individual color channels.

```python
from skimage import data
import matplotlib.pyplot as plt

# Load and display an image
image = data.astronaut()  # Built-in example image
plt.imshow(image)
plt.title("Astronaut Image")
plt.axis('off')
plt.show()
```

![Astronaut RGB image](figs/astronaut.png)

```python
from skimage.color import rgb2gray

# Convert to grayscale
gray_image = rgb2gray(image)
plt.imshow(gray_image, cmap='gray')
plt.title("Grayscale Image")
plt.axis('off')
plt.show()
```

![Grayscale astronaut image](figs/astronaut-grayscale.png)

## Lab 2: Image Processing in Spatial Domain

See [Lab 2](../2/README.md) for the full walkthrough.

- Sampling, quantization, and aliasing.
- Histogram analysis and its interpretation.
- Techniques: contrast stretching, histogram equalization, and RMS contrast calculation.

```python
from skimage import exposure
import numpy as np

# Apply contrast stretching
moon = data.moon()
p2, p98 = np.percentile(moon, (2, 98))
stretched_image = exposure.rescale_intensity(moon, in_range=(p2, p98))

plt.imshow(stretched_image, cmap='gray')
plt.title("Contrast-Stretched Image")
plt.axis('off')
plt.show()
```

![Contrast-stretched moon image](figs/contrast-stretching.png)

```python
from skimage.exposure import equalize_hist
from skimage import img_as_ubyte

# Apply histogram equalization
equalized_image = img_as_ubyte(equalize_hist(moon))
plt.imshow(equalized_image, cmap='gray')
plt.title("Histogram Equalized Image")
plt.axis('off')
plt.show()
```

![Histogram-equalized moon image](figs/histogram-equalization.png)

## Lab 3: Transformations and Histogram Specification

See [Lab 3](../3/README.md) for the full walkthrough.

- Image transformations: rescaling, resizing, and interpolation.
- Histogram specification for customizing image intensity distributions.
- Image negative generation.

```python
from skimage.transform import rescale, resize

# Rescale (scale down by 50%)
rescaled_image = rescale(image, 0.5, anti_aliasing=True, channel_axis=-1)

# Resize (to 128x128 pixels)
resized_image = resize(image, (128, 128), anti_aliasing=True)

plt.imshow(resized_image)
plt.title("Resized Image")
plt.show()
```

![Resized 128x128 astronaut image](figs/resized-astronaut.png)

```python
image = data.moon()
reference = data.text()
matched = exposure.match_histograms(image, reference)

hist, bins = exposure.histogram(matched)
hist_org, bins_org = exposure.histogram(image)
hist_ref, bins_ref = exposure.histogram(reference)

fig, ax = plt.subplots(1, 2, figsize=(10,5))
ax[0].plot(bins_ref, hist_ref, color='k', label='Reference')
ax[0].set_title(" Reference Histogram")
ax[0].legend()

ax[1].plot(bins, hist, color='b', label='Matched')
ax[1].plot(bins_org, hist_org, color='r', label='Original')
ax[1].set_title("Original and Matched Histograms")
ax[1].legend()
plt.show()
```

![Reference histogram alongside original and matched histograms](figs/histogram-matching.png)

## Lab 4: Smoothing and Edge Detection Filters

See [Lab 4](../4/README.md) for the full walkthrough.

- Smoothing filters: Median, Mean, Gaussian.
- Edge detection filters: Sobel, Scharr, Prewitt, Roberts, and Canny.
- Tasks: reducing noise with smoothing filters and highlighting edges using gradient-based filters.

> [!NOTE]
> The median filter snippet reads [Noise_salt_and_pepper.png](Noise_salt_and_pepper.png) from the same folder.

```python
from skimage.filters import median
from skimage import io

# Load a noisy image
noisy_image = io.imread('Noise_salt_and_pepper.png', as_gray=True)
smoothed_image = median(noisy_image)

plt.imshow(smoothed_image, cmap='gray')
plt.title("Median Filtered Image")
plt.axis('off')
plt.show()
```

![Noisy image after median filtering](figs/median-filtered.png)

```python
from skimage.filters import gaussian

# Apply Gaussian filter
smoothed_gaussian = gaussian(noisy_image, sigma=2)
plt.imshow(smoothed_gaussian, cmap='gray')
plt.title("Gaussian Smoothed Image")
plt.axis('off')
plt.show()
```

![Noisy image after Gaussian smoothing with sigma=2](figs/gaussian-smoothed.png)

```python
from skimage.filters import sobel

# Sobel edge detection
edges = sobel(gray_image)
plt.imshow(edges, cmap='gray')
plt.title("Sobel Edge Detection")
plt.axis('off')
plt.show()
```

![Sobel edge detection on grayscale astronaut image](figs/sobel-edges.png)

```python
from skimage.feature import canny

# Canny edge detection
canny_edges = canny(gray_image, sigma=1)
plt.imshow(canny_edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')
plt.show()
```

![Canny edge detection on grayscale astronaut image](figs/canny-edges.png)

## Summary

This lab reviewed:

1. Basics of digital images.
2. Spatial domain processing and histograms.
3. Image transformations.
4. Smoothing and edge detection filters.

## Key takeaways

- Always pass `channel_axis=-1` to `rescale` on RGB images so color channels are not downsampled along with spatial dimensions.
- Contrast stretching and histogram equalization improve global contrast through intensity remapping.
- Median filtering eliminates salt-and-pepper noise cleanly, whereas Gaussian smoothing blurs noise and edges together.
- Gradient operators (Sobel) and multi-stage detectors (Canny) extract object boundaries for downstream tasks.

## References

- Gonzalez & Woods, *Digital Image Processing*, 4th ed. ([DIP.pdf](../../BOOKS/DIP.pdf)): Sec. 2.4, Sec. 3.3, Sec. 3.5, Sec. 10.2.
- Burger & Burge, *Digital Image Processing: An Algorithmic Introduction* ([Digital Image Processing - An Algrithmic Introduction.pdf](../../BOOKS/Digital%20Image%20Processing%20-%20An%20Algrithmic%20Introduction.pdf)): Ch. 1–5.
