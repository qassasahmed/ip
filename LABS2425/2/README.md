# Lab 2: Contrast and Histograms

Image Processing  
Dr. Amr Amin  
Ahmed Alqassas  
Autumn 2026-27

## You will learn

- How point operations and neighbourhood operations work in the spatial domain.
- How to stretch image contrast and measure it with RMS contrast.
- How to compute, read, and equalize image histograms.
- How histogram equalization maps intensity levels step by step.

## Setup

```bash
pip install scikit-image matplotlib numpy
```

## Review

- **Sampling** affects spatial resolution by determining pixel density and the level of detail captured.
- **Quantization** affects intensity resolution by determining how many intensity values can be represented.
- **Aliasing** occurs when the sampling rate is too low to capture image detail, causing distortion.
- **Quantization error** is the difference between the continuous intensity and its quantized value.

## Spatial domain

The spatial domain refers to the image plane itself, where methods manipulate pixel values directly. Point operations change each pixel on its own, while neighbourhood operations use nearby pixels (Gonzalez & Woods, Sec. 3.1).

![Diagram comparing single-pixel intensity transformations and neighbourhood spatial filtering](figs/spatial-domain.png)

## Contrast stretching

Contrast stretching expands an image's intensity range to span the full display range. Using the 2nd and 98th percentile limits ignores a few extreme pixels so outliers do not block the stretch ("modified auto-contrast"; Burger & Burge, Sec. 3.4).

```python
from skimage import data, exposure
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.size'] = 8


# Load an example image
image = data.moon()

# Apply contrast stretching
p2, p98 = np.percentile(image, (2, 98))
stretched_image = exposure.rescale_intensity(image, in_range=(p2, p98))


fig, ax = plt.subplots(1, 2)

ax[0].imshow(image, cmap='gray')
ax[0].set_title('Original Image')

ax[1].imshow(stretched_image, cmap='gray')
ax[1].set_title('Contrast-Stretched Image')

fig.tight_layout()
plt.show()
```

![Original moon image side by side with its contrast-stretched version](figs/contrast-stretching.png)

## Histograms

An image histogram shows the frequency distribution of pixel intensity values across the image.

```python
# Plotting
figure, ax = plt.subplots(2, 2)

# Plot first Image
ax[0, 0].imshow(image, cmap='gray')
ax[0, 0].set_title('Original image')

# Plot second Image
ax[0, 1].imshow(stretched_image, cmap='gray', )
ax[0, 1].set_title('Contrast-Stretched Image')

# Plot second histogram
ax[1, 0].hist(image.ravel(), bins= 256, color='black')
ax[1, 0].set_title('Histogram')
ax[1, 0].set_xlabel('Pixel Intensity')
ax[1, 0].set_ylabel('Frequency')

# Plot second histogram
ax[1, 1].hist(stretched_image.ravel(), bins= 256,  color='k')
ax[1, 1].set_title('Histogram')
ax[1, 1].set_xlabel('Pixel Intensity')
ax[1, 1].set_ylabel('Frequency')


figure.tight_layout()
plt.show()
```

![Original and contrast-stretched moon images alongside their intensity histograms](figs/contrast-histograms.png)

## Interpreting a histogram

A histogram's shape summarizes an image's overall brightness and contrast (Burger & Burge, Sec. 2.2):

| Histogram shape | Meaning |
| --- | --- |
| Peaks at lower intensity values | Dark image |
| Peaks at higher intensity values | Bright image |
| Narrow and concentrated | Low contrast |
| Spans a wide range of intensity values | High contrast |

## RMS contrast

RMS (Root Mean Square) contrast quantifies the standard deviation of pixel intensities in a grayscale image:

$$C = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (I_i - \bar{I})^2}$$

```python
# Calculate the RMS contrast for gray_image
mean_intensity_1 = np.mean(image)
rms_contrast_1 = np.sqrt(np.mean((image - mean_intensity_1) ** 2))
print(f'First image RMS contrast = {rms_contrast_1}')

# Calculate the RMS contrast for gray_image_low_contrast
mean_intensity_2 = np.mean(stretched_image)
rms_contrast_2 = np.sqrt(np.mean((stretched_image- mean_intensity_2) ** 2))
print(f'Second image RMS contrast = {rms_contrast_2}')
```

```text
First image RMS contrast = 13.330291211858185
Second image RMS contrast = 42.27173519126207
```

## Histogram equalization

Histogram equalization maps intensities through the cumulative histogram (CDF) so they spread over the full range. It improves global contrast, though not every image looks better after equalization (Gonzalez & Woods, Sec. 3.3, Eq. 3-15; Burger & Burge, Sec. 3.5):

$$s_k = (L-1)\sum_{j=0}^{k} p_j, \quad p_j = \frac{n_j}{N}$$

```python
from skimage import exposure, img_as_ubyte

# Apply histogram equalization
img_eq = exposure.equalize_hist(image)

img_eq = img_as_ubyte(img_eq)

# Plotting
fig, ax = plt.subplots(1, 2, figsize=(15, 5))

ax[0].imshow(img_eq, cmap='gray')
ax[0].set_title('Histogram Equalized Image')

ax[1].hist(img_eq.ravel(), bins=256,  color='k')
ax[1].set_title('Histogram')
ax[1].set_xlabel('Pixel Intensity')
ax[1].set_ylabel('Frequency')

plt.show()
```

![Histogram-equalized moon image and its intensity histogram](figs/histogram-equalization.png)

## Worked example: histogram equalization

Given an image with 8 intensity levels ($0$ to $7$) and the pixel counts below, perform histogram equalization.

| Intensity Level $r_k$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | Total $N$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Frequency $n_k$ | 0 | 0 | 10 | 10 | 20 | 20 | 4 | 0 | 64 |

### Step 1: Probability Density Function (PDF)

Compute $p_k = \frac{n_k}{N}$.

| $r_k$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $n_k$ | 0 | 0 | 10 | 10 | 20 | 20 | 4 | 0 |
| $p_k$ | 0 | 0 | 0.1562 | 0.1562 | 0.3125 | 0.3125 | 0.0625 | 0 |

```python
import numpy as np

r_k = np.arange(8)
n_k = np.array([0, 0, 10, 10, 20, 20, 4, 0]) # Hard coded
N = np.sum(n_k) # Output: 64
p_k = n_k / N # Output: array([0.     , 0.     , 0.15625, 0.15625, 0.3125 , 0.3125 , 0.0625 , 0.     ])
```

### Step 2: Cumulative Distribution Function (CDF)

Compute $s_k = \sum_{j=0}^{k} p_j$.

| $r_k$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $n_k$ | 0 | 0 | 10 | 10 | 20 | 20 | 4 | 0 |
| $p_k$ | 0 | 0 | 0.1562 | 0.1562 | 0.3125 | 0.3125 | 0.0625 | 0 |
| $s_k$ | 0 | 0 | 0.1562 | 0.3125 | 0.625 | 0.9375 | 1 | 1 |

```python
s_k = np.cumsum(p_k) # Output: array([0.     , 0.     , 0.15625, 0.3125 , 0.625  , 0.9375 , 1.     ,  1.     ])
```

> [!NOTE]
> The CDF must reach `1` at the highest intensity level.

### Step 3: Transformation function

Compute $s^{'}_{k} = \left\lfloor (L-1) \times s_k \right\rfloor$, where $L = 8$ is the number of intensity levels.

| $r_k$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $n_k$ | 0 | 0 | 10 | 10 | 20 | 20 | 4 | 0 |
| $p_k$ | 0 | 0 | 0.1562 | 0.1562 | 0.3125 | 0.3125 | 0.0625 | 0 |
| $s_k$ | 0 | 0 | 0.1562 | 0.3125 | 0.625 | 0.9375 | 1 | 1 |
| $s^{'}_k$ | 0 | 0 | 1 | 2 | 4 | 6 | 7 | 7 |

- Each $s^{'}_k$ receives the corresponding $n_k$ pixel count.
- Missing $s^{'}_k$ values (such as `3` and `5`) are assigned `0` frequency.

> [!NOTE]
> Gonzalez & Woods (Sec. 3.3, Eq. 3-15, Example 3.5) round to the nearest integer instead of floor, so their mapping can differ slightly.

### Step 4: Mapping to the new frequencies

| $r_k$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $n^{'}_k$ | 0 | 10 | 10 | 0 | 20 | 0 | 20 | 4 |

Plot the original and equalized discrete histograms side by side.

```python
# Original histogram data
original_rk = np.array([0, 1, 2, 3, 4, 5, 6, 7])
original_nk = np.array([0, 0, 10, 10, 20, 20, 4, 0])

# Equalized histogram data
equalized_rk = np.array([0, 1, 2, 3, 4, 5, 6, 7])
equalized_nk = np.array([0, 10, 10, 0, 20, 0, 20, 4])

# Plotting histograms for original and equalized data
plt.figure(figsize=(12, 5))

# Plot Original Histogram
plt.subplot(1, 2, 1)
plt.bar(original_rk, original_nk, color='r', width=0.5)
plt.title('Original Histogram')
plt.xlabel('Intensity Level (rk)')
plt.ylabel('Frequency (nk)')

# Plot Equalized Histogram
plt.subplot(1, 2, 2)
plt.bar(equalized_rk, equalized_nk, color='b', width=0.5)
plt.title('Equalized Histogram')
plt.xlabel('Intensity Level (rk)')
plt.ylabel('Frequency (n\'k)')

# Show the plots
plt.tight_layout()
plt.show()
```

![Original and equalized discrete 8-level histograms](figs/equalization-example-histograms.png)

## Comparison

Compare the original, contrast-stretched, and histogram-equalized images together with their intensity histograms.

```python
# Plotting
figure, ax = plt.subplots(2, 3)

# Plot first Image
ax[0, 0].imshow(image, cmap='gray')
ax[0, 0].set_title('Original image')

# Plot second Image
ax[0, 1].imshow(stretched_image, cmap='gray')
ax[0, 1].set_title('Contrast-Stretched Image')


# Plot third Image
ax[0, 2].imshow(img_eq, cmap='gray')
ax[0, 2].set_title('Histogram Equalized Image')

# Plot first histogram
ax[1, 0].hist(image.ravel(), bins= 256, color='black')
ax[1, 0].set_title('Histogram')
ax[1, 0].set_xlabel('Pixel Intensity')
ax[1, 0].set_ylabel('Frequency')

# Plot second histogram
ax[1, 1].hist(stretched_image.ravel(), bins= 256,  color='blue')
ax[1, 1].set_title('Histogram')
ax[1, 1].set_xlabel('Pixel Intensity')
ax[1, 1].set_ylabel('Frequency')

# Plot third Histogram
ax[1, 2].hist(img_eq.ravel(), bins= 256,  color='r')
ax[1, 2].set_title('Histogram')
ax[1, 2].set_xlabel('Pixel Intensity')
ax[1, 2].set_ylabel('Frequency')

figure.tight_layout()
plt.show()
```

![Comparison of original, contrast-stretched, and histogram-equalized moon images with their histograms](figs/contrast-comparison.png)

## Key takeaways

- Spatial domain processing operates directly on pixels, either per pixel (point operations) or over local neighbourhoods.
- Percentile-based contrast stretching (2nd–98th percentiles) prevents a few outlier pixels from compressing the rest of the tonal range.
- Histograms reveal brightness and contrast at a glance; RMS contrast summarizes intensity spread as a single standard deviation.
- Histogram equalization flattens and spreads intensities via the CDF, boosting global contrast without guaranteeing better visual quality on every image.

## References

- Gonzalez & Woods, *Digital Image Processing*, 4th ed. ([DIP.pdf](../../BOOKS/DIP.pdf)): Sec. 3.1, Sec. 3.3 (Eq. 3-15, Example 3.5).
- Burger & Burge, *Digital Image Processing: An Algorithmic Introduction* ([Digital Image Processing - An Algrithmic Introduction.pdf](../../BOOKS/Digital%20Image%20Processing%20-%20An%20Algrithmic%20Introduction.pdf)): Sec. 2.2, Sec. 3.4, Sec. 3.5.
