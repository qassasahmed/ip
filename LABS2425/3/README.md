# Lab 3: Point and Geometric Operations

Image Processing  
Dr. Amr Amin  
Ahmed Alqassas  
Autumn 2026-27

## You will learn

- How to invert image intensities using the image negative transformation.
- How to match an image's histogram to a reference image.
- Why downscaling without smoothing causes aliasing, and how anti-aliasing prevents it.
- How interpolation order affects upscaled images, and how rotation handles image bounds.

## Setup

```bash
pip install scikit-image matplotlib numpy
```

## Image negative

The negative of an image with intensity levels in $[0, L - 1]$ is obtained using $s = L - 1 - r$, where $L = 2^{\text{bit depth}}$. Because the image is `uint8`, $L = 256$ and we use `255 - im` (Gonzalez & Woods, Sec. 3.2).

```python
from skimage import data
import matplotlib.pyplot as plt

# Import a built-in image
im = data.astronaut()
print(f'datatype: {im.dtype}')
# Calculate the negative intensities
negim = 255 - im

# Plotting
figure, ax = plt.subplots(1, 2)

# Plot first Image
ax[0].imshow(im)
ax[0].set_title('Original image')
ax[0].axis('off')

# Plot second Image
ax[1].imshow(negim)
ax[1].set_title('Negative Image')
ax[1].axis('off')


figure.tight_layout()
plt.show()
```

```text
datatype: uint8
```

![Original astronaut image side by side with its negative](figs/image-negative.png)

## Histogram matching

Histogram matching reshapes an image's histogram to look like a reference image's histogram (Gonzalez & Woods, Sec. 3.3; Burger & Burge, Sec. 3.6).

```python
from skimage import data, exposure, color
import matplotlib.pyplot as plt

image = color.rgb2gray(data.coffee())
reference = color.rgb2gray(data.astronaut())
matched = exposure.match_histograms(image, reference)

# Compute histogram
hist1, hist_bins1 = exposure.histogram(image)
hist2, hist_bins2 = exposure.histogram(reference)
hist3, hist_bins3 = exposure.histogram(matched)

# Plotting
fig, ax = plt.subplots(2,3, figsize=(20, 10))

#  Original Image
ax[0,0].imshow(image, cmap='gray')
ax[0,0].set_title("Original")
ax[0,0].axis('off')

#  Ref Image
ax[0,1].imshow(reference, cmap='gray')
ax[0,1].set_title("Reference")
ax[0,1].axis('off')

# Matched Image
ax[0,2].imshow(matched, cmap='gray')
ax[0,2].set_title("Matched")
ax[0,2].axis('off')

ax[1,0].plot(hist_bins1, hist1, color='k', label='Histogram')
ax[1,0].set_xlabel("Pixel Intensity")
ax[1,0].set_ylabel("Frequency")

ax[1,1].plot(hist_bins2, hist2, color='k', label='Histogram')
ax[1,1].set_xlabel("Pixel Intensity")
ax[1,1].set_ylabel("Frequency")

ax[1,2].plot(hist_bins3, hist3, color='b', label='Histogram')
ax[1,2].set_xlabel("Pixel Intensity")
ax[1,2].set_ylabel("Frequency")


plt.show()
```

![Original coffee image, reference astronaut image, and histogram-matched image with their histograms](figs/histogram-matching.png)

## Aliasing when downscaling

Shrinking without smoothing (`anti_aliasing=False`) drops detail too fast and creates jagged patterns; `anti_aliasing=True` blurs first (Gonzalez & Woods, Sec. 2.4).

```python
import matplotlib.pyplot as plt

from skimage import data
from skimage.transform import rescale, resize

image = data.camera()
image_rescaled = rescale(image, 0.25, anti_aliasing=False)
image_resized = resize(image, (128, 128), anti_aliasing=True)


fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(15,10))

ax = axes.ravel()

ax[0].imshow(image, cmap='gray')
ax[0].set_title("Original image")

ax[1].imshow(image_rescaled, cmap='gray')
ax[1].set_title("Rescaled image (aliasing)")

ax[2].imshow(image_resized, cmap='gray')
ax[2].set_title("Resized image (no aliasing)")

ax[0].set_xlim(0, 512)
ax[0].set_ylim(512, 0)
plt.tight_layout()
plt.show()
```

![Original camera image compared with downscaled versions with and without anti-aliasing](figs/aliasing-downscaling.png)

## Interpolation

When enlarging, new pixels are estimated from neighbours; `order=1` bilinear, `2` biquadratic, `3` bicubic. Higher order is smoother but slower (Gonzalez & Woods, Sec. 2.4; Burger & Burge, Ch. 22).

> [!NOTE]
> This snippet expects [lena.png](lena.png) in the same folder.

```python
import matplotlib.pyplot as plt
from skimage import data, io
from skimage.transform import rescale

image = io.imread('lena.png', as_gray=True)
image = rescale(image, 0.5)


orders = [1, 2, 3]
interpolation = ['Bilinear', 'Biquadratic', 'Bicubic']

images = [rescale(image,2, order=order) for order in orders] 


fig, axes = plt.subplots(nrows=1, ncols=4,
                         figsize=(20, 5),
                         )
ax = axes.ravel()

ax[0].imshow(image, cmap='gray')
ax[0].set_title('Original Image')
print(f'shape: {image.shape}')

for i, img in enumerate(images):
    ax[i+1].imshow(img, cmap='gray')
    ax[i+1].set_title(f"{interpolation[i]}")

plt.tight_layout()
plt.show()
```

```text
shape: (88, 88)
```

![Downscaled Lena image enlarged using bilinear, biquadratic, and bicubic interpolation](figs/interpolation-comparison.png)

## Rotation

Rotate an image around its center by 45°, 90°, and 180°.

> [!NOTE]
> By default `rotate` keeps the original size, so corners are cut off at 45°; `resize=True` keeps the full image (Gonzalez & Woods, Sec. 2.6; Burger & Burge, Ch. 21).

```python
import matplotlib.pyplot as plt
from skimage import data
from skimage.transform import rotate

# Load an example image
image = data.camera()

# Rotate the image by different angles
image_rotated_45 = rotate(image, angle=45)
image_rotated_90 = rotate(image, angle=90)
image_rotated_180 = rotate(image, angle=180)

# Display original and rotated images
fig, axes = plt.subplots(1, 4, figsize=(12, 6))
axes[0].imshow(image, cmap='gray')
axes[0].set_title("Original")

axes[1].imshow(image_rotated_45, cmap='gray')
axes[1].set_title("Rotated 45°")

axes[2].imshow(image_rotated_90, cmap='gray')
axes[2].set_title("Rotated 90°")

axes[3].imshow(image_rotated_180, cmap='gray')
axes[3].set_title("Rotated 180°")

# Remove axes for a cleaner look
for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()
```

![Original camera image alongside versions rotated by 45, 90, and 180 degrees](figs/image-rotation.png)

## Key takeaways

- An image negative reverses intensities with $s = L - 1 - r$ (`255 - im` for `uint8` images).
- Histogram matching transforms pixel intensities so an image adopts the tonal distribution of a reference image.
- Downscaling without anti-aliasing introduces jagged artifacts; smoothing beforehand avoids aliasing.
- Higher-order interpolation (`bilinear` → `biquadratic` → `bicubic`) produces smoother enlargements at higher compute cost.
- `skimage.transform.rotate` crops rotated corners unless `resize=True` is set.

## References

- Gonzalez & Woods, *Digital Image Processing*, 4th ed. ([DIP.pdf](../../BOOKS/DIP.pdf)): Sec. 2.4, Sec. 2.6, Sec. 3.2, Sec. 3.3.
- Burger & Burge, *Digital Image Processing: An Algorithmic Introduction* ([Digital Image Processing - An Algrithmic Introduction.pdf](../../BOOKS/Digital%20Image%20Processing%20-%20An%20Algrithmic%20Introduction.pdf)): Sec. 3.6, Ch. 21, Ch. 22.
