# Lab 1: Digital Image Basics

Image Processing  
Dr. Amr Amin  
Ahmed Alqassas  
Autumn 2026-27

## You will learn

- How a continuous scene becomes a digital image through acquisition, sampling, and quantization.
- How to load, display, and inspect image shapes and data types in Python.
- How to calculate uncompressed image size in memory.
- How to separate RGB channels, form CMY complements, and modify pixel values directly.

## Setup

```bash
pip install scikit-image matplotlib numpy
```

## Digital images

A digital image is composed of a finite number of elements, each with a particular location and value, called **pixels**.

## Image formation

In the digital world, representing a function $f(x) = y$ requires discretizing the inputs and defining a finite set of possible outputs. An image can be viewed as a function of pixel location $I(u, v) = P$, so storing it on a computer requires discrete $(u, v)$ coordinates and a finite set of possible $P$ values.

![Array of sensors](figs/sensors.png)

Digital images are created in three steps:

1. **Acquisition** converts light into an electrical signal using an array of sensors.
2. **Sampling** selects discrete points from the continuous signal.
3. **Quantization** assigns a finite set of values to the sampled pixels.

## Load and show an image

Load the built-in RGB `astronaut` sample from `scikit-image` and display it with `matplotlib`.

```python
from skimage import data
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.size'] = 8

# Load a built-in image from skimage
image = data.astronaut()  # Load the astronaut image (RGB)

# Display the image using matplotlib
plt.imshow(image)

plt.title('Astronaut Image')
plt.show()
```

![Astronaut RGB image loaded from scikit-image](figs/astronaut.png)

## RGB to grayscale

Convert the 3-channel RGB image into a single-channel intensity image using `color.rgb2gray` and display both side by side.

```python
from skimage import color

# Load a built-in image from skimage (astronaut image in RGB)
image = data.astronaut()

# Convert the image to grayscale
gray_image = color.rgb2gray(image)

# Display the original and grayscale images side by side
fig, axes = plt.subplots(1, 2, figsize=(10, 5))

# Display the original RGB image
axes[0].imshow(image)
axes[0].set_title("Original Image")

# Display the grayscale image
axes[1].imshow(gray_image, cmap='gray')
axes[1].set_title("Grayscale Image")
plt.show()
```

![Original RGB astronaut image side by side with its grayscale version](figs/rgb-to-grayscale.png)

## Shape and data type

Pixel coordinates are `(row, column)` with the origin at the top-left; `shape` is `(height, width)` for grayscale and `(height, width, channels)` for RGB (Burger & Burge, Sec. 1.4.5; Gonzalez & Woods, Sec. 2.4).

```python
# Show the shape and data type of the grayscale image
print(f"Grayscale image size (height, width): {gray_image.shape}")
print(f"Grayscale image Data type: {gray_image.dtype}")
```

```text
Grayscale image size (height, width): (512, 512)
Grayscale image Data type: float64
```

```python
# Show the shape and data type of the grayscale image
print(f"Original image size (height, width, channels): {image.shape}")
print(f"Original image Data type: {image.dtype}")
```

```text
Original image size (height, width, channels): (512, 512, 3)
Original image Data type: uint8
```

> [!NOTE]
> `rgb2gray` returns `float64` in `[0, 1]`; the original is `uint8` in `[0, 255]`.

## Image size in memory

The uncompressed memory footprint of an image depends on its dimensions, channel count, and bit depth (Gonzalez & Woods, Sec. 2.4; Burger & Burge, Sec. 1.5.7):

$$\text{bytes} = \text{rows} \times \text{columns} \times \text{channels} \times \frac{\text{bits per channel}}{8}$$

### Example 1

Determine the number of bytes necessary to store an uncompressed RGB color image of size $384 \times 512$ pixels using 8, 12, 16, and 64 bits per color channel.

| Bit-depth | Rows | Columns | Channels | Bytes per element | Size in bytes |
| --- | --- | --- | --- | --- | --- |
| 8 | 384 | 512 | 3 | 8/8 = 1 | 589,824 |
| 12 | 384 | 512 | 3 | 12/8 = 1.5 | 884,736 |
| 16 | 384 | 512 | 3 | 16/8 = 2 | 1,179,648 |
| 64 | 384 | 512 | 3 | 64/8 = 8 | 4,718,592 |

### Example 2

An uncompressed grayscale image of size $256 \times 256$ pixels is stored using a bit-depth of 16 bits. How many bytes are required to store the image?

| Bit-depth | Rows | Columns | Channels | Bytes per element | Size in bytes |
| --- | --- | --- | --- | --- | --- |
| 16 | 256 | 256 | 1 | 16/8 = 2 | 131,072 |

## Split RGB channels

Index the third axis (`0`, `1`, `2`) to extract red, green, and blue planes, then stack each with zeroed arrays to visualize its color contribution.

```python
import numpy as np
# Load the built-in astronaut image
image = data.astronaut()

# Split the image into R, G, B channels
red_channel = image[:, :, 0]
green_channel = image[:, :, 1]
blue_channel = image[:, :, 2]
allBlack = np.zeros_like(red_channel)

just_red = np.stack((red_channel, allBlack, allBlack), axis=2) # pay attention to axis = 2
just_green = np.stack((allBlack, green_channel, allBlack), axis=2)
just_blue = np.stack((allBlack, allBlack, blue_channel), axis=2)


# Create a plot to display the original and the channels
fig, axes = plt.subplots(1, 4, figsize=(15, 5))

# Original image
axes[0].imshow(image)
axes[0].set_title("Original Image")

# Red channel
axes[1].imshow(just_red)
axes[1].set_title("Red Channel")

# Green channel
axes[2].imshow(just_green)
axes[2].set_title("Green Channel")

# Blue channel
axes[3].imshow(just_blue)
axes[3].set_title("Blue Channel")
plt.show()
```

![Original astronaut image alongside its separated red, green, and blue channels](figs/rgb-channels.png)

## CMY combinations

Cyan, magenta, and yellow are the complements of red, green, and blue ($C = 1 - R$, $M = 1 - G$, $Y = 1 - B$); removing one RGB channel shows that colour (Gonzalez & Woods, Sec. 6.2).

```python
gb_image = np.stack((allBlack, green_channel, blue_channel), axis=2)
rb_image = np.stack((red_channel, allBlack, blue_channel), axis=2)
rg_image = np.stack((red_channel, green_channel, allBlack), axis=2)

# Create a plot to display the original and the channels
fig, axes = plt.subplots(1, 4, figsize=(15, 5))

# Original image
axes[0].imshow(image)
axes[0].set_title("Original Image")

# Cyan
axes[1].imshow(gb_image)
axes[1].set_title("Cyan Channel")

# Magenta
axes[2].imshow(rb_image)
axes[2].set_title("Magenta Channel")

# Yellow
axes[3].imshow(rg_image)
axes[3].set_title("Yellow Channel")
plt.show()
```

![Original astronaut image alongside its cyan, magenta, and yellow channel combinations](figs/cmy-channels.png)

> [!TIP]
> Another way to do this is simply setting the channel you want to remove in the original image to zero.

## Modify pixel values

Because images are NumPy arrays, slicing rows, columns, and channels lets you directly overwrite pixel intensities in selected regions.

```python
org_im = data.astronaut()
fk_im = org_im.copy()

fk_im[99:104, 200:206, 0] = 20
fk_im[99:104, 200:206, 1] = 150
fk_im[99:104, 200:206, 2] = 180

fk_im[102:107, 244:250, 0] = 20
fk_im[102:107, 244:250, 1] = 150
fk_im[102:107, 244:250, 2] = 180


# Create a plot to display the original and the channels
fig, axes = plt.subplots(1, 2)

# Original image
axes[0].imshow(org_im)
axes[0].set_title("Original Image")

# Fake image
axes[1].imshow(fk_im)
axes[1].set_title("Fake Image")
plt.show()
```

![Original astronaut image side by side with the modified image showing two small colored patches](figs/modified-pixels.png)

## Key takeaways

- Digital images are formed by acquisition, spatial sampling, and intensity quantization.
- Grayscale images have 2D shape `(height, width)`, while RGB images have 3D shape `(height, width, channels)` with `(row, column)` origin at the top-left.
- `rgb2gray` outputs `float64` in `[0, 1]`, whereas standard 8-bit RGB images are `uint8` in `[0, 255]`.
- Uncompressed storage scales linearly with rows, columns, channels, and bytes per channel.
- Removing one RGB primary channel yields its CMY complement (`Cyan`, `Magenta`, `Yellow`).

## References

- Gonzalez & Woods, *Digital Image Processing*, 4th ed. ([DIP.pdf](../../BOOKS/DIP.pdf)): Sec. 2.4, Sec. 6.2.
- Burger & Burge, *Digital Image Processing: An Algorithmic Introduction* ([Digital Image Processing - An Algrithmic Introduction.pdf](../../BOOKS/Digital%20Image%20Processing%20-%20An%20Algrithmic%20Introduction.pdf)): Sec. 1.4.5, Sec. 1.5.7.
