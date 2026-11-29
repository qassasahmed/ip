# Lab 6: Image Segmentation with OpenCV

Image Processing  
Dr. Amr Amin  
Ahmed Alqassas  
Autumn 2026-27  

## You will learn

- What image segmentation and binary/multi-label masks represent.
- How global simple thresholding (`BINARY`, `BINARY_INV`, `TRUNC`, `TOZERO`, `TOZERO_INV`) works in OpenCV.
- How adaptive thresholding handles uneven lighting and how Otsu's method picks an automatic global threshold.
- How Canny edge detection extracts object boundaries for segmentation.

## Setup

```bash
pip install scikit-image matplotlib numpy opencv-python
```

## Segmentation and masks

Image segmentation partitions a digital image into multiple segments (regions or objects) to simplify analysis by separating meaningful components ([Source: GeeksforGeeks](https://www.geeksforgeeks.org/explain-image-segmentation-techniques-and-applications/)).

The output of segmentation is often referred to as a **mask**:
- A mask is typically a binary or multi-label image where each pixel represents a specific segment or class.
- In binary segmentation, one value (e.g., `1` or white) represents the foreground/object and the other (`0` or black) represents the background.
- In multi-class segmentation, the mask uses multiple values (`0`, `1`, `2`, ...) to represent different categories.

> [!NOTE]
> The mask serves as a template or overlay that highlights the regions of interest in the original image.

## Simple thresholding

Thresholding converts grayscale images into binary or clipped images by comparing each pixel against a global threshold (Gonzalez & Woods, Sec. 10.3; [Thresholding in OpenCV](https://docs.opencv.org/4.x/db/d8e/tutorial_threshold.html)).

### Five thresholding types

- **0 — Binary (`THRESH_BINARY`)**:

$$
dst =
\begin{cases}
\text{max} & \text{if } src > thresh \\
0 & \text{otherwise}
\end{cases}
$$

- **1 — Binary Inverted (`THRESH_BINARY_INV`)**:

$$
dst =
\begin{cases}
0 & \text{if } src > thresh \\
\text{max} & \text{otherwise}
\end{cases}
$$

- **2 — Threshold Truncated (`THRESH_TRUNC`)**:

$$
dst =
\begin{cases}
thresh & \text{if } src > thresh \\
src & \text{otherwise}
\end{cases}
$$

- **3 — Threshold to Zero (`THRESH_TOZERO`)**:

$$
dst =
\begin{cases}
src & \text{if } src > thresh \\
0 & \text{otherwise}
\end{cases}
$$

- **4 — Threshold to Zero Inverted (`THRESH_TOZERO_INV`)**:

$$
dst =
\begin{cases}
0 & \text{if } src > thresh \\
src & \text{otherwise}
\end{cases}
$$

> [!NOTE]
> The examples below require [lena.png](lena.png) in the same folder.

```python
import cv2 

thrshld = 127

# Load a grayscale image
img = cv2.imread('lena.png', 0)                    # 0: Grayscale image

_, thresh_binary = cv2.threshold(img,              # Src image
                                thrshld,           # Threshold value
                                255,               # Max value
                                0)                 # Threshold type: Binary

_, thresh_binary_inverted = cv2.threshold(img,     # Src image
                                thrshld,           # Threshold value
                                255,               # Max value
                                1)                 # Threshold type: Binary Inverted

_, thresh_truncated = cv2.threshold(img,           # Src image
                                thrshld,           # Threshold value
                                255,               # Max value
                                2)                 # Threshold type: Truncated

_, thresh_to_zero = cv2.threshold(img,             # Src image
                                thrshld,           # Threshold value
                                255,               # Max value
                                3)                 # Threshold type: to zero

_, thresh_to_zero_inverted = cv2.threshold(img,    # Src image
                                thrshld,           # Threshold value
                                255,               # Max value
                                4)                 # Threshold type: to zero inverted
```

```python
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8})

images = {'Original': img,
          'Binary': thresh_binary,
          'Binary Inverted': thresh_binary_inverted,
          'Truncated': thresh_truncated,
          'To Zero': thresh_to_zero,
          'To Zero Inverted': thresh_to_zero_inverted}

fig, ax = plt.subplots(2, len(images), figsize=(15, 5))
ax=ax.ravel()

for i, (title, image) in enumerate(images.items()):  # Use enumerate and unpack items
    ax[i].imshow(image, cmap='gray')
    ax[i].set_title(title)
    ax[i].axis('off')
    ax[i+6].plot(image.ravel()[0:100],color='blue', label='Intensity')
    ax[i+6].axhline(thrshld, color='orange', label='Threshold', linestyle='--')
    ax[i+6].set_ylim([-50, 400])
    ax[i+6].legend()
```

![Original Lena image and all five OpenCV thresholding outputs with 100-pixel intensity profiles](figs/simple-thresholding.png)

## Pros and limits

Thresholding struggles when foreground and background share similar intensities or when the image has uneven lighting, complex textures, or overlapping objects. In those cases, region-based segmentation, clustering (e.g., k-means), edge detection, or deep learning (e.g., U-Net) is often needed.

| Aspect | Advantages | Limitations |
| --- | --- | --- |
| Simplicity | Easy to use and fast. | Fails with uneven lighting. |
| Performance | Works well for clear, simple images. | Struggles with noisy or complex images. |
| Accuracy | Good for high-contrast images. | Poor with similar foreground/background. |
| Adaptability | Adaptive methods handle some variation. | Needs careful tuning of parameters. |
| Output Quality | Clear results in ideal conditions. | Can give rough edges in noisy images. |

### Use cases where thresholding performs well

1. **Document Processing**: Converts scanned documents into binary for OCR (e.g., handwritten or printed text).
2. **Barcodes and QR Code Detection**: Simplifies patterns for easier decoding (e.g., extracting barcodes from product images).
3. **License Plate Recognition**: Extracts text regions from plates under good lighting (e.g., binarizing license plate characters).
4. **Signature and Logo Extraction**: Isolates signatures or logos for verification (e.g., extracting a logo from a document).

## Adaptive thresholding

Adaptive thresholding calculates a local threshold for each pixel's neighbourhood instead of using one global value (Gonzalez & Woods, Sec. 10.3; Burger & Burge, Sec. 9.2).

> [!NOTE]
> Adaptive thresholding uses a threshold per neighbourhood, so it handles uneven lighting across an image.

```python
thresh_adaptive = cv2.adaptiveThreshold(img,
                                        255,
                                        cv2.ADAPTIVE_THRESH_MEAN_C,
                                        cv2.THRESH_BINARY,
                                        11,
                                        2)

plt.imshow(thresh_adaptive, cmap='gray')
plt.title('Adaptive Thresholding')
plt.show()
```

![Lena image segmented with mean adaptive thresholding](figs/adaptive-thresholding.png)

## Otsu's binarization

Otsu's method automatically selects the global threshold that maximizes between-class variance (or minimizes within-class variance) from the image histogram (Gonzalez & Woods, Sec. 10.3; Burger & Burge, Ch. 9, Sec. 9.1.4).

```python
_, thresh_otsu = cv2.threshold(img,
                               0,
                               255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)


plt.imshow(thresh_otsu, cmap='gray')
plt.title("Otsu's Binarization")
plt.show()
```

![Lena image segmented using Otsu's automatic thresholding](figs/otsu-thresholding.png)

## Canny edge detection

The Canny Edge Detector is a multi-stage algorithm for finding object boundaries (Gonzalez & Woods, Sec. 10.2; [Canny Edge Detection in OpenCV](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html)). See [canny.md](canny.md) for the step-by-step algorithm walkthrough.

```python
edges = cv2.Canny(img, 100, 200)

plt.imshow(edges, cmap='gray')
plt.title('Canny Edge Detection')
plt.show()
```

![Canny edge map of the Lena image](figs/canny-edges.png)

## Assignment

Practice global thresholding, Otsu's binarization, Gaussian adaptive thresholding, and Canny edge detection on `coins.png` in [assignment.md](assignment.md).

## Key takeaways

- Binary and multi-label masks represent foreground/background or multi-class regions produced by segmentation.
- OpenCV provides five simple thresholding modes (`BINARY`, `BINARY_INV`, `TRUNC`, `TOZERO`, `TOZERO_INV`) controlled by a single global threshold.
- Adaptive thresholding computes per-neighbourhood thresholds to handle uneven illumination.
- Otsu's binarization automatically picks an optimal global threshold from the intensity histogram, while Canny detects clean edges via gradient filtering, non-maximum suppression, and hysteresis.

## References

- Gonzalez & Woods, *Digital Image Processing*, 4th ed. ([DIP.pdf](../../BOOKS/DIP.pdf)): Sec. 10.2, Sec. 10.3.
- Burger & Burge, *Digital Image Processing: An Algorithmic Introduction* ([Digital Image Processing - An Algrithmic Introduction.pdf](../../BOOKS/Digital%20Image%20Processing%20-%20An%20Algrithmic%20Introduction.pdf)): Sec. 5.5, Ch. 9 (Automatic Thresholding).
- [Thresholding in OpenCV](https://docs.opencv.org/4.x/db/d8e/tutorial_threshold.html)
- [Canny Edge Detection in OpenCV](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html)
- [Image Segmentation (GeeksforGeeks)](https://www.geeksforgeeks.org/explain-image-segmentation-techniques-and-applications/)
