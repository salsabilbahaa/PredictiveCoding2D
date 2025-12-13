# Predictive Coding Image Compression Technique

This project implements Predictive Coding with uniform quantization for image compression and decompression. The program compresses images by predicting pixel values based on neighboring pixels, encoding the prediction error, and reconstructing the image after quantization.

## Features

- Predictive coding using JPEG-LS style prediction (top, left, top-left neighbors).
- Uniform quantization of the prediction error.
- Dequantization and image reconstruction.
- Supports both grayscale and RGB images.
- Calculates compression ratio.
- Saves the following images for analysis:
  1. Original image
  2. Predicted image
  3. Prediction error
  4. Quantized error
  5. Dequantized error
  6. Reconstructed image

## Installation
Clone this repository:
```bash
git clone https://github.com/yourusername/PredictiveCoding2D.git
cd PredictiveCoding2D
```
Install dependencies:
```bash
pip install numpy opencv-python matplotlib
```
