import cv2
import numpy as np
import os

def predictor(image):
    # if the image has 2 channels (grayscale)
    if len(image.shape) == 2:
        row, col = image.shape
        channel = 1
        img = image.reshape(row, col, 1)
    else:  # RGB image
        row, col, channel = image.shape
        img = image

    predicted = np.zeros((row, col, channel), dtype=np.float64)
    predicted[0, :, :] = img[0, :, :]
    predicted[:, 0, :] = img[:, 0, :]

    # predict each pixel value
    for ch in range(channel):
        for r in range(1, row):
            for c in range(1, col):
                x = img[r, c - 1, ch]  # left
                y = img[r - 1, c - 1, ch]  # top left
                z = img[r - 1, c, ch]  # top

                if y <= min(x, z):
                    P1 = max(x, z)
                elif y > max(x, z):
                    P1 = min(x, z)
                else:
                    P1 = x + z - y

                predicted[r, c, ch] = P1

    if channel == 1:
        return predicted.reshape(row, col)
    return predicted

def compress():
    return

def decompress():
    return