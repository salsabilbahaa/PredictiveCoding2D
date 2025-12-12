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


def build_quantizer(min_val, max_val, bits=2):
    """
     build uniform quantizer table parameters
     (number of levels, delta, ranges, reconstruction values, binary codes)
    """

    levels = 2 ** bits  # number of quantization levels 2^bits
    delta = (max_val - min_val) / levels  # size of each level

    ranges = []
    reconstruction_values = []  # Q^-1
    binary_codes = []  # Q

    # construct the ranges of each level
    for i in range(levels):
        low = min_val + i * delta
        high = low + delta

        ranges.append((low, high))
        reconstruction_values.append((low + high) / 2)  # midpoint
        binary_codes.append(format(i, f"0{bits}b"))  # binary string

    return levels, delta, ranges, reconstruction_values, binary_codes


def quantize_error(error_img, min_val, max_val, bits=2):
    """
    Quantizes the error image into integer level indices.
    """
    levels = 2 ** bits
    delta = (max_val - min_val) / levels

    # Compute indices: (e-min) / delta
    q = np.floor((error_img - min_val) / delta).astype(int)

    # Clamp to valid range
    q = np.clip(q, 0, levels - 1)

    return q

def compress():
    print("=" * 50)

    imgPath = input("Enter image path: ").strip()

    # Load image
    imag_BGR = cv2.imread(imgPath)
    if imag_BGR is None:
        print("Error: Image could not be loaded!")
        return

    originalImg = cv2.cvtColor(imag_BGR, cv2.COLOR_BGR2RGB)

    is_RGB = len(originalImg.shape) == 3
    print("RGB image loaded." if is_RGB else "Grayscale image loaded.")

    print(f"Image shape: {originalImg.shape}")

    # Ask for number of bits
    bits_input = input("Enter number of quantization bits (default = 2): ")
    bits = int(bits_input) if bits_input.strip() != "" else 2

    # convert the image to float values
    img_f = originalImg.astype(np.float64)
    # Prediction of each pixel according to neighbours
    predicted = predictor(img_f)
    error = img_f - predicted

    # min and max error
    min_e = np.min(error)
    max_e = np.max(error)

    print(f"\nError value range = [{min_e:.2f}, {max_e:.2f}]")

    # Build quantizer
    levels, delta, ranges, reconstruction_values, binary_codes = build_quantizer(min_e, max_e, bits)

    print("\nQuantization Table:")
    print("Code | Range (low, high) -> Reconstructed Value")
    for b, (lo, hi), rv in zip(binary_codes, ranges, reconstruction_values):
        print(f"{b} | ({lo:.2f}, {hi:.2f}) -> {rv:.2f}")

    # Quantize error
    q_error = quantize_error(error, min_e, max_e, bits)

    # Save files
    os.makedirs("Compressed_Data", exist_ok=True)
    np.save("Compressed_Data/original_img.npy", originalImg)
    np.save("Compressed_Data/predicted.npy", predicted)
    np.save("Compressed_Data/error.npy", error)
    np.save("Compressed_Data/q_error.npy", q_error)

    # save metadata
    with open("Compressed_Data/metadata.txt", "w") as g:
        g.write(f"{is_RGB}\n")
        g.write(f"{originalImg.shape}\n")
        g.write(f"{min_e}\n")
        g.write(f"{max_e}\n")
        g.write(f"{bits}\n")

    print("\nSaved to Compressed_Data/:")
    print("  original_img.npy")
    print("  predicted.npy")
    print("  error.npy")
    print("  q_error.npy")
    print("  metadata.txt")

    # Compression Ratio
    H, W = originalImg.shape[:2]
    C = 3 if is_RGB else 1

    original_bits = H * W * C * 8
    compressed_bits = H * W * C * bits
    CR = original_bits / compressed_bits

    print(f"\nCompression Ratio = {CR:.3f}:1")

def decompress():

    # Load Required Data
    try:
        originalImg = np.load("Compressed_Data/original_img.npy")
        predicted = np.load("Compressed_Data/predicted.npy")
        error = np.load("Compressed_Data/error.npy")
        q_error = np.load("Compressed_Data/q_error.npy")
    except:
        print("Error: Compression data not found. Run compression first.")
        return

    with open("Compressed_Data/metadata.txt", "r") as f:
        lines = f.readlines()

    is_RGB = lines[0].strip() == "True"
    shape = eval(lines[1].strip())
    min_e = float(lines[2].strip())
    max_e = float(lines[3].strip())
    bits = int(lines[4].strip())

    # Dequantization
    levels = 2 ** bits
    delta = (max_e - min_e) / levels

    # Dequantizes integer indices back to real value error.
    deq_error = min_e + (q_error + 0.5) * delta

    # Reconstruct Image
    reconstructed = predicted + deq_error
    reconstructed = np.clip(reconstructed, 0, 255).astype(np.uint8)

    # Save all 6 images
    os.makedirs("Decompressed_Output", exist_ok=True)

    # 1. Original
    cv2.imwrite("Decompressed_Output/1_original.png",
                cv2.cvtColor(originalImg.astype(np.uint8), cv2.COLOR_RGB2BGR)
                if is_RGB else originalImg.astype(np.uint8))

    # 2. Predicted
    cv2.imwrite("Decompressed_Output/2_predicted.png",
                cv2.cvtColor(predicted.astype(np.uint8), cv2.COLOR_RGB2BGR)
                if is_RGB else predicted.astype(np.uint8))

    # 3. Error image (normalize to 0–255)
    err_norm = cv2.normalize(error, None, 0, 255, cv2.NORM_MINMAX)
    cv2.imwrite("Decompressed_Output/3_error.png",
                cv2.cvtColor(err_norm.astype(np.uint8), cv2.COLOR_RGB2BGR)
                if is_RGB else err_norm.astype(np.uint8))

    # 4. Quantized error (indices) – normalize for visibility
    q_norm = cv2.normalize(q_error.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX)
    cv2.imwrite("Decompressed_Output/4_quantized_error.png", q_norm.astype(np.uint8))

    # 5. De-quantized error (normalize)
    deq_norm = cv2.normalize(deq_error, None, 0, 255, cv2.NORM_MINMAX)
    cv2.imwrite("Decompressed_Output/5_dequantized_error.png", deq_norm.astype(np.uint8))

    # 6. Reconstructed Image
    cv2.imwrite("Decompressed_Output/6_reconstructed.png",
                cv2.cvtColor(reconstructed, cv2.COLOR_RGB2BGR)
                if is_RGB else reconstructed)

    print("\nAll images saved in the 'Decompressed_Output' folder.")