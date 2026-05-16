"""Signature image preprocessing — used by training, validation, and inference."""
import glob
import cv2
import numpy as np

OUT_H, OUT_W = 150, 220  # height × width


def preprocess(image_path):
    """Load and clean a signature image. Returns a (150, 220) float32 array in [0, 1]."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # Otsu binarization, inverted: signature = white (255), background = black (0)
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Crop to ink-only bounding box so the signature fills the frame
    coords = cv2.findNonZero(binary)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        binary = binary[y:y + h, x:x + w]

    # Resize to fixed shape — cv2 takes (width, height)
    resized = cv2.resize(binary, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)

    return (resized.astype(np.float32) / 255.0)


if __name__ == "__main__":
    samples = glob.glob("data/department/full_org/*.png")
    if not samples:
        raise SystemExit("No samples found under data/department/full_org/")
    out = preprocess(samples[0])
    print(f"file:  {samples[0]}")
    print(f"shape: {out.shape}")
    print(f"dtype: {out.dtype}")
    print(f"range: {out.min():.4f} to {out.max():.4f}")
