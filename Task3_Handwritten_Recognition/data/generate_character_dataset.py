"""
Handwritten Character Image Dataset Generator
Generates synthetic 28x28 grayscale handwritten digit images (0-9) with spatial stroke variations,
rotations, and noise for self-contained Computer Vision pipeline execution.
"""

import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

def generate_digit_stroke_image(digit: int) -> np.ndarray:
    """
    Renders a 28x28 normalized grayscale image for a given digit class (0-9)
    using synthetic geometric stroke primitives.
    """
    img = np.zeros((28, 28), dtype=np.float32)
    center_x, center_y = 14 + np.random.randint(-2, 3), 14 + np.random.randint(-2, 3)

    if digit == 0:
        # Ellipse stroke
        for t in np.linspace(0, 2*np.pi, 60):
            r_x = 8 + np.random.uniform(-0.5, 0.5)
            r_y = 10 + np.random.uniform(-0.5, 0.5)
            x = int(center_x + r_x * np.cos(t))
            y = int(center_y + r_y * np.sin(t))
            if 0 <= x < 28 and 0 <= y < 28:
                img[max(0, y-1):min(28, y+2), max(0, x-1):min(28, x+2)] = 1.0
    elif digit == 1:
        # Vertical stroke
        for y in range(4, 24):
            x = center_x + np.random.randint(-1, 2)
            if 0 <= x < 28:
                img[y, max(0, x-1):min(28, x+2)] = 1.0
    elif digit == 2:
        # Curve + Diagonal + Base
        for t in np.linspace(0, np.pi, 30):
            x = int(14 + 7 * np.cos(t))
            y = int(9 - 5 * np.sin(t))
            if 0 <= x < 28 and 0 <= y < 28:
                img[y, max(0, x-1):min(28, x+2)] = 1.0
        for i in range(12):
            x = int(21 - i)
            y = int(10 + i)
            if 0 <= x < 28 and 0 <= y < 28:
                img[y, max(0, x-1):min(28, x+2)] = 1.0
        img[22, 8:22] = 1.0
    elif digit == 3:
        # Top bar + Upper loop + Lower loop
        for t in np.linspace(-np.pi/2, np.pi/2, 30):
            x = int(14 + 6 * np.cos(t))
            y = int(9 + 4 * np.sin(t))
            if 0 <= x < 28 and 0 <= y < 28:
                img[y, max(0, x-1):min(28, x+2)] = 1.0
            y2 = int(18 + 5 * np.sin(t))
            if 0 <= x < 28 and 0 <= y2 < 28:
                img[y2, max(0, x-1):min(28, x+2)] = 1.0
    elif digit == 4:
        # L-shape + Vertical drop
        for y in range(4, 16):
            x = int(20 - 0.8 * (y - 4))
            if 0 <= x < 28:
                img[y, max(0, x-1):min(28, x+2)] = 1.0
        img[15, 6:23] = 1.0
        img[8:24, 18] = 1.0
    elif digit == 5:
        # Top bar + Spine + Bottom loop
        img[5, 8:20] = 1.0
        img[5:13, 9] = 1.0
        for t in np.linspace(-np.pi/2, np.pi/2, 30):
            x = int(14 + 6 * np.cos(t))
            y = int(18 + 5 * np.sin(t))
            if 0 <= x < 28 and 0 <= y < 28:
                img[y, max(0, x-1):min(28, x+2)] = 1.0
    elif digit == 6:
        # Full loop at bottom + Arc to top
        for t in np.linspace(0, 2*np.pi, 40):
            x = int(14 + 6 * np.cos(t))
            y = int(17 + 6 * np.sin(t))
            if 0 <= x < 28 and 0 <= y < 28:
                img[y, max(0, x-1):min(28, x+2)] = 1.0
        for y in range(5, 17):
            x = int(14 - 5 * np.sin(np.pi * (y-5)/24))
            if 0 <= x < 28:
                img[y, max(0, x-1):min(28, x+2)] = 1.0
    elif digit == 7:
        # Top bar + Diagonal drop
        img[5, 6:22] = 1.0
        for y in range(5, 24):
            x = int(21 - 0.75 * (y - 5))
            if 0 <= x < 28:
                img[y, max(0, x-1):min(28, x+2)] = 1.0
    elif digit == 8:
        # Upper & Lower Loops
        for t in np.linspace(0, 2*np.pi, 40):
            x = int(14 + 5 * np.cos(t))
            y1 = int(9 + 4 * np.sin(t))
            y2 = int(18 + 5 * np.sin(t))
            if 0 <= x < 28 and 0 <= y1 < 28:
                img[y1, max(0, x-1):min(28, x+2)] = 1.0
            if 0 <= x < 28 and 0 <= y2 < 28:
                img[y2, max(0, x-1):min(28, x+2)] = 1.0
    else:  # digit == 9
        # Upper loop + Vertical right drop
        for t in np.linspace(0, 2*np.pi, 40):
            x = int(14 + 5 * np.cos(t))
            y = int(9 + 5 * np.sin(t))
            if 0 <= x < 28 and 0 <= y < 28:
                img[y, max(0, x-1):min(28, x+2)] = 1.0
        img[9:24, 19] = 1.0

    # Add minor random stroke noise
    noise = np.random.uniform(0, 0.15, size=(28, 28))
    img = np.clip(img + noise, 0, 1.0)
    return img

def generate_handwritten_dataset(num_samples: int = 1500) -> Tuple[np.ndarray, np.ndarray]:
    """Generates synthetic 28x28 digit images and corresponding target labels."""
    np.random.seed(config.RANDOM_STATE)
    samples_per_digit = num_samples // config.NUM_CLASSES

    images = []
    labels = []

    for digit in range(config.NUM_CLASSES):
        for _ in range(samples_per_digit):
            img = generate_digit_stroke_image(digit)
            images.append(img)
            labels.append(digit)

    X_img = np.array(images, dtype=np.float32)
    y_lbl = np.array(labels, dtype=np.int64)

    # Shuffle dataset
    indices = np.arange(len(y_lbl))
    np.random.shuffle(indices)

    return X_img[indices], y_lbl[indices]

if __name__ == "__main__":
    X, y = generate_handwritten_dataset(num_samples=1500)
    np.savez_compressed(config.DATASET_PATH, images=X, labels=y)
    print(f"[DATA] Generated handwritten character dataset: {X.shape} images, {len(y)} labels saved to {config.DATASET_PATH}")
