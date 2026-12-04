import os
import numpy as np

OUTPUT_DIR = "dataset"
NUM_IMAGES = 200
WIDTH = 256
HEIGHT = 256

os.makedirs(OUTPUT_DIR, exist_ok=True)
rng = np.random.default_rng(42)

for i in range(NUM_IMAGES):
    image = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    image[:] = rng.integers(20, 100)

    for y in range(HEIGHT):
        for x in range(WIDTH):
            if (x + y + i) % 45 < 3:
                image[y, x] = 220

    noise = rng.integers(0, 30, size=(HEIGHT, WIDTH), dtype=np.uint8)
    image = np.clip(
        image.astype(np.int16) + noise.astype(np.int16),
        0, 255
    ).astype(np.uint8)

    filename = os.path.join(OUTPUT_DIR, f"image_{i:03d}.pgm")
    with open(filename, "wb") as f:
        f.write(f"P5\n{WIDTH} {HEIGHT}\n255\n".encode())
        f.write(image.tobytes())

print(f"SUCCESS: {NUM_IMAGES} images generated!")
