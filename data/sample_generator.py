"""
Sample dataset generator for PlantCare AI.
Creates realistic synthetic plant leaf images across 5 classes
for training, testing, and out-of-the-box application verification.
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from typing import Tuple, List

from config import DATA_DIR, DEFAULT_CLASSES


def create_synthetic_leaf(
    class_name: str,
    size: Tuple[int, int] = (64, 64),
    seed: int = 42
) -> Image.Image:
    """
    Generates a synthetic leaf image with class-specific visual patterns:
      - Healthy_Leaf: Smooth vibrant green canvas with delicate leaf veins.
      - Tomato_Early_Blight: Dark brown spots with concentric ring patterns and yellow halos.
      - Tomato_Late_Blight: Dark water-soaked lesions with grayish soft edges.
      - Potato_Early_Blight: Concentric target-like necrotic leaf spots.
      - Corn_Common_Rust: Cinnamon-red/brown rust-colored pustules.
    """
    np.random.seed(seed)
    w, h = size

    # Base leaf background color (Green variation)
    if class_name == "Healthy_Leaf":
        base_color = (34, 139, 34)  # Forest Green
        leaf = Image.new("RGB", size, base_color)
        draw = ImageDraw.Draw(leaf)
        # Add subtle green variations & vein lines
        for y in range(h):
            for x in range(w):
                noise = np.random.randint(-15, 15)
                r, g, b = base_color
                leaf.putpixel((x, y), (max(0, min(255, r + noise)),
                                      max(0, min(255, g + noise)),
                                      max(0, min(255, b + noise))))
        # Draw central leaf stem/vein
        draw.line([(w // 2, 0), (w // 2, h)], fill=(46, 160, 67), width=2)
        draw.line([(w // 2, h // 3), (w // 4, h // 6)], fill=(46, 160, 67), width=1)
        draw.line([(w // 2, 2 * h // 3), (3 * w // 4, h // 2)], fill=(46, 160, 67), width=1)

    elif class_name == "Tomato_Early_Blight":
        base_color = (40, 120, 40)
        leaf = Image.new("RGB", size, base_color)
        draw = ImageDraw.Draw(leaf)
        # Add yellow halos and concentric brown target spots
        for _ in range(5):
            cx, cy = np.random.randint(10, w - 10), np.random.randint(10, h - 10)
            r_halo = np.random.randint(8, 14)
            r_spot = np.random.randint(4, 7)
            # Yellow halo
            draw.ellipse([cx - r_halo, cy - r_halo, cx + r_halo, cy + r_halo], fill=(200, 180, 40))
            # Brown spot
            draw.ellipse([cx - r_spot, cy - r_spot, cx + r_spot, cy + r_spot], fill=(70, 40, 20))
            # Inner dark core (target ring)
            draw.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=(30, 15, 10))

    elif class_name == "Tomato_Late_Blight":
        base_color = (45, 115, 45)
        leaf = Image.new("RGB", size, base_color)
        draw = ImageDraw.Draw(leaf)
        # Add dark water-soaked spreading lesions
        for _ in range(3):
            cx, cy = np.random.randint(12, w - 12), np.random.randint(12, h - 12)
            rx, ry = np.random.randint(10, 18), np.random.randint(8, 15)
            draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(35, 45, 35))
            draw.ellipse([cx - rx // 2, cy - ry // 2, cx + rx // 2, cy + ry // 2], fill=(20, 25, 20))

    elif class_name == "Potato_Early_Blight":
        base_color = (50, 130, 45)
        leaf = Image.new("RGB", size, base_color)
        draw = ImageDraw.Draw(leaf)
        # Concentric dark lesions with yellow rings
        for _ in range(4):
            cx, cy = np.random.randint(12, w - 12), np.random.randint(12, h - 12)
            draw.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], fill=(180, 170, 30))  # Yellowing
            draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(75, 45, 15))       # Brown spot
            draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(110, 65, 25))      # Ring pattern

    elif class_name == "Corn_Common_Rust":
        base_color = (60, 140, 50)
        leaf = Image.new("RGB", size, base_color)
        draw = ImageDraw.Draw(leaf)
        # Cinnamon-brown reddish rust pustules
        for _ in range(12):
            cx, cy = np.random.randint(5, w - 5), np.random.randint(5, h - 5)
            rx, ry = np.random.randint(2, 4), np.random.randint(4, 7)
            draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(180, 65, 20))  # Rust brown
            draw.ellipse([cx - 1, cy - 2, cx + 1, cy + 2], fill=(210, 95, 30))

    else:
        # Generic leaf
        leaf = Image.new("RGB", size, (40, 140, 40))

    # Apply light Gaussian blur for natural leaf texture
    return leaf.filter(ImageFilter.GaussianBlur(radius=0.5))


def generate_sample_dataset(
    output_dir: str = str(DATA_DIR),
    classes: List[str] = DEFAULT_CLASSES,
    images_per_class: int = 30
) -> None:
    """Generates synthetic images and saves them into data/dataset/ directory."""
    print(f"Generating synthetic sample leaf dataset in {output_dir}...")
    os.makedirs(output_dir, exist_ok=True)

    count = 0
    for class_name in classes:
        class_folder = os.path.join(output_dir, class_name)
        os.makedirs(class_folder, exist_ok=True)

        for i in range(1, images_per_class + 1):
            seed = hash(f"{class_name}_{i}") % 100000
            img = create_synthetic_leaf(class_name=class_name, size=(64, 64), seed=seed)
            filename = f"{class_name.lower()}_{i:03d}.png"
            file_path = os.path.join(class_folder, filename)
            img.save(file_path)
            count += 1

    print(f"Dataset generation complete! Created {count} total leaf images across {len(classes)} classes.")


if __name__ == "__main__":
    generate_sample_dataset()
