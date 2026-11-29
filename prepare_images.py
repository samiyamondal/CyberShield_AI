
import random
import shutil
from pathlib import Path

# Your existing image folders
SOURCE = Path("datasets/images")

# Output folders required by train_image.py
DEST = Path("datasets/images")

random.seed(42)

for category in ["fake", "real"]:

    source_folder = SOURCE / category

    if not source_folder.exists():
        raise FileNotFoundError(
            f"Missing folder: {source_folder}"
        )

    images = [
        p for p in source_folder.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    if not images:
        raise ValueError(f"No images found in {source_folder}")

    random.shuffle(images)

    split = int(len(images) * 0.8)

    train_images = images[:split]
    val_images = images[split:]

    for folder, image_list in [
        ("train", train_images),
        ("val", val_images)
    ]:

        target = DEST / folder / category.upper()
        target.mkdir(parents=True, exist_ok=True)

        for image in image_list:
            shutil.copy2(image, target / image.name)

    print(f"\n{category.upper()} dataset:")
    print("Training:", len(train_images))
    print("Validation:", len(val_images))

print("\nSUCCESS! Image dataset prepared.")
