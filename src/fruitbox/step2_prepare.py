import random
from pathlib import Path
from PIL import Image, ImageOps

RAW_DIR = Path("raw/Original Image")   # where the 16 Fresh/Rotten folders are
OUT_DIR = Path("dataset")              # where the sorted dataset will go
VAL_RATIO = 0.2                        # 20% of images go to validation
MAX_SIZE = 320                         # shrink images so the longest side is 320 px
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

random.seed(42)  # same split every time you run it


def folder_to_label(name):
    """'RottenGuava' -> 'guava_rotten', 'FreshApple' -> 'apple_fresh'"""
    for state in ("Fresh", "Rotten"):
        if name.startswith(state):
            fruit = name[len(state):].strip(" _-").lower()
            return f"{fruit}_{state.lower()}"
    return None  # folder doesn't match the pattern -> skip it


def save_small(src, dst):
    """Open an image, fix its rotation, shrink it, save as JPG."""
    img = Image.open(src)
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((MAX_SIZE, MAX_SIZE))
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst, "JPEG", quality=90)


total = 0
for folder in sorted(RAW_DIR.iterdir()):
    if not folder.is_dir():
        continue
    label = folder_to_label(folder.name)
    if label is None:
        print(f"Skipping unknown folder: {folder.name}")
        continue

    # find every image inside this folder (including sub-folders)
    images = [p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_TYPES]
    random.shuffle(images)
    n_val = int(len(images) * VAL_RATIO)

    for i, img_path in enumerate(images):
        split = "val" if i < n_val else "train"
        dst = OUT_DIR / split / label / f"{label}_{i:04d}.jpg"
        try:
            save_small(img_path, dst)
        except Exception as e:
            print(f"  Could not read {img_path.name}: {e}")

    total += len(images)
    print(f"{label:22s} {len(images) - n_val:4d} train   {n_val:4d} val")

print(f"\nDone! {total} images saved into '{OUT_DIR}/'")