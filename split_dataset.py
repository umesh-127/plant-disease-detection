import os
import shutil
import random

# ✅ Path to your main dataset folder
dataset_dir = "dataset/PlantVillage"

# ✅ Paths for train and validation folders
train_dir = os.path.join(dataset_dir, "train")
val_dir = os.path.join(dataset_dir, "val")

# ✅ Train/Validation split ratio
split_ratio = 0.8  # 80% training, 20% validation

# ✅ Create directories if not exist
os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

# ✅ Loop through each class folder
for class_name in os.listdir(dataset_dir):
    class_path = os.path.join(dataset_dir, class_name)
    # Skip if not a folder or is train/val
    if not os.path.isdir(class_path) or class_name in ["train", "val"]:
        continue

    images = [
        img for img in os.listdir(class_path)
        if img.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    random.shuffle(images)

    split_point = int(len(images) * split_ratio)
    train_images = images[:split_point]
    val_images = images[split_point:]

    # Create class folders in train/val
    os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
    os.makedirs(os.path.join(val_dir, class_name), exist_ok=True)

    # Copy images
    for img in train_images:
        src = os.path.join(class_path, img)
        dst = os.path.join(train_dir, class_name, img)
        shutil.copy2(src, dst)

    for img in val_images:
        src = os.path.join(class_path, img)
        dst = os.path.join(val_dir, class_name, img)
        shutil.copy2(src, dst)

    print(f"✅ Split done for: {class_name} — Train: {len(train_images)}, Val: {len(val_images)}")

print("\n🎉 Dataset successfully split into 'train' and 'val' folders!")
