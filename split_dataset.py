import os
import shutil
import random

source = "dataset"
train_dir = "train"
val_dir = "val"
test_dir = "test"

split_ratio = (0.7, 0.15, 0.15)

classes = os.listdir(source)

for folder in [train_dir, val_dir, test_dir]:
    os.makedirs(folder, exist_ok=True)

for class_name in classes:
    class_path = os.path.join(source, class_name)

    if not os.path.isdir(class_path):
        continue

    images = os.listdir(class_path)
    random.shuffle(images)

    total = len(images)
    train_count = int(total * split_ratio[0])
    val_count = int(total * split_ratio[1])

    train_images = images[:train_count]
    val_images = images[train_count:train_count + val_count]
    test_images = images[train_count + val_count:]

    for folder_name, image_list in zip(
        [train_dir, val_dir, test_dir],
        [train_images, val_images, test_images]
    ):
        class_folder = os.path.join(folder_name, class_name)
        os.makedirs(class_folder, exist_ok=True)

        for image in image_list:
            src = os.path.join(class_path, image)
            dst = os.path.join(class_folder, image)
            shutil.copy(src, dst)

print("Dataset split completed successfully!")
