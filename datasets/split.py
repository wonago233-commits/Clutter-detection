import os
import shutil
import random

random.seed(0)

def split_data(img_path, label_path, new_file_path, train_rate, val_rate, test_rate):
    assert abs(train_rate + val_rate + test_rate - 1.0) < 1e-6, "train/val/test 比例之和必须为 1"

    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    pairs = []

    # 按图片名去找同名标签
    for image in os.listdir(img_path):
        image_full = os.path.join(img_path, image)

        if not os.path.isfile(image_full):
            continue

        base, ext = os.path.splitext(image)
        if ext.lower() not in img_exts:
            continue

        label = base + ".txt"
        label_full = os.path.join(label_path, label)

        if os.path.isfile(label_full):
            pairs.append((image, label))
        else:
            print(f"缺少对应标签: {image}")

    total = len(pairs)
    print(f"成功配对数量: {total}")

    random.shuffle(pairs)

    train_end = int(train_rate * total)
    val_end = int((train_rate + val_rate) * total)

    train_pairs = pairs[:train_end]
    val_pairs = pairs[train_end:val_end]
    test_pairs = pairs[val_end:]

    for split_name, split_pairs in [
        ("train", train_pairs),
        ("val", val_pairs),
        ("test", test_pairs)
    ]:
        image_out_dir = os.path.join(new_file_path, split_name, "images")
        label_out_dir = os.path.join(new_file_path, split_name, "labels")

        os.makedirs(image_out_dir, exist_ok=True)
        os.makedirs(label_out_dir, exist_ok=True)

        for image, label in split_pairs:
            shutil.copy(os.path.join(img_path, image), os.path.join(image_out_dir, image))
            shutil.copy(os.path.join(label_path, label), os.path.join(label_out_dir, label))

    print(f"train: {len(train_pairs)}")
    print(f"val:   {len(val_pairs)}")
    print(f"test:  {len(test_pairs)}")

if __name__ == '__main__':
    file_path = "/home/huangda508/wwj/Clutter-detection/datasets/images"
    xml_path = "/home/huangda508/wwj/Clutter-detection/datasets/labels4"
    new_file_path = "/home/huangda508/wwj/Clutter-detection/datasets/imageSets1"
    split_data(file_path,xml_path, new_file_path, train_rate=0.7, val_rate=0.1, test_rate=0.2)