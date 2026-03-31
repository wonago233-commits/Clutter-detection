import os
import shutil

# ========= 可修改参数 =========
image_dir = r"/home/huangda508/wwj/Clutter-detection/datasets/imageSets1_resample2/train/images"   # 训练图片目录
label_dir = r"/home/huangda508/wwj/Clutter-detection/datasets/imageSets1_resample2/train/labels"   # 训练标签目录

target_classes = {3}                   # 要扩充的类别，可写多个，如 {2, 3}
copy_times = 4                         # 每个命中的样本额外复制几次

# 支持的图片后缀
image_exts = [".jpg", ".jpeg", ".png", ".bmp"]

# 是否只扩充“纯目标类图片”
# False: 只要图片里包含 target_classes 中任意类别，就复制
# True : 只有当图片中的所有目标都属于 target_classes 时才复制
pure_target_only = False
# =============================


def find_image_file(image_dir, base_name, exts):
    """根据基础文件名查找对应图片文件"""
    for ext in exts:
        img_path = os.path.join(image_dir, base_name + ext)
        if os.path.exists(img_path):
            return img_path
    return None


def read_label_classes(label_path):
    """读取一个 YOLO 标签文件中出现的所有类别ID"""
    classes = []
    with open(label_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            # 非法行，跳过
            continue
        try:
            cls_id = int(parts[0])
            classes.append(cls_id)
        except ValueError:
            continue
    return classes


def main():
    if not os.path.isdir(image_dir):
        print(f"图片目录不存在: {image_dir}")
        return

    if not os.path.isdir(label_dir):
        print(f"标签目录不存在: {label_dir}")
        return

    label_files = [f for f in os.listdir(label_dir) if f.endswith(".txt")]
    if not label_files:
        print("未找到任何标签文件")
        return

    matched_count = 0
    copied_count = 0
    missing_image_count = 0

    for label_file in label_files:
        label_path = os.path.join(label_dir, label_file)
        base_name = os.path.splitext(label_file)[0]

        classes_in_file = read_label_classes(label_path)
        if not classes_in_file:
            continue

        class_set = set(classes_in_file)

        # 判断是否命中目标类别
        if pure_target_only:
            matched = class_set.issubset(target_classes)
        else:
            matched = len(class_set & target_classes) > 0

        if not matched:
            continue

        img_path = find_image_file(image_dir, base_name, image_exts)
        if img_path is None:
            print(f"未找到对应图片: {base_name}")
            missing_image_count += 1
            continue

        matched_count += 1
        img_ext = os.path.splitext(img_path)[1]

        for i in range(1, copy_times + 1):
            new_base = f"{base_name}_os{i}"
            new_img_path = os.path.join(image_dir, new_base + img_ext)
            new_label_path = os.path.join(label_dir, new_base + ".txt")

            # 防止重名覆盖
            suffix_id = 1
            while os.path.exists(new_img_path) or os.path.exists(new_label_path):
                new_base = f"{base_name}_os{i}_{suffix_id}"
                new_img_path = os.path.join(image_dir, new_base + img_ext)
                new_label_path = os.path.join(label_dir, new_base + ".txt")
                suffix_id += 1

            shutil.copy2(img_path, new_img_path)
            shutil.copy2(label_path, new_label_path)
            copied_count += 1

    print("处理完成")
    print(f"命中样本数: {matched_count}")
    print(f"新增复制样本数: {copied_count}")
    print(f"缺失图片数: {missing_image_count}")


if __name__ == "__main__":
    main()