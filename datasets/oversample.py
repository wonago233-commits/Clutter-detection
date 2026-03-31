import os
import shutil

# ====== 配置区域 ======
images_dir = "dataset/images/train"
labels_dir = "dataset/labels/train"

# 输出目录（可以覆盖原数据，也可以新建）
out_images_dir = "dataset_os/images/train"
out_labels_dir = "dataset_os/labels/train"

target_class = 3      # ionospheric 类别编号
repeat_times = 5        # 过采样倍数（复制几次）

# ======================

os.makedirs(out_images_dir, exist_ok=True)
os.makedirs(out_labels_dir, exist_ok=True)

# 支持的图片格式
img_exts = [".jpg", ".png", ".jpeg"]

def find_image_file(base_name):
    for ext in img_exts:
        path = os.path.join(images_dir, base_name + ext)
        if os.path.exists(path):
            return path, ext
    return None, None

count_total = 0
count_oversampled = 0

for label_file in os.listdir(labels_dir):
    if not label_file.endswith(".txt"):
        continue

    label_path = os.path.join(labels_dir, label_file)
    base_name = os.path.splitext(label_file)[0]

    # 检查是否包含 target_class
    has_target = False
    with open(label_path, "r") as f:
        for line in f:
            cls = int(line.strip().split()[0])
            if cls == target_class:
                has_target = True
                break

    # 找对应图片
    img_path, ext = find_image_file(base_name)
    if img_path is None:
        continue

    # ====== 先复制原始文件 ======
    shutil.copy(img_path, os.path.join(out_images_dir, base_name + ext))
    shutil.copy(label_path, os.path.join(out_labels_dir, label_file))
    count_total += 1

    # ====== 如果包含目标类别 → 过采样 ======
    if has_target:
        for i in range(repeat_times):
            new_name = f"{base_name}_os{i}"

            shutil.copy(
                img_path,
                os.path.join(out_images_dir, new_name + ext)
            )
            shutil.copy(
                label_path,
                os.path.join(out_labels_dir, new_name + ".txt")
            )

        count_oversampled += 1

print(f"总文件数: {count_total}")
print(f"包含类别{target_class}的文件数: {count_oversampled}")
print("过采样完成！")