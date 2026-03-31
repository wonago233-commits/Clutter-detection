import os

# 改成你的原始数据路径
img_dir = "/home/huangda508/wwj/Clutter-detection/datasets/images"
label_dir = "/home/huangda508/wwj/Clutter-detection/datasets/labels3"

# 常见图片后缀
img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def is_yolo_label_line_valid(line, line_num, file_path):
    parts = line.strip().split()
    if len(parts) != 5:
        return False, f"第{line_num}行不是5列: {line.strip()}"

    try:
        cls = int(float(parts[0]))
        x, y, w, h = map(float, parts[1:])
    except ValueError:
        return False, f"第{line_num}行包含非数字内容: {line.strip()}"

    if cls < 0:
        return False, f"第{line_num}行类别ID小于0: {line.strip()}"

    for name, v in zip(["x", "y", "w", "h"], [x, y, w, h]):
        if not (0 <= v <= 1):
            return False, f"第{line_num}行{name}不在[0,1]范围: {line.strip()}"

    return True, ""

def main():
    if not os.path.isdir(img_dir):
        print(f"图片目录不存在: {img_dir}")
        return
    if not os.path.isdir(label_dir):
        print(f"标签目录不存在: {label_dir}")
        return

    img_files = []
    for f in os.listdir(img_dir):
        full_path = os.path.join(img_dir, f)
        if os.path.isfile(full_path):
            ext = os.path.splitext(f)[1].lower()
            if ext in img_exts:
                img_files.append(f)

    label_files = []
    for f in os.listdir(label_dir):
        full_path = os.path.join(label_dir, f)
        if os.path.isfile(full_path) and f.lower().endswith(".txt"):
            label_files.append(f)

    img_map = {}
    for f in img_files:
        base = os.path.splitext(f)[0]
        img_map.setdefault(base, []).append(f)

    label_map = {}
    for f in label_files:
        base = os.path.splitext(f)[0]
        label_map.setdefault(base, []).append(f)

    img_bases = set(img_map.keys())
    label_bases = set(label_map.keys())

    missing_labels = sorted(img_bases - label_bases)
    missing_images = sorted(label_bases - img_bases)
    matched = sorted(img_bases & label_bases)

    print("===== 基本统计 =====")
    print(f"图片文件数: {len(img_files)}")
    print(f"标签文件数: {len(label_files)}")
    print(f"图片basename数: {len(img_bases)}")
    print(f"标签basename数: {len(label_bases)}")
    print(f"成功匹配数: {len(matched)}")
    print(f"缺少标签的图片数: {len(missing_labels)}")
    print(f"缺少图片的标签数: {len(missing_images)}")

    # 检查重名问题
    duplicate_imgs = {k: v for k, v in img_map.items() if len(v) > 1}
    duplicate_labels = {k: v for k, v in label_map.items() if len(v) > 1}

    print("\n===== 重名检查 =====")
    print(f"重名图片basename数: {len(duplicate_imgs)}")
    print(f"重名标签basename数: {len(duplicate_labels)}")

    if duplicate_imgs:
        print("图片重名示例:")
        for k, v in list(duplicate_imgs.items())[:10]:
            print(f"  {k} -> {v}")

    if duplicate_labels:
        print("标签重名示例:")
        for k, v in list(duplicate_labels.items())[:10]:
            print(f"  {k} -> {v}")

    print("\n===== 缺失对应关系示例 =====")
    if missing_labels:
        print("前20个没有对应标签的图片:")
        for x in missing_labels[:20]:
            print(" ", x)
    else:
        print("所有图片都有同名标签")

    if missing_images:
        print("前20个没有对应图片的标签:")
        for x in missing_images[:20]:
            print(" ", x)
    else:
        print("所有标签都有同名图片")

    # 检查匹配到的标签内容
    total_instances = 0
    empty_labels = []
    invalid_labels = []

    for base in matched:
        label_name = label_map[base][0]
        label_path = os.path.join(label_dir, label_name)

        try:
            with open(label_path, "r", encoding="utf-8") as f:
                lines = [line.strip() for line in f.readlines() if line.strip()]
        except Exception as e:
            invalid_labels.append((label_name, f"读取失败: {e}"))
            continue

        if len(lines) == 0:
            empty_labels.append(label_name)
            continue

        total_instances += len(lines)

        for i, line in enumerate(lines, start=1):
            ok, msg = is_yolo_label_line_valid(line, i, label_name)
            if not ok:
                invalid_labels.append((label_name, msg))
                break

    print("\n===== 标签内容检查（仅检查成功匹配的标签） =====")
    print(f"匹配标签中的总目标数: {total_instances}")
    print(f"空标签文件数: {len(empty_labels)}")
    print(f"格式异常标签文件数: {len(invalid_labels)}")

    if empty_labels:
        print("前20个空标签文件:")
        for x in empty_labels[:20]:
            print(" ", x)

    if invalid_labels:
        print("前20个格式异常标签:")
        for name, reason in invalid_labels[:20]:
            print(f"  {name} -> {reason}")

if __name__ == "__main__":
    main()