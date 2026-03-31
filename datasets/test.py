import os

label_dir = "/home/huangda508/wwj/Clutter-detection/datasets/imageSets1/val"

total = 0
empty = 0

for f in os.listdir(label_dir):
    path = os.path.join(label_dir, f)
    if os.path.isfile(path):
        with open(path, 'r') as file:
            lines = file.readlines()
            if len(lines) == 0:
                empty += 1
            else:
                total += len(lines)

print("总目标数:", total)
print("空标签文件:", empty)
img_dir = "/home/huangda508/wwj/Clutter-detection/datasets/imageSets1/val/images"
label_dir = "/home/huangda508/wwj/Clutter-detection/datasets/imageSets1/val/labels"

img_files = set([f.split('.')[0] for f in os.listdir(img_dir)])
label_files = set([f.split('.')[0] for f in os.listdir(label_dir)])

missing = img_files - label_files

print("没有标签的图片数量:", len(missing))