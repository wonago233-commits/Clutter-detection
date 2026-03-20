import os

root = r"/home/huangda508/wwj/Clutter-detection/datasets/imageSets"   # 数据集根目录

folders = ["train", "val", "test"]

for folder in folders:
    label_dir = os.path.join(root, folder, "labels")

    if not os.path.exists(label_dir):
        continue

    for file in os.listdir(label_dir):
        if file.endswith(".txt"):
            path = os.path.join(label_dir, file)

            new_lines = []
            with open(path, "r") as f:
                for line in f:
                    parts = line.strip().split()

                    if len(parts) >= 6:
                        del parts[5]   

                    new_lines.append(" ".join(parts))

            with open(path, "w") as f:
                for l in new_lines:
                    f.write(l + "\n")

print("Finished")