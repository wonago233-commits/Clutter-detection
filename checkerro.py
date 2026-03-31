import os
import cv2

img_dir = "datasets/imageSets1_resample/val/images"
gt_dir = "datasets/imageSets1_resample/val/labels"
pred_dir = "runs/detect/val_result/labels"
save_dir = "vis_error"

os.makedirs(save_dir, exist_ok=True)

def load_labels(path):
    boxes = []
    if not os.path.exists(path):
        return boxes
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls, x, y, w, h = map(float, parts[:5])
            boxes.append([int(cls), x, y, w, h])
    return boxes

def yolo2xyxy(box, img_w, img_h):
    cls, x, y, bw, bh = box
    x1 = int((x - bw / 2) * img_w)
    y1 = int((y - bh / 2) * img_h)
    x2 = int((x + bw / 2) * img_w)
    y2 = int((y + bh / 2) * img_h)
    return cls, x1, y1, x2, y2

for img_name in os.listdir(img_dir):
    img_path = os.path.join(img_dir, img_name)
    img = cv2.imread(img_path)
    if img is None:
        continue

    h, w = img.shape[:2]
    txt_name = os.path.splitext(img_name)[0] + ".txt"

    gt_path = os.path.join(gt_dir, txt_name)
    pred_path = os.path.join(pred_dir, txt_name)

    gt_boxes = load_labels(gt_path)
    pred_boxes = load_labels(pred_path)

    # ===== 关键：只保留“错误样本” =====
    # 条件1：数量不一样（漏检/误检）
    if len(gt_boxes) != len(pred_boxes):
        is_error = True
    else:
        # 条件2：类别不同（简单判断）
        gt_cls = sorted([b[0] for b in gt_boxes])
        pred_cls = sorted([b[0] for b in pred_boxes])
        is_error = (gt_cls != pred_cls)

    if not is_error:
        continue

    # ===== 画框 =====
    # GT：深蓝（BGR）
    for box in gt_boxes:
        cls, x1, y1, x2, y2 = yolo2xyxy(box, w, h)
        cv2.rectangle(img, (x1, y1), (x2, y2), (139, 0, 0), 6)  # 深蓝 + 加粗
        cv2.putText(img, f"GT:{cls}", (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (139, 0, 0), 2)

    # Pred：红色
    for box in pred_boxes:
        cls, x1, y1, x2, y2 = yolo2xyxy(box, w, h)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 6)
        cv2.putText(img, f"P:{cls}", (x1, min(y2 + 25, h - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imwrite(os.path.join(save_dir, img_name), img)
    print("Saved error:", img_name)

print("Done. Only error samples saved to:", save_dir)