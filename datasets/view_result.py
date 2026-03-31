import os
import cv2

img_dir = '/home/huangda508/wwj/Clutter-detection/datasets/imageSets/val/images'
gt_dir = '/home/huangda508/wwj/Clutter-detection/datasets/imageSets/val/labels'
pred_dir = '/home/huangda508/wwj/Clutter-detection/runs/val/debug/labels'
save_dir = '/home/huangda508/wwj/Clutter-detection/runs/val/debug/missed_iono_iou'

IONO_CLASS = 3      
IOU_THRESH = 0.2    

os.makedirs(save_dir, exist_ok=True)

def yolo_to_xyxy(x, y, w, h, img_w, img_h):
    x1 = (x - w / 2) * img_w
    y1 = (y - h / 2) * img_h
    x2 = (x + w / 2) * img_w
    y2 = (y + h / 2) * img_h
    return [x1, y1, x2, y2]

def box_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h

    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])

    union = area1 + area2 - inter
    if union <= 0:
        return 0.0
    return inter / union

saved = 0

for img_name in os.listdir(img_dir):
    if not img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        continue

    base = os.path.splitext(img_name)[0]
    img_path = os.path.join(img_dir, img_name)
    gt_path = os.path.join(gt_dir, base + '.txt')
    pred_path = os.path.join(pred_dir, base + '.txt')

    if not os.path.exists(gt_path):
        continue

    img = cv2.imread(img_path)
    if img is None:
        continue

    h, w = img.shape[:2]

    gt_iono_boxes = []
    with open(gt_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls, x, y, bw, bh = map(float, parts[:5])
            if int(cls) == IONO_CLASS:
                gt_iono_boxes.append(yolo_to_xyxy(x, y, bw, bh, w, h))

    if not gt_iono_boxes:
        continue

    pred_boxes = []
    if os.path.exists(pred_path):
        with open(pred_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls, x, y, bw, bh = map(float, parts[:5])
                pred_boxes.append((int(cls), yolo_to_xyxy(x, y, bw, bh, w, h)))

    missed_boxes = []
    for gt_box in gt_iono_boxes:
        matched = False
        for _, pred_box in pred_boxes:
            if box_iou(gt_box, pred_box) >= IOU_THRESH:
                matched = True
                break
        if not matched:
            missed_boxes.append(gt_box)

    if not missed_boxes:
        continue

    vis = img.copy()

    # 画所有预测框：绿框
    for pred_cls, pred_box in pred_boxes:
        x1, y1, x2, y2 = map(int, pred_box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            vis, f'pred {pred_cls}', (x1, max(0, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
        )

    # 画漏检的 iono GT：红框
    for gt_box in missed_boxes:
        x1, y1, x2, y2 = map(int, gt_box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            vis, 'missed iono GT', (x1, min(h - 5, y2 + 15)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1
        )

    save_path = os.path.join(save_dir, img_name)
    ok = cv2.imwrite(save_path, vis)
    if ok:
        saved += 1

print(f'Done. {saved} images saved to: {save_dir}')