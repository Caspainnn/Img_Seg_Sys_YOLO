# 存放各种通用的功能函数（计算面积、距离、可视化绘制）
import cv2
import numpy as np
import json
import os

def compute_object_info(result, img):
    """
    从 YOLO 推理结果中计算目标的尺寸、位置、面积等信息
    """
    boxes = result.boxes
    masks = result.masks
    names = result.names
    img_h, img_w = img.shape[:2]

    objects_info = []
    all_areas = []
    all_distances = []

    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        class_id = int(box.cls[0])
        class_name = names[class_id]
        confidence = float(box.conf[0])

        width = x2 - x1
        height = y2 - y1

        # ✅ 计算真实 mask 面积
        if masks is not None and idx < len(masks.data):
            mask = masks.data[idx].cpu().numpy()
            real_area = int(mask.sum())
        else:
            real_area = width * height

        # ✅ 计算距离信息
        distance_to_edges = {
            "left": x1,
            "right": img_w - x2,
            "top": y1,
            "bottom": img_h - y2
        }
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        center_distance_to_edges = {
            "left": center_x,
            "right": img_w - center_x,
            "top": center_y,
            "bottom": img_h - center_y
        }

        # 收集全部距离统计
        all_distances.extend(list(distance_to_edges.values()))
        all_distances.extend(list(center_distance_to_edges.values()))
        all_areas.append(real_area)

        objects_info.append({
            "class": class_name,
            "confidence": round(confidence, 2),
            "coordinates": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "center": {"x": center_x, "y": center_y},
            "size": {"width": width, "height": height},
            "bounding_box_area": width * height,
            "real_mask_area": real_area,
            "distance_to_edges": distance_to_edges,
            "center_distance_to_edges": center_distance_to_edges
        })

    # ✅ 面积统计
    area_stats = {}
    if all_areas:
        area_stats = {
            "average_real_area": round(sum(all_areas) / len(all_areas), 2),
            "max_real_area": max(all_areas),
            "min_real_area": min(all_areas),
            "total_objects": len(all_areas),
            "total_real_area": sum(all_areas)
        }

    # ✅ 距离统计
    distance_stats = {}
    if all_distances:
        distance_stats = {
            "average_distance": round(sum(all_distances) / len(all_distances), 2),
            "max_distance": max(all_distances),
            "min_distance": min(all_distances),
            "total_measurements": len(all_distances)
        }

    return objects_info, area_stats, distance_stats


def draw_segmentation(result, img, output_dir, filename="output.jpg", alpha=0.4):
    """
    在图像上绘制分割 mask、框和标签（带半透明阴影）
    """
    os.makedirs(output_dir, exist_ok=True)
    overlay = img.copy()
    names = result.names

    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    clss = result.boxes.cls.cpu().numpy()
    masks = result.masks.data.cpu().numpy() if result.masks is not None else []

    for i in range(len(boxes)):
        x1, y1, x2, y2 = map(int, boxes[i])
        conf = confs[i]
        cls = int(clss[i])
        class_name = names.get(cls, f"id_{cls}")
        color = tuple(np.random.randint(0, 255, 3).tolist())

        # mask阴影
        if len(masks) > i:
            mask = cv2.resize(masks[i], (img.shape[1], img.shape[0]))
            color_mask = np.zeros_like(img, dtype=np.uint8)
            color_mask[mask == 1] = color
            overlay = cv2.addWeighted(overlay, 1, color_mask, alpha, 0)

        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        label_text = f"{class_name} {conf:.2f}"
        cv2.putText(overlay, label_text, (x1, max(y1 - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    save_path = os.path.join(output_dir, f"marked_{filename}")
    cv2.imwrite(save_path, overlay)
    print(f"✅ 可视化结果已保存至: {save_path}")
    return save_path


def save_json(data, output_dir, filename="result.json"):
    """将检测信息保存为JSON文件"""
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, filename)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"✅ JSON结果已保存至: {save_path}")
