# 主程序，一次推理 → 输出所有信息（可视化 + 面积统计 + 距离信息 + JSON）
import os
import cv2
import json
from ultralytics import YOLO
from function.config import model_path, input_image_path, output_image_path
from function.utils_seg import compute_object_info, draw_segmentation, save_json

def process_segmentation(image_path, model_path=model_path, output_dir=output_image_path):
    """
    主函数：实现完整分割、标注、统计与输出
    """
    print(f"🚀 正在处理图像: {image_path}")
    model = YOLO(model_path, task='segment')

    results = model(image_path)
    result = results[0]
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取图像: {image_path}")

    # ✅ 计算各类信息
    objects_info, area_stats, distance_stats = compute_object_info(result, img)

    # ✅ 可视化输出
    file_name = os.path.basename(image_path)
    draw_segmentation(result, img, output_dir, file_name)

    # ✅ 汇总结果
    result_data = {
        "image": file_name,
        "image_size": {"width": img.shape[1], "height": img.shape[0]},
        "objects": objects_info,
        "area_statistics": area_stats,
        "distance_statistics": distance_stats
    }

    # ✅ 保存 JSON
    json_name = os.path.splitext(file_name)[0] + "_result.json"
    save_json(result_data, output_dir, json_name)

    print(f"🎯 图像 {file_name} 分析完成！")
    return result_data


def batch_process_segmentation(input_path=input_image_path, model_path=model_path, output_dir=output_image_path):
    """
    批量处理：支持单张图像或文件夹
    """
    if os.path.isfile(input_path):
        process_segmentation(input_path, model_path, output_dir)
    elif os.path.isdir(input_path):
        for file in os.listdir(input_path):
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                img_path = os.path.join(input_path, file)
                process_segmentation(img_path, model_path, output_dir)
    else:
        print("❌ 无效输入路径！")


def run_seg_pipeline():
    """
    统一执行主流程
    """
    print("⚙️ 启动统一分割与标注管线...")
    batch_process_segmentation(input_image_path, model_path, output_image_path)
    print(f"✅ 所有图像处理完成，结果已输出至：{output_image_path}")


if __name__ == "__main__":
    run_seg_pipeline()
