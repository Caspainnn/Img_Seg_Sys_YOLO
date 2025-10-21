# streamlit_app.py
import streamlit as st
import os
import cv2
import json
import numpy as np
from PIL import Image
import tempfile
import io
import base64
from datetime import datetime
import sys
from ultralytics import YOLO

# 配置参数
MODEL_PATH = r"E:\.conda\envs\pytorch_new\企业实训\Img_Seg_Sys_YOLO\yolov8\yolov8_pt\yolov8n-seg.pt"

# 导入 utils_seg 中的所有函数
try:
    from function.utils_seg import (
        preprocess_image,           # 需求1: 图像预处理
        compute_object_info,        # 需求4,5,7: 目标大小、面积、距离计算
        draw_segmentation,          # 需求3: 分割结果可视化
        draw_advanced_visualization,# 需求6: 边缘检测可视化
        secondary_marking,          # 需求8: 二次标记
        save_json,                  # 数据保存
        generate_comprehensive_report  # 综合报告
    )
    IMPORT_SUCCESS = True
except ImportError as e:
    st.error(f"❌ 无法导入 utils_seg 模块: {e}")
    IMPORT_SUCCESS = False
    st.stop()

# 设置页面配置
st.set_page_config(
    page_title="YOLOv8 完整图像分割系统",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 应用标题和描述
st.title("🖼️ YOLOv8 完整图像分割系统")
st.success("✅ 成功导入所有功能模块！八大需求完整实现")

# 初始化 session state
if 'processed' not in st.session_state:
    st.session_state.processed = False
if 'result_data' not in st.session_state:
    st.session_state.result_data = None
if 'image_bytes' not in st.session_state:
    st.session_state.image_bytes = {}
if 'advanced_bytes' not in st.session_state:
    st.session_state.advanced_bytes = {}
if 'json_data' not in st.session_state:
    st.session_state.json_data = {}
if 'report_data' not in st.session_state:
    st.session_state.report_data = {}
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
if 'model' not in st.session_state:
    st.session_state.model = None

# 侧边栏 - 配置选项
with st.sidebar:
    st.header("⚙️ 配置选项")
    
    # 显示当前使用的模型
    st.info(f"模型: {os.path.basename(MODEL_PATH)}")
    
    # 基础检测参数
    st.subheader("🎯 检测参数")
    confidence = st.slider("置信度阈值", 0.1, 1.0, 0.25)
    iou = st.slider("IOU 阈值", 0.1, 1.0, 0.7)
    
    # 高级功能开关
    st.subheader("✨ 高级功能")
    use_secondary_marking = st.checkbox("启用二次标记优化", value=False)
    show_edges = st.checkbox("显示边缘轮廓", value=True)
    advanced_vis = st.checkbox("高级可视化", value=True)
    generate_report = st.checkbox("生成综合报告", value=True)
    
    advanced_features = {
        'show_edges': show_edges,
        'advanced_vis': advanced_vis,
        'generate_report': generate_report
    }

def process_single_image_complete(image_path, model, output_dir, conf, iou, advanced_features, use_secondary_marking):
    """
    完整的单张图像处理流程 - 集成八个需求
    """
    try:
        # 🎯 需求1: 图像输入与预处理
        preprocess_result = preprocess_image(image_path)
        original_img = preprocess_result['original_image']
        
        # 🎯 需求2: 图像分割
        results = model(image_path, conf=conf, iou=iou)
        result = results[0]
        
        # 🎯 需求8: 二次标记优化
        if use_secondary_marking:
            result = secondary_marking(result, conf + 0.1)
        
        # 🎯 需求4,5,7: 目标大小、面积、距离计算
        objects_info, area_stats, distance_stats = compute_object_info(result, original_img)
        
        # 保存可视化结果
        file_name = os.path.basename(image_path)
        
        # 🎯 需求3: 分割结果可视化
        basic_viz_path = draw_segmentation(
            result, original_img, output_dir, file_name, 
            show_edges=advanced_features.get('show_edges', True)
        )
        
        # 🎯 需求6: 边缘检测可视化 + 需求3: 高级可视化
        advanced_viz_path = None
        if advanced_features.get('advanced_vis', True):
            advanced_viz_path = draw_advanced_visualization(result, original_img, output_dir, file_name)
        
        # 保存JSON结果
        json_name = os.path.splitext(file_name)[0] + "_result.json"
        json_path = os.path.join(output_dir, json_name)
        
        # 汇总所有结果数据
        result_data = {
            "image": file_name,
            "image_size": {"width": int(original_img.shape[1]), "height": int(original_img.shape[0])},
            "objects": objects_info,
            "area_statistics": area_stats,
            "distance_statistics": distance_stats,
            "output_image": basic_viz_path,
            "output_json": json_path,
            "advanced_image": advanced_viz_path,
            "processing_parameters": {
                "confidence": conf,
                "iou": iou,
                "secondary_marking": use_secondary_marking,
                "timestamp": datetime.now().isoformat()
            }
        }
        
        # 保存JSON数据
        save_json(result_data, output_dir, json_name)
        
        # 生成综合报告
        report_path = None
        if advanced_features.get('generate_report', True):
            report_path = generate_comprehensive_report(result_data, output_dir, f"report_{os.path.splitext(file_name)[0]}.txt")
            result_data['report_path'] = report_path
        
        return result_data
        
    except Exception as e:
        st.error(f"❌ 处理图片时发生错误: {str(e)}")
        return None

# 主内容区域
tab1, tab2, tab3 = st.tabs(["📤 图像上传", "🖼️ 可视化结果", "📊 详细分析"])

with tab1:
    st.header("📤 图像上传与处理")
    
    # 文件上传器
    uploaded_files = st.file_uploader(
        "选择图像文件",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        accept_multiple_files=True,
        help="支持 JPG, JPEG, PNG, BMP 格式"
    )
    
    if uploaded_files:
        st.success(f"已选择 {len(uploaded_files)} 张图像")
        
        # 显示上传的图像预览
        for uploaded_file in uploaded_files:
            image = Image.open(uploaded_file)
            st.image(image, caption=f"📷 {uploaded_file.name}", use_column_width=True)
    
    # 处理按钮
    if st.button("🚀 开始完整处理", type="primary", disabled=not uploaded_files):
        if uploaded_files:
            with st.spinner("正在进行完整的图像分割处理..."):
                try:
                    # 加载模型
                    if not st.session_state.model_loaded:
                        st.session_state.model = YOLO(MODEL_PATH, task='segment')
                        st.session_state.model_loaded = True
                    
                    model = st.session_state.model
                    
                    # 创建临时目录保存结果
                    with tempfile.TemporaryDirectory() as temp_dir:
                        results = []
                        
                        for i, uploaded_file in enumerate(uploaded_files):
                            # 保存上传的文件到临时目录
                            temp_path = os.path.join(temp_dir, uploaded_file.name)
                            with open(temp_path, "wb") as f:
                                f.write(uploaded_file.getvalue())
                            
                            # 处理单张图像
                            result_data = process_single_image_complete(
                                temp_path, model, temp_dir, 
                                confidence, iou, advanced_features, use_secondary_marking
                            )
                            
                            if result_data:
                                # 读取处理后的图片字节
                                if os.path.exists(result_data['output_image']):
                                    with open(result_data['output_image'], "rb") as img_file:
                                        st.session_state.image_bytes[result_data['image']] = img_file.read()
                                
                                # 读取高级可视化图片
                                if result_data.get('advanced_image') and os.path.exists(result_data['advanced_image']):
                                    with open(result_data['advanced_image'], "rb") as adv_file:
                                        st.session_state.advanced_bytes[result_data['image']] = adv_file.read()
                                
                                # 读取JSON数据
                                if os.path.exists(result_data['output_json']):
                                    with open(result_data['output_json'], "r", encoding='utf-8') as json_file:
                                        st.session_state.json_data[result_data['image']] = json_file.read()
                                
                                # 读取报告数据
                                if result_data.get('report_path') and os.path.exists(result_data['report_path']):
                                    with open(result_data['report_path'], "r", encoding='utf-8') as report_file:
                                        st.session_state.report_data[result_data['image']] = report_file.read()
                                
                                results.append(result_data)
                        
                        # 保存结果到session state
                        st.session_state.processed = True
                        st.session_state.result_data = results
                        
                        st.balloons()
                        st.success(f"🎉 完整处理完成！成功处理 {len(results)} 张图像")
                        
                except Exception as e:
                    st.error(f"❌ 处理过程中发生错误: {str(e)}")
        else:
            st.warning("⚠️ 请先上传图像文件")

with tab2:
    st.header("🖼️ 可视化结果")
    
    if st.session_state.processed and st.session_state.result_data:
        for result in st.session_state.result_data:
            st.subheader(f"📷 {result['image']}")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # 🎯 需求3: 基础分割可视化
                if result['image'] in st.session_state.image_bytes:
                    st.subheader("基础分割结果")
                    image_bytes = st.session_state.image_bytes[result['image']]
                    image = Image.open(io.BytesIO(image_bytes))
                    st.image(image, use_column_width=True)
                    st.caption("需求3: 分割结果可视化")
                    
                    st.download_button(
                        label="📷 下载基础结果",
                        data=st.session_state.image_bytes[result['image']],
                        file_name=f"basic_{result['image']}",
                        mime="image/jpeg"
                    )
            
            with col2:
                # 🎯 需求6: 边缘检测可视化
                if result['image'] in st.session_state.advanced_bytes:
                    st.subheader("高级可视化")
                    adv_bytes = st.session_state.advanced_bytes[result['image']]
                    adv_image = Image.open(io.BytesIO(adv_bytes))
                    st.image(adv_image, use_column_width=True)
                    st.caption("需求6: 边缘检测可视化")
                    
                    st.download_button(
                        label="🖍️ 下载高级可视化",
                        data=st.session_state.advanced_bytes[result['image']],
                        file_name=f"advanced_{result['image']}",
                        mime="image/jpeg"
                    )
            
            st.markdown("---")
    else:
        st.info("📸 请先上传并处理图像")

with tab3:
    st.header("📊 详细分析结果")
    
    if st.session_state.processed and st.session_state.result_data:
        for i, result in enumerate(st.session_state.result_data):
            with st.expander(f"📋 {result['image']} 的详细分析", expanded=(i == 0)):
                
                # 🎯 需求4: 目标大小、位置输出
                st.subheader("📏 目标尺寸与位置信息")
                if result['objects']:
                    size_position_data = []
                    for obj in result['objects']:
                        size_position_data.append({
                            "类别": obj['class'],
                            "宽度": obj['size']['width'],
                            "高度": obj['size']['height'], 
                            "中心X": obj['center']['x'],
                            "中心Y": obj['center']['y']
                        })
                    
                    st.dataframe(size_position_data, use_container_width=True)
                    st.caption("需求4: 目标大小、位置输出")
                
                # 🎯 需求5: 目标面积输出
                st.subheader("📊 面积统计分析")
                if result['area_statistics']:
                    area_col1, area_col2, area_col3, area_col4 = st.columns(4)
                    
                    with area_col1:
                        st.metric("总对象数", result['area_statistics']['total_objects'])
                    with area_col2:
                        st.metric("总面积", f"{result['area_statistics']['total_real_area']:,}")
                    with area_col3:
                        st.metric("平均面积", f"{result['area_statistics']['average_real_area']:,}")
                    with area_col4:
                        st.metric("最大面积", f"{result['area_statistics']['max_real_area']:,}")
                    
                    st.caption("需求5: 目标面积输出")
                
                # 🎯 需求7: 距离计算
                st.subheader("📐 距离统计分析")
                if result['distance_statistics']:
                    dist_col1, dist_col2, dist_col3, dist_col4 = st.columns(4)
                    
                    with dist_col1:
                        st.metric("测量次数", result['distance_statistics']['total_measurements'])
                    with dist_col2:
                        st.metric("平均距离", f"{result['distance_statistics']['average_distance']:.1f}")
                    with dist_col3:
                        st.metric("最大距离", f"{result['distance_statistics']['max_distance']:.1f}")
                    with dist_col4:
                        st.metric("最小距离", f"{result['distance_statistics']['min_distance']:.1f}")
                    
                    st.caption("需求7: 距离计算")
                
                # 数据下载
                st.subheader("📥 数据下载")
                col_a, col_b = st.columns(2)
                
                with col_a:
                    if result['image'] in st.session_state.json_data:
                        st.download_button(
                            label="📄 下载JSON数据",
                            data=st.session_state.json_data[result['image']],
                            file_name=f"result_{os.path.splitext(result['image'])[0]}.json",
                            mime="application/json"
                        )
                
                with col_b:
                    if result['image'] in st.session_state.report_data:
                        st.download_button(
                            label="📊 下载分析报告",
                            data=st.session_state.report_data[result['image']],
                            file_name=f"report_{os.path.splitext(result['image'])[0]}.txt",
                            mime="text/plain"
                        )
    else:
        st.info("📈 暂无分析数据")

# 底部信息
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <h3>🎉 YOLOv8 完整图像分割系统</h3>
        <p><b>八大核心需求完整实现</b></p>
    </div>
    """,
    unsafe_allow_html=True
)