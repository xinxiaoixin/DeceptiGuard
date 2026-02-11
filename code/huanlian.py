import sys  # 新增：支持命令行传参
import os
import cv2
import numpy as np
from ultralytics import YOLO
import torch
import warnings

# 新增：解决Windows中文输出乱码问题
sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings("ignore")

# ===================== 核心配置（完全匹配你的模型训练参数） =====================
# 1. 模型路径（替换为你的实际模型路径，建议用相对路径更适配部署）
# 【模型路径】将 best_deepfake.pt 模型文件放在与本脚本同一目录下
# 模型用途：AI换脸人脸分类检测（YOLOv8分类模型，训练尺寸224×224）
# 类别映射：0=Fake（换脸人脸），1=Real（真实人脸）
YOLO_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_deepfake.pt")
# 2. 物理特征阈值（适配换脸检测）
FEATURE_THRESHOLDS = {
    "texture_threshold": 15.0,  # 纹理方差阈值（换脸<15，真实>15）
    "edge_artifact_threshold": 80,  # 边缘伪影阈值（换脸>80，真实<80）
    "optical_flow_threshold": 0.5  # 光流一致性阈值（换脸<0.5，真实>0.5）
}
# 3. 统一输入尺寸（必须和模型训练一致：224×224）
INPUT_SIZE = (224, 224)
# 4. 设备配置（强制CPU，避免GPU环境问题）
DEVICE = torch.device("cpu")


# ===================== 第一步：物理特征验证器（统一224×224尺寸） =====================
class PhysicalFeatureValidator:
    """换脸物理特征校验器，所有输入统一缩放到224×224"""

    def __init__(self, thresholds, input_size):
        self.thresholds = thresholds
        self.input_size = input_size

    def _preprocess(self, img):
        """统一预处理：缩放至224×224，确保尺寸一致"""
        return cv2.resize(img, self.input_size)

    def texture_consistency_check(self, img):
        """校验1：纹理一致性（换脸纹理方差低）"""
        img = self._preprocess(img)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # 优化：使用更简单的纹理计算方法
        texture_variance = np.var(gray)
        is_fake = texture_variance < self.thresholds["texture_threshold"]
        return {
            "is_fake": is_fake,
            "value": round(texture_variance, 2),
            "reason": f"纹理方差{texture_variance:.2f}<{self.thresholds['texture_threshold']}（换脸）" if is_fake
            else f"纹理方差{texture_variance:.2f}≥{self.thresholds['texture_threshold']}（真实）"
        }

    def edge_artifact_check(self, img):
        """校验2：边缘伪影（换脸边缘伪影分数高）"""
        img = self._preprocess(img)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_score = np.sum(edges) / (img.shape[0] * img.shape[1]) * 1000
        is_fake = edge_score > self.thresholds["edge_artifact_threshold"]
        return {
            "is_fake": is_fake,
            "value": round(edge_score, 2),
            "reason": f"边缘伪影{edge_score:.2f}>{self.thresholds['edge_artifact_threshold']}（换脸）" if is_fake
            else f"边缘伪影{edge_score:.2f}≤{self.thresholds['edge_artifact_threshold']}（真实）"
        }


# ===================== 模型和验证器初始化（模块级别，只加载一次） =====================
try:
    yolo_model = YOLO(YOLO_MODEL_PATH, task="classify")
    yolo_model.to(DEVICE)
    # 核心：从模型内置标签生成映射（0=换脸，1=真实）
    model_label_map = yolo_model.names
    class_map = {}
    for idx, label in model_label_map.items():
        if label.lower() == "fake" or idx == 0:
            class_map[idx] = "换脸人脸"
        else:
            class_map[idx] = "真实人脸"
    # 初始化物理特征验证器
    validator = PhysicalFeatureValidator(FEATURE_THRESHOLDS, INPUT_SIZE)
    print(f"✅ YOLO模型加载成功 | 设备：{DEVICE} | 输入尺寸：{INPUT_SIZE}")
except Exception as e:
    print(f"❌ 模型加载失败：{str(e)}")
    exit(1)


# ===================== 第二步：双重验证主函数（无路径依赖） =====================
def double_verification(image_path, video_frame_path=None):
    """
    双重验证主函数：仅依赖模型推理，无任何路径/文件名依赖
    :param image_path: 任意路径/名称的图片（核心检测）
    :param video_frame_path: 视频帧路径（可选）
    """
    # 1. 直接使用模块级别的模型和验证器
    global yolo_model, class_map, validator

    # 2. 读取图片（仅校验路径存在性，不解析名称）
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ 图片读取失败：{image_path}")
        return

    # ===================== 第一层：YOLO核心判定（移除augment，尺寸224） =====================
    # 关键修正：移除augment=True，输入尺寸224×224
    results = yolo_model(img, imgsz=INPUT_SIZE, conf=0.5, verbose=False)
    pred_idx = results[0].probs.top1
    pred_conf = round(results[0].probs.top1conf.item() * 100, 2)
    yolo_label = class_map[pred_idx]
    yolo_is_fake = (yolo_label == "换脸人脸")

    # ===================== 第二层：物理特征辅助校验 =====================
    # 纹理校验
    texture_result = validator.texture_consistency_check(img)
    # 边缘校验
    edge_result = validator.edge_artifact_check(img)
    # 光流校验（可选）
    if video_frame_path:
        img2 = cv2.imread(video_frame_path)
        if img2 is not None:
            flow_result = validator.optical_flow_check(img, img2)
            physical_is_fake = texture_result['is_fake'] or edge_result['is_fake'] or flow_result['is_fake']
        else:
            physical_is_fake = texture_result['is_fake'] or edge_result['is_fake']
    else:
        physical_is_fake = texture_result['is_fake'] or edge_result['is_fake']

    # ===================== 最终融合判定 =====================
    if yolo_is_fake and physical_is_fake:
        final_result = "🔴 确认换脸人脸（双重验证）"
        suggestion = "高仿真换脸，立即拦截！"
    elif yolo_is_fake:
        final_result = "🟡 疑似换脸人脸（模型判定）"
        suggestion = f"YOLO判定换脸（置信{pred_conf}%），物理特征未匹配，建议复核！"
    elif physical_is_fake:
        final_result = "🟡 疑似换脸人脸（特征异常）"
        suggestion = "YOLO判定真实，但物理特征检测到换脸破绽，建议复核！"
    else:
        final_result = "🟢 真实人脸（双重验证）"
        suggestion = "模型+物理特征均验证为真实，正常通过！"

    # 简化输出，提高性能
    print(f"🤖 YOLO判定结果：{yolo_label} | 置信度：{pred_conf}%")
    print(f"👁️  物理特征校验：{'换脸' if physical_is_fake else '真实'}")
    print(f"🏁 最终结论：{final_result}")
    print(f"💡 处理建议：{suggestion}")


# ===================== 测试入口（支持命令行传参+本地测试） =====================
if __name__ == "__main__":
    # 核心修改：支持Web传参，本地测试用默认路径
    if len(sys.argv) > 1:
        # Web调用时，接收传过来的图片路径
        TEST_IMAGE = sys.argv[1]
    else:
        # 本地测试默认路径（你可以改成自己常用的测试图片路径）
        TEST_IMAGE = r"D:\python呀\yolo\fangzhaai\shujuji\Balanced_Dataset\Test\Real\real_3.jpg"

    VIDEO_FRAME = None  # 可选：视频帧路径

    # 执行双重验证
    double_verification(TEST_IMAGE, VIDEO_FRAME)