import sys  # 新增：支持命令行传参
from ultralytics import YOLO
import os
import cv2
import numpy as np

# 新增：解决Windows中文输出乱码问题
sys.stdout.reconfigure(encoding='utf-8')

# ===================== 核心配置 =====================
# 【模型路径】将 best_fakeinter.pt 模型文件放在与本脚本同一目录下
# 模型用途：钓鱼网站截图分类检测（YOLOv8分类模型，训练尺寸640）
# 类别映射：0=normal（正常网站），1=phishing（钓鱼网站）
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_fakeinter.pt")
PHISHING_FEATURES = {
    "color_skew": 0.3,
    "low_detail": 50,
    "fake_ui_ratio": 0.3,
    "border_ratio": 0.05
}


# ===================== 模块级模型初始化 =====================
try:
    model = YOLO(MODEL_PATH, task="classify")
    print("✅ YOLO模型加载成功 | 双重验证已开启！")
except Exception as e:
    print(f"❌ 模型加载失败：{str(e)}")
    exit(1)


# ===================== 工具函数：安全读取图片 =====================
def safe_read_image(image_path):
    if not os.path.exists(image_path):
        print(f"❌ 图片不存在：{image_path}")
        return None
    try:
        from PIL import Image
        img_pil = Image.open(image_path).convert("RGB")
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"❌ 图片读取失败：{str(e)}")
        return None


# ===================== 第一层：YOLO核心判定（修复augment警告） =====================
def yolo_detect(image_path):
    from PIL import Image
    img = Image.open(image_path).convert("RGB")
    # 关键修复：移除augment=True（分类模型不支持该参数）
    results = model(img, imgsz=640, conf=0.5)
    pred_idx = results[0].probs.top1
    pred_conf = round(results[0].probs.top1conf.item() * 100, 2)
    is_phishing = pred_idx == 1
    return {
        "is_phishing": is_phishing,
        "confidence": pred_conf,
        "label": "钓鱼网站" if is_phishing else "正常网站"
    }


# ===================== 第二层：纯视觉规则验证 =====================
def visual_rule_detect(img):
    if img is None:
        return {"is_phishing": False, "reason": "图片读取失败"}

    # 颜色偏差
    b, g, r = cv2.split(img)
    total = np.sum(b) + np.sum(g) + np.sum(r)
    b_ratio = np.sum(b) / total if total > 0 else 0
    g_ratio = np.sum(g) / total if total > 0 else 0
    r_ratio = np.sum(r) / total if total > 0 else 0
    color_skew = max(b_ratio, g_ratio, r_ratio) > PHISHING_FEATURES["color_skew"]

    # 细节量
    edges = cv2.Canny(img, 50, 150)
    low_detail = np.var(edges) < PHISHING_FEATURES["low_detail"]

    # 假UI占比
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    fake_ui = np.sum(thresh == 255) / (img.shape[0] * img.shape[1]) > PHISHING_FEATURES["fake_ui_ratio"]

    # 截图边框
    h, w = img.shape[:2]
    border_h = int(h * PHISHING_FEATURES["border_ratio"])
    has_border = np.var(img[:border_h, :]) < 10 if border_h > 0 else False

    hit_count = sum([color_skew, low_detail, fake_ui, has_border])
    is_phishing = hit_count >= 2
    reason = []
    if color_skew: reason.append("颜色偏差")
    if low_detail: reason.append("细节量低")
    if fake_ui: reason.append("假UI占比高")
    if has_border: reason.append("含截图边框")
    reason = " | ".join(reason) if reason else "无视觉风险特征"

    return {"is_phishing": is_phishing, "reason": reason}


# ===================== 双重验证融合 =====================
def double_verification(image_path):
    print(f"\n📌 检测图片：{os.path.basename(image_path)}")
    print("-" * 60)

    # 读取图片一次，避免重复IO操作
    from PIL import Image
    img_pil = Image.open(image_path).convert("RGB")
    # 转换为OpenCV格式用于视觉规则检测
    img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    # 第一层：YOLO核心判定
    results = model(img_pil, imgsz=640, conf=0.5, verbose=False)
    pred_idx = results[0].probs.top1
    pred_conf = round(results[0].probs.top1conf.item() * 100, 2)
    is_phishing = pred_idx == 1
    yolo_label = "钓鱼网站" if is_phishing else "正常网站"

    # 第二层：视觉规则验证
    visual_result = visual_rule_detect(img)

    # 最终判定
    if is_phishing and visual_result["is_phishing"]:
        final = "🔴 极高风险-钓鱼网站"
        sugg = "YOLO+视觉规则双重验证为钓鱼，立即拦截！"
    elif is_phishing:
        final = "🟡 高风险-钓鱼网站"
        sugg = f"YOLO判定为钓鱼（置信{pred_conf}%）"
    else:
        final = "🟢 无风险-正常网站"
        sugg = f"YOLO判定为正常（置信{pred_conf}%）"

    # 简化输出，提高性能
    print(f"🤖 YOLO判定：{yolo_label} | 置信度：{pred_conf}%")
    print(f"👁️  视觉验证：{'高风险' if visual_result['is_phishing'] else '正常'}")
    print(f"🏁 最终结果：{final}")
    print(f"💡 建议：{sugg}")


# ===================== 测试入口（支持命令行传参+本地测试） =====================
if __name__ == "__main__":
    # 核心修改：支持Web传参，本地测试用默认路径
    if len(sys.argv) > 1:
        # Web调用时，接收传过来的图片路径
        TEST_IMAGE = sys.argv[1]
    else:
        # 本地测试默认路径（你可以根据需要修改）
        TEST_IMAGE = r"D:\python呀\yolo\fangzhaai\shujuji\fdiaoyu\test\scam\000019.jpg"

    # 执行双重验证
    double_verification(TEST_IMAGE)