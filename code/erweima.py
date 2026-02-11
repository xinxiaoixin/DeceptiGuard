import sys  # 新增：支持命令行传参
from ultralytics import YOLO
import os
from PIL import Image
from pyzbar.pyzbar import decode
import re

# 新增：解决Windows中文输出乱码问题
sys.stdout.reconfigure(encoding='utf-8')

# -------------------------- 核心配置 --------------------------
# 【模型路径】将 best_qrcode.pt 模型文件放在与本脚本同一目录下
# 模型用途：诈骗二维码分类检测（YOLOv8分类模型）
# 类别映射：0=benign（良性二维码），1=malicious（恶意二维码）
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_qrcode.pt")
MALICIOUS_THRESHOLD = 0.45
HIGH_CONFIDENCE_THRESHOLD = 0.95
# 视觉高置信阈值（匹配模型99%精度）
VISUAL_HIGH_ACC_THRESHOLD = 0.95
# ---------------------------------------------------------------------------------------

# 🔴 【严格风控】仅保留100%确认的诈骗特征（杜绝误判）
## 1. 诈骗专属平台（公安通报的100%诈骗载体）
FRAUD_EXCLUSIVE_PLATFORMS = [
    "weeblysite", "jimdosite", "websitetoolbox", "wixsite.com"
]
## 2. 中文诈骗关键词（仅保留「完整诈骗短语」，无单字）
CN_FRAUD_KEYWORDS = [
    "刷单赚佣金", "刷单返利提现", "扫码转账解冻", "输入银行卡密码",
    "验证码发给客服", "冒充客服退款", "中奖缴纳手续费"
]
## 3. 英文诈骗关键词（仅保留「完整诈骗短语」）
EN_FRAUD_KEYWORDS = [
    "free money now click", "win prize claim credit card",
    "verify account password urgent", "enter ssn to claim"
]
## 4. 诈骗高危后缀（仅保留警方通报的高频诈骗后缀）
FRAUD_HIGH_RISK_SUFFIX = ["tk", "ml", "cf", "ga", "gq", "pw"]

# 🟢 【宽松白名单】扩大正规内容判定范围（减少误判）
## 1. 全球公认正规平台（支持子域名）
NORMAL_PLATFORM_WHITELIST = [
    # 国内
    "baidu.com", "taobao.com", "jd.com", "gov.cn", "edu.cn",
    "weixin.qq.com", "163.com", "qq.com", "alipay.com", "tmall.com",
    # 海外
    "google.com", "youtube.com", "github.com", "amazon.com",
    "facebook.com", "twitter.com", "linkedin.com", "apple.com"
]
## 2. 正规顶级后缀（覆盖主流合法后缀）
NORMAL_TOP_SUFFIX = [
    "com", "net", "org", "gov", "edu", "io", "co", "biz", "me", "info",
    "cn", "hk", "mo", "tw", "us", "uk", "au", "ca", "jp", "kr", "de", "fr"
]

# 加载模型（模块级别，只加载一次）
try:
    model = YOLO(MODEL_PATH)
    class_names = model.names
    print(f"✅ 视觉模型加载成功 | 类别映射：{class_names}")
    print(f"✅ 【低误判内容验证】已开启！仅识别明确诈骗特征，避免无风险误判")
    print(f"✅ 内容无风险「一票否决权」扩大至更多正规平台！")
    print("=" * 80)
except Exception as e:
    print(f"❌ 模型加载失败：{str(e)}")
    exit(1)


# -------------------------- 工具函数1：二维码解码（兼容英文） --------------------------
def decode_qrcode(img_path):
    try:
        img = Image.open(img_path).convert("RGB")
        qr_data = decode(img)
        if qr_data:
            content = qr_data[0].data.decode("utf-8", errors="ignore").strip()
            return content if content else None
        return None
    except Exception:
        return None


# -------------------------- 工具函数2：内容风险判定（核心优化：杜绝无风险误判） --------------------------
def check_content_risk(content):
    if content is None:
        return 3, "二维码解码失败/非二维码图片"

    content_lower = content.lower()
    # 第一步：匹配正规平台→直接判定无风险（扩大范围，减少误判）
    for normal_platform in NORMAL_PLATFORM_WHITELIST:
        if normal_platform in content_lower:
            return 0, f"✅ 正规平台：{normal_platform}（无风险）"

    # 第二步：纯文本内容→仅匹配完整诈骗短语，否则无风险
    if "http" not in content_lower and "www" not in content_lower:
        for cn_key in CN_FRAUD_KEYWORDS:
            if cn_key in content:
                return 2, f"❌ 命中明确中文诈骗短语：{cn_key}"
        for en_key in EN_FRAUD_KEYWORDS:
            if en_key in content_lower:
                return 2, f"❌ 命中明确英文诈骗短语：{en_key}"
        # 纯文本无诈骗短语→直接无风险（不再标低风险）
        return 0, "✅ 纯文本内容，无任何诈骗特征"

    # 第三步：含链接内容→仅在有明确诈骗证据时标风险
    domain_match = re.search(r'https?://([^/]+)', content_lower)
    if domain_match:
        domain_full = domain_match.group(1)
        domain_parts = domain_full.split('.')
        suffix = domain_parts[-1] if len(domain_parts) >= 2 else domain_full

        # 仅识别100%诈骗特征
        fraud_evidence = []
        # 1. 诈骗专属平台
        for fraud_plat in FRAUD_EXCLUSIVE_PLATFORMS:
            if fraud_plat in domain_full:
                fraud_evidence.append(f"诈骗专属平台：{fraud_plat}")
        # 2. 诈骗高危后缀
        if suffix in FRAUD_HIGH_RISK_SUFFIX:
            fraud_evidence.append(f"诈骗高危后缀：{suffix}")
        # 3. 链接含完整诈骗短语
        for cn_key in CN_FRAUD_KEYWORDS:
            if cn_key in content:
                fraud_evidence.append(f"中文诈骗短语：{cn_key}")
        for en_key in EN_FRAUD_KEYWORDS:
            if en_key in content_lower:
                fraud_evidence.append(f"英文诈骗短语：{en_key}")

        # 有明确诈骗证据→高风险
        if fraud_evidence:
            return 2, f"❌ 明确诈骗特征：{'; '.join(fraud_evidence)}"
        # 无明确诈骗证据→分情况判定
        else:
            # 正规后缀→无风险（不再标疑似）
            if suffix in NORMAL_TOP_SUFFIX:
                return 0, f"✅ 正规域名后缀（{suffix}），无明确诈骗特征"
            # 非正规后缀但无诈骗证据→低风险（仅提醒，不判定高风险）
            else:
                return 1, f"⚠️  非正规后缀（{suffix}），但无明确诈骗特征（需核实）"

    # 第四步：无意义乱码→仅当乱码极多时标低风险
    messy_chars = re.findall(r'[^\w\s\.\-\/\:\?\&\=\%\u4e00-\u9fa5a-zA-Z0-9]', content_lower)
    if len(messy_chars) > 5:
        return 1, "⚠️  含大量无意义乱码（需核实）"

    # 兜底：无任何诈骗证据→直接无风险
    return 0, "✅ 无任何明确诈骗特征，判定无风险"


# -------------------------- 工具函数3：综合判定（保留双重验证，杜绝误判） --------------------------
def comprehensive_risk_judge(visual_result, visual_conf, content_risk):
    """
    核心铁则（低误判版）：
    1. 视觉95%+置信→绝对优先级（匹配模型高精度）
    2. 内容2（高风险）→一票否决（明确诈骗，必拦截）
    3. 内容0（无风险）→一票否决（无诈骗证据，不拦截）
    4. 内容1（低风险）+ 视觉恶意→高风险（仅双重疑似时拦截）
    5. 内容1（低风险）+ 视觉良性→无风险（避免误判）
    """
    # 视觉高置信优先（模型99%精度）
    if visual_conf >= VISUAL_HIGH_ACC_THRESHOLD:
        if visual_result == 1:
            return "🔴 极高风险", f"【视觉95%+高置信】判定恶意，直接拦截！"
        else:
            return "🟢 无风险", f"【视觉95%+高置信】判定良性，可放心打开！"

    # 内容明确高风险→必拦截
    if content_risk == 2:
        return "🔴 极高风险", f"【内容明确诈骗】检测到诈骗特征，立即拦截！"

    # 内容无风险→必放行（杜绝误判）
    if content_risk == 0:
        return "🟢 无风险", f"【内容无风险】无明确诈骗特征，可放心打开！"

    # 内容低风险+视觉恶意→拦截（双重疑似）
    if content_risk == 1 and visual_result == 1:
        return "🔴 极高风险", f"【内容+视觉双重疑似】需核实，立即拦截！"

    # 内容低风险+视觉良性→放行（仅提醒）
    if content_risk == 1 and visual_result == 0:
        return "🟢 无风险", f"【低风险提醒】非正规后缀/乱码，但视觉判定良性（建议核实后打开）"

    # 解码失败+视觉恶意→拦截
    if visual_result == 1:
        return "🔴 极高风险", "❌ 解码失败+视觉判定恶意，立即拦截！"
    # 解码失败+视觉良性→低风险提醒
    else:
        return "🟡 低风险", "❌ 解码失败，谨慎打开！"


# -------------------------- 核心功能：二维码识别（低误判版） --------------------------
def identify_qrcode_risk(img_path):
    if not os.path.exists(img_path):
        print(f"❌ 图片路径不存在：{img_path}")
        return
    print(f"\n📌 二维码风险识别（低误判版）→ 图片：{os.path.basename(img_path)}")
    print("-" * 90)
    # 1. 视觉推理
    results = model(img_path, verbose=False)
    benign_conf, malicious_conf = results[0].probs.data[0], results[0].probs.data[1]
    visual_result = 1 if malicious_conf >= MALICIOUS_THRESHOLD else 0
    visual_conf = malicious_conf if visual_result == 1 else benign_conf
    # 2. 解码内容
    qr_content = decode_qrcode(img_path)
    # 3. 内容判定
    content_risk, content_reason = check_content_risk(qr_content)
    # 4. 最终结果
    final_risk, final_advice = comprehensive_risk_judge(visual_result, visual_conf, content_risk)
    # 简化输出，提高性能
    print(f"�️  视觉判定：{class_names[visual_result]} | 置信度：{visual_conf * 100:.2f}%")
    print(f"📝 解码内容：{qr_content if qr_content else '❌ 解码失败/无内容'}")
    content_risk_label = {0: "🟢 无风险", 1: "🟡 低风险", 2: "🔴 高风险", 3: "❌ 解码失败"}[content_risk]
    print(f"⚠️  内容判定：{content_risk_label}")
    print(f"🏁 最终判定结果：{final_risk}")
    print(f"💡 核心处理建议：{final_advice}")


# -------------------------- 主程序：支持命令行传参+本地测试 --------------------------
if __name__ == "__main__":
    # 核心修改：支持Web传参，本地测试用默认路径
    if len(sys.argv) > 1:
        # Web调用时，接收传过来的图片路径
        TEST_IMAGE = sys.argv[1]
    else:
        # 本地测试默认路径（你可以根据需要修改）
        TEST_IMAGE = r"D:\python呀\yolo\fangzhaai\shujuji\QR_cleaned\test\benign\benign_319.png"

    # 执行二维码风险识别
    identify_qrcode_risk(TEST_IMAGE)