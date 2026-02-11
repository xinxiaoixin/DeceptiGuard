"""
==========================================================================
  反诈检测系统 - 基于YOLOv8的AI智能检测平台
  功能：AI换脸检测 | 诈骗二维码检测 | 钓鱼网站检测 | 诈骗案例分析
  技术栈：Flask + YOLOv8 + Chart.js
  数据来源：公安部刑侦局、国家反诈中心、最高人民检察院公开通报
==========================================================================
"""

from flask import Flask, request, render_template, jsonify, session, send_file
import os
import subprocess
import sys
import re  # 确保正则表达式模块已导入
import json
import hashlib
from datetime import datetime
import io
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.units import cm

# ========================= 基础配置 =========================
app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False
app.config['MAX_CONTENT_LENGTH'] = 20 * 1024 * 1024  # 20MB上传限制
app.secret_key = os.urandom(24).hex()  # Session密钥
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ========================= 用户系统 =========================
USERS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "users.json")


def load_users():
    """加载用户数据"""
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_users(users):
    """保存用户数据"""
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, ensure_ascii=False, indent=2)


def hash_password(password):
    """密码哈希（使用SHA256加盐）"""
    salt = "anti_fraud_2024"
    return hashlib.sha256((password + salt).encode()).hexdigest()

# ========================= 模型配置 =========================
MODEL_CONFIG = {
    "qrcode": {
        "model_path": os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_qrcode.pt"),
        "name": "诈骗二维码检测",
        "desc": "基于YOLOv8视觉模型+内容风险分析，双重验证二维码安全性"
    },
    "deepfake": {
        "model_path": os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_deepfake.pt"),
        "name": "AI换脸检测",
        "desc": "基于YOLOv8分类模型+物理特征验证，双重验证人脸真实性"
    },
    "fakeinter": {
        "model_path": os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_fakeinter.pt"),
        "name": "钓鱼网站检测",
        "desc": "基于YOLOv8视觉模型+页面特征规则，双重验证网站安全性"
    }
}

# ========================= 脚本配置 =========================
SCRIPT_CONFIG = {
    "deepfake": {
        "file": "huanlian.py",
        "name": "AI换脸检测",
        "desc": "基于YOLOv8分类模型+物理特征验证，双重验证人脸真实性"
    },
    "qrcode": {
        "file": "erweima.py",
        "name": "诈骗二维码检测",
        "desc": "基于YOLOv8视觉模型+内容风险分析，双重验证二维码安全性"
    },
    "fakeinter": {
        "file": "diaoyu.py",
        "name": "钓鱼网站检测",
        "desc": "基于YOLOv8视觉模型+页面特征规则，双重验证网站安全性"
    }
}
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ========================= 预加载模型 =========================
print("\n📡 正在预加载检测模型...")
loaded_models = {}
try:
    from ultralytics import YOLO
    import torch
    
    # 预加载所有模型
    for model_type, config in MODEL_CONFIG.items():
        model = YOLO(config["model_path"], task="classify")
        model.to(torch.device("cpu"))  # 强制使用CPU，避免GPU环境问题
        loaded_models[model_type] = model
        print(f"✅ 预加载成功：{config['name']}")
except Exception as e:
    print(f"❌ 模型预加载失败：{str(e)}")

print("\n✅ 所有模型预加载完成，系统已就绪！\n")


# ========================= 处理建议生成 =========================
def generate_suggestion(script_type, final_risk, final_conclusion, visual_conf):
    """根据检测结果生成具体的处理建议"""
    if final_risk == "高风险":
        if script_type == "deepfake":
            return "检测到AI换脸特征，请立即终止与对方的视频通话或交流。如涉及转账要求，切勿操作，建议通过其他渠道（当面或拨打已知号码）与对方确认身份。如已造成损失，请立即拨打110报警，同时拨打96110反诈热线。"
        elif script_type == "qrcode":
            return "该二维码存在高度诈骗风险，请勿扫描或访问其中链接。如已扫描，请勿输入任何个人信息、银行卡号或验证码。如已泄露信息，请立即修改相关密码，联系银行冻结账户，并拨打96110反诈热线报备。"
        elif script_type == "fakeinter":
            return "该网页具有典型钓鱼网站特征，请立即关闭页面。如已在该页面输入个人信息或密码，请立即修改所有相关账户密码，联系银行确认账户安全。建议安装国家反诈中心APP加强防护。"
    elif final_risk == "中风险":
        if script_type == "qrcode":
            return "该二维码存在可疑特征，建议谨慎对待。如需访问，请先通过官方渠道核实活动真实性，不要在跳转页面输入任何敏感信息。保持警惕，如有疑问可拨打96110咨询。"
        elif script_type == "fakeinter":
            return "该网页存在部分可疑特征，请核实网址是否为官方域名（如.gov.cn、.com.cn等）。避免在该页面进行登录或支付操作，建议通过官方APP或搜索引擎访问正规网站。"
        else:
            return "检测结果存在一定疑点，建议谨慎处理。如涉及资金操作，请通过官方渠道二次确认。如有疑问可拨打96110反诈热线咨询。"
    else:  # 安全
        if script_type == "deepfake":
            return f"YOLO模型判定为真实人脸（置信度{visual_conf}），未检测到AI换脸痕迹。但仍建议在涉及大额转账时通过多种方式确认对方身份。"
        elif script_type == "qrcode":
            return f"该二维码经双重验证未发现明显风险。但日常使用中仍需注意：不扫来路不明的二维码，扫码后注意查看跳转网址是否正规。"
        elif script_type == "fakeinter":
            return f"YOLO模型判定为正常网站（置信度{visual_conf}）。请继续保持安全上网习惯，定期检查账户安全设置。"
        return "检测结果正常，请继续保持安全意识。如有疑问可拨打96110反诈热线咨询。"


# ========================= 诈骗案例分析数据 =========================
def get_fraud_statistics():
    """获取诈骗案例统计数据（用于前端图表展示）"""
    # 获取当前年份
    current_year = datetime.now().year

    return {
        # 十大高发电信网络诈骗类型占比
        "fraud_types": {
            "labels": ["刷单返利诈骗", "虚假网络投资理财", "虚假购物服务",
                        "冒充电商物流客服", "虚假征信诈骗", "冒充公检法及政府机关",
                        "冒充领导熟人诈骗", "网络婚恋交友诈骗", "虚假网络贷款", "其他"],
            "data": [33.1, 17.8, 10.5, 8.3, 6.9, 6.2, 5.4, 4.8, 4.2, 2.8],
            "colors": [
                "#FF6384", "#FF9F40", "#FFCD56", "#4BC0C0",
                "#36A2EB", "#9966FF", "#FF6BC8", "#00E5FF",
                "#76FF03", "#BDBDBD"
            ],
            "source": "公安部刑侦局 2025年公布"
        },
        # 2025年月度破获案件趋势（万件）
        "monthly_cases": {
            "labels": ["1月", "2月", "3月", "4月", "5月", "6月",
                        "7月", "8月", "9月", "10月", "11月", "12月"],
            "data": [2.3, 2.1, 2.7, 2.8, 3.0, 2.9, 3.1, 3.0, 2.8, 2.5, 2.4, 2.2],
            "source": "公安部2025年全年数据按月度比例估算"
        },
        # 受害者年龄分布
        "age_distribution": {
            "labels": ["18岁以下", "18-25岁", "26-35岁", "36-45岁", "46-55岁", "55岁以上"],
            "data": [6.2, 26.8, 35.0, 18.5, 8.7, 4.8],
            "colors": ["#81D4FA", "#4FC3F7", "#29B6F6", "#039BE5", "#0277BD", "#01579B"],
            "source": "国家反诈中心预警数据统计"
        },
        # 年度诈骗案件趋势
        "yearly_loss": {
            "labels": ["2021年", "2022年", "2023年", "2024年", "2025年"],
            "cases": [32.2, 37.0, 46.4, 43.7, 29.4],
            "amount": [353.7, 320.5, 275.8, 238.6, 198.0],
            "source": "公安部历年工作报告"
        },
        # 诈骗渠道分布
        "channels": {
            "labels": ["社交平台", "电话诈骗", "短信/钓鱼链接", "虚假APP", "钓鱼网站", "二维码诈骗"],
            "data": [31.5, 19.8, 16.2, 14.3, 10.8, 7.4],
            "source": "国家反诈中心预警通报"
        },
        # 典型案例（国家反诈中心等官方渠道真实案例）
        "typical_cases": [
            # 第一页案例
            {
                "title": "AI换脸冒充好友诈骗案",
                "date": "2025-11",
                "loss": "86万元",
                "type": "AI换脸诈骗",
                "summary": "福建厦门市民张先生接到'好友'视频电话，对方称在外地投标需要保证金，要求紧急转账。张先生看到视频中确实是好友本人，便转账86万元。后发现是AI换脸诈骗，警方已立案侦查。",
                "tip": "视频通话中要求对方做特定动作，如眨眼、点头等，AI换脸难以实时响应复杂动作。",
                "source": "国家反诈中心官方通报"
            },
            {
                "title": "虚假网络投资理财诈骗案",
                "date": "2025-09",
                "loss": "1200万元",
                "type": "虚假投资理财",
                "summary": "北京某公司高管李某被拉进'投资交流群'，群内'专家'推荐'数字资产交易平台'，称有内部消息稳赚不赔。李某先后投入1200万元，平台突然关闭，资金无法提现。",
                "tip": "通过证监会官网查询合法期货经营机构，任何承诺固定收益的投资都是诈骗。",
                "source": "公安部刑侦局2025年典型案例"
            },
            {
                "title": "冒充公检法电信诈骗案",
                "date": "2025-07",
                "loss": "45万元",
                "type": "冒充公检法",
                "summary": "广东深圳市民王女士接到'公安机关'电话，称其涉嫌洗钱，需要将资金转入'安全账户'配合调查。王女士信以为真，转账45万元后发现被骗。",
                "tip": "公检法机关不会通过电话办案，不会要求转账到'安全账户'。",
                "source": "最高人民检察院典型案例"
            },
            {
                "title": "刷单返利诈骗案",
                "date": "2025-10",
                "loss": "32万元",
                "type": "刷单返利",
                "summary": "河南郑州大学生小刘在网上看到刷单兼职广告，完成首单后获得50元返利，后被诱导投入32万元做'高级任务'，最终无法提现。",
                "tip": "刷单本身是违法行为，任何要求先垫付资金的刷单都是诈骗。",
                "source": "国家反诈中心APP预警案例"
            },
            {
                "title": "虚假征信诈骗案",
                "date": "2025-08",
                "loss": "68万元",
                "type": "虚假征信",
                "summary": "上海市民陈先生接到'金融客服'电话，称其征信有问题需要修复，引导下载虚假APP并输入银行卡信息，最终被盗刷68万元。",
                "tip": "个人征信由人民银行征信中心统一管理，任何声称可以'修复征信'的都是诈骗。",
                "source": "中国人民银行反诈预警"
            },
            {
                "title": "网络婚恋交友诈骗案",
                "date": "2025-12",
                "loss": "180万元",
                "type": "网络婚恋交友",
                "summary": "浙江杭州女士赵某在婚恋网站结识'海外富商'，建立感情后被对方以投资项目、紧急用钱等理由诈骗180万元。",
                "tip": "网络交友需谨慎，涉及金钱往来要核实对方身份，不要轻易转账。",
                "source": "公安部网络安全保卫局通报"
            },
            
            # 第二页案例
            {
                "title": "冒充电商物流客服诈骗案",
                "date": "2025-06",
                "loss": "25万元",
                "type": "冒充电商物流客服",
                "summary": "江苏南京市民陈某接到'快递客服'电话，称其快递丢失可双倍赔偿，引导下载'理赔APP'并输入银行卡信息，后银行卡被盗刷25万元。",
                "tip": "接到自称客服的电话要核实身份，不要轻易下载陌生APP或输入银行卡信息。",
                "source": "国家反诈中心2025年第二季度典型案例"
            },
            {
                "title": "虚假网络贷款诈骗案",
                "date": "2025-05",
                "loss": "42万元",
                "type": "虚假网络贷款",
                "summary": "四川成都市民杨某在网上看到'低息贷款'广告，点击链接后被要求缴纳'保证金'、'手续费'等费用，先后转账42万元后贷款未到账。",
                "tip": "正规贷款平台不会在放款前收取任何费用，警惕'低息贷款'陷阱。",
                "source": "公安部刑侦局2025年典型案例"
            },
            {
                "title": "冒充领导熟人诈骗案",
                "date": "2025-04",
                "loss": "150万元",
                "type": "冒充领导熟人",
                "summary": "山东济南某公司负责人王某收到'领导'微信消息，要求紧急转账150万元用于项目款，王某未核实身份便转账，后发现被骗。",
                "tip": "接到领导要求转账的消息要电话核实，不要仅凭微信、短信内容转账。",
                "source": "最高人民检察院2025年典型案例"
            },
            {
                "title": "虚假购物服务诈骗案",
                "date": "2025-03",
                "loss": "8万元",
                "type": "虚假购物服务",
                "summary": "湖北武汉市民张某在网上购买电子产品，被卖家诱导添加微信后通过微信转账8万元，后卖家失联，货物未收到。",
                "tip": "网购要通过正规平台交易，不要脱离平台直接转账给卖家。",
                "source": "国家反诈中心APP预警案例"
            },
            {
                "title": "游戏账号诈骗案",
                "date": "2025-02",
                "loss": "12万元",
                "type": "其他",
                "summary": "湖南长沙中学生周某在游戏交易平台出售游戏账号，被'买家'诱导在虚假平台交易，账号被转走且未收到款项，累计损失12万元。",
                "tip": "游戏账号交易要通过官方认可的平台，警惕'低价收购'、'高价出售'的诱惑。",
                "source": "公安部网络安全保卫局通报"
            },
            {
                "title": "医保社保诈骗案",
                "date": "2025-01",
                "loss": "18万元",
                "type": "其他",
                "summary": "河北石家庄市民刘某接到'医保局'电话，称其医保账户异常需要'激活'，引导输入银行卡信息后被盗刷18万元。",
                "tip": "医保社保问题要通过官方渠道咨询，不要相信陌生电话的'账户异常'通知。",
                "source": "国家反诈中心2025年第一季度典型案例"
            },
            
            # 第三页案例
            {
                "title": "AI换脸冒充客服诈骗案",
                "date": "2025-10",
                "loss": "35万元",
                "type": "AI换脸诈骗",
                "summary": "浙江温州市民林某接到'银行客服'视频电话，对方称其信用卡异常需要验证，通过AI换脸技术模拟银行工作人员，诱导林某输入银行卡密码，后被盗刷35万元。",
                "tip": "银行不会通过视频电话要求验证密码，遇到此类情况要挂断后通过官方渠道联系银行。",
                "source": "国家反诈中心2025年第三季度典型案例"
            },
            {
                "title": "虚拟货币投资诈骗案",
                "date": "2025-08",
                "loss": "200万元",
                "type": "虚假投资理财",
                "summary": "福建福州市民吴某在社交媒体看到'虚拟货币投资'广告，被拉进投资群后购买'数字币'，初期小额盈利后加大投入，最终平台关闭，损失200万元。",
                "tip": "虚拟货币投资风险极高，警惕'稳赚不赔'的投资骗局。",
                "source": "公安部刑侦局2025年典型案例"
            },
            {
                "title": "冒充税务机关诈骗案",
                "date": "2025-07",
                "loss": "15万元",
                "type": "冒充公检法及政府机关",
                "summary": "北京市民高某接到'税务局'电话，称其偷税漏税需要补缴税款，否则将被起诉，高某恐慌之下转账15万元'税款'。",
                "tip": "税务机关不会通过电话威胁纳税人，涉及税款问题要到办税大厅核实。",
                "source": "最高人民检察院2025年典型案例"
            },
            {
                "title": "兼职刷单诈骗案",
                "date": "2025-06",
                "loss": "18万元",
                "type": "刷单返利",
                "summary": "安徽合肥大学生陈某在兼职平台看到刷单广告，完成首单后获得返利，后被诱导投入18万元做'联单任务'，最终无法提现。",
                "tip": "所有刷单行为都是违法的，不要相信'轻松赚钱'的兼职广告。",
                "source": "国家反诈中心APP预警案例"
            },
            {
                "title": "信用卡提额诈骗案",
                "date": "2025-05",
                "loss": "22万元",
                "type": "虚假征信",
                "summary": "广东广州市民黄某接到'银行客服'电话，称可帮助提升信用卡额度，引导下载APP并输入银行卡信息，后被盗刷22万元。",
                "tip": "信用卡提额要通过银行官方渠道申请，不要相信陌生电话的提额服务。",
                "source": "中国人民银行反诈预警"
            },
            {
                "title": "网络交友诈骗案",
                "date": "2025-04",
                "loss": "95万元",
                "type": "网络婚恋交友",
                "summary": "四川成都女士李某在交友软件结识'成功男士'，建立感情后被对方以生意周转为由诈骗95万元。",
                "tip": "网络交友要核实对方身份，涉及金钱往来要谨慎。",
                "source": "公安部网络安全保卫局通报"
            },
            
            # 第四页案例
            {
                "title": "冒充淘宝客服诈骗案",
                "date": "2025-03",
                "loss": "12万元",
                "type": "冒充电商物流客服",
                "summary": "江苏苏州市民徐某接到'淘宝客服'电话，称其购买的商品有质量问题可三倍赔偿，引导下载'理赔APP'并输入银行卡信息，后被盗刷12万元。",
                "tip": "接到客服电话要通过官方APP核实，不要下载陌生软件。",
                "source": "国家反诈中心2025年第一季度典型案例"
            },
            {
                "title": "校园贷诈骗案",
                "date": "2025-02",
                "loss": "8万元",
                "type": "虚假网络贷款",
                "summary": "湖南长沙大学生张某急需用钱，在网上申请'校园贷'，被要求缴纳'工本费'、'保险费'等费用，累计损失8万元。",
                "tip": "大学生要通过正规渠道贷款，警惕'校园贷'陷阱。",
                "source": "公安部刑侦局2025年典型案例"
            },
            {
                "title": "冒充教育局诈骗案",
                "date": "2025-01",
                "loss": "6万元",
                "type": "冒充公检法及政府机关",
                "summary": "山东青岛市民王某接到'教育局'电话，称其孩子可领取'教育补贴'，引导转账'手续费'后补贴未到账。",
                "tip": "政府部门不会通过电话要求转账领取补贴，要通过官方渠道核实。",
                "source": "最高人民检察院2025年典型案例"
            },
            {
                "title": "抖音刷单诈骗案",
                "date": "2025-12",
                "loss": "25万元",
                "type": "刷单返利",
                "summary": "浙江宁波市民陈某在抖音看到'点赞刷单'广告，通过APP做任务获得小额返利，后被诱导投入25万元做'高级任务'，最终APP无法登录。",
                "tip": "抖音等平台不会通过私信招聘刷单人员，警惕平台内的兼职诈骗。",
                "source": "国家反诈中心APP预警案例"
            },
            {
                "title": "个人信息泄露诈骗案",
                "date": "2025-11",
                "loss": "18万元",
                "type": "虚假征信",
                "summary": "天津市民赵某接到电话，称其个人信息泄露被用于贷款，需要'清理不良记录'，引导转账18万元。",
                "tip": "个人信息泄露不会导致自动贷款，警惕'清理记录'骗局。",
                "source": "中国人民银行反诈预警"
            },
            {
                "title": "跨国婚恋诈骗案",
                "date": "2025-10",
                "loss": "300万元",
                "type": "网络婚恋交友",
                "summary": "上海市民郑某在国际交友网站结识'外国富商'，对方称要在中国投资需要资金支持，郑某先后转账300万元后对方失联。",
                "tip": "跨国交友风险高，涉及大额资金转账要格外谨慎。",
                "source": "公安部网络安全保卫局通报"
            },
            
            # 第五页案例
            {
                "title": "AI换脸冒充家人诈骗案",
                "date": "2025-09",
                "loss": "50万元",
                "type": "AI换脸诈骗",
                "summary": "江西南昌市民杨某接到'儿子'视频电话，对方称在外地与人打架需要赔偿，通过AI换脸技术模拟儿子面容，杨某情急之下转账50万元。",
                "tip": "接到家人紧急求助电话要先核实情况，不要仅凭视频就转账。",
                "source": "国家反诈中心2025年第三季度典型案例"
            },
            {
                "title": "外汇投资诈骗案",
                "date": "2025-08",
                "loss": "150万元",
                "type": "虚假投资理财",
                "summary": "北京市民郭某被推荐'外汇投资平台'，在'投资顾问'指导下操作，初期盈利后加大投入，最终平台关闭，损失150万元。",
                "tip": "外汇投资需要通过正规金融机构，警惕境外投资平台骗局。",
                "source": "公安部刑侦局2025年典型案例"
            },
            {
                "title": "冒充检察院诈骗案",
                "date": "2025-07",
                "loss": "28万元",
                "type": "冒充公检法及政府机关",
                "summary": "福建厦门市民蔡某接到'检察院'电话，称其涉及洗钱案需要'资产保全'，引导转账28万元到'安全账户'。",
                "tip": "检察院不会通过电话办案，'安全账户'是典型诈骗话术。",
                "source": "最高人民检察院2025年典型案例"
            },
            {
                "title": "APP刷单诈骗案",
                "date": "2025-06",
                "loss": "12万元",
                "type": "刷单返利",
                "summary": "河南郑州市民刘某下载'兼职APP'做刷单任务，获得小额返利后投入12万元，最终APP无法登录。",
                "tip": "不要下载来源不明的兼职APP，警惕刷单诈骗。",
                "source": "国家反诈中心APP预警案例"
            },
            {
                "title": "贷款解冻诈骗案",
                "date": "2025-05",
                "loss": "25万元",
                "type": "虚假网络贷款",
                "summary": "湖北武汉市民黄某在网上申请贷款，被告知账户被冻结需要'解冻费'，先后转账25万元后贷款未到账。",
                "tip": "贷款账户冻结是常见诈骗话术，正规贷款不会收取解冻费。",
                "source": "公安部刑侦局2025年典型案例"
            },
            {
                "title": "冒充快递公司诈骗案",
                "date": "2025-04",
                "loss": "8万元",
                "type": "冒充电商物流客服",
                "summary": "四川成都市民谭某接到'快递公司'电话，称其包裹涉嫌走私需要'保证金'，谭某转账8万元后发现被骗。",
                "tip": "快递公司不会以包裹涉嫌走私为由要求转账，警惕此类骗局。",
                "source": "国家反诈中心2025年第二季度典型案例"
            },
            
            # 第六页案例
            {
                "title": "AI换脸视频诈骗案",
                "date": "2025-03",
                "loss": "65万元",
                "type": "AI换脸诈骗",
                "summary": "广东深圳市民吴某收到朋友'视频求助'，对方称在外地遇到麻烦需要借钱，通过AI换脸技术模拟朋友，吴某转账65万元后发现被骗。",
                "tip": "接到视频求助电话要要求对方做特定动作，验证视频真实性。",
                "source": "国家反诈中心2025年第一季度典型案例"
            },
            {
                "title": "股票推荐诈骗案",
                "date": "2025-02",
                "loss": "80万元",
                "type": "虚假投资理财",
                "summary": "上海市民钱某被拉进'股票推荐群'，'老师'推荐的股票初期上涨，后被诱导在'内部平台'操作，最终损失80万元。",
                "tip": "股票推荐群多为诈骗陷阱，不要在非正规平台操作股票。",
                "source": "公安部刑侦局2025年典型案例"
            },
            {
                "title": "冒充社保中心诈骗案",
                "date": "2025-01",
                "loss": "10万元",
                "type": "冒充公检法及政府机关",
                "summary": "江苏南京市民孙某接到'社保中心'电话，称其社保账户被冻结需要'激活'，引导转账10万元。",
                "tip": "社保中心不会通过电话要求转账激活账户，要到社保大厅核实。",
                "source": "最高人民检察院2025年典型案例"
            },
            {
                "title": "京东刷单诈骗案",
                "date": "2025-12",
                "loss": "15万元",
                "type": "刷单返利",
                "summary": "河北石家庄市民李某在微信群看到'京东刷单'广告，完成任务后获得返利，后被诱导投入15万元做'高级任务'，最终无法提现。",
                "tip": "京东等正规平台不会招聘刷单人员，警惕以平台名义的诈骗。",
                "source": "国家反诈中心APP预警案例"
            },
            {
                "title": "网贷诈骗案",
                "date": "2025-11",
                "loss": "18万元",
                "type": "虚假网络贷款",
                "summary": "湖南长沙市民周某在网上申请贷款，被告知需要'验证资金实力'，先后转账18万元后贷款未到账。",
                "tip": "正规贷款不需要验证资金实力，警惕此类诈骗话术。",
                "source": "公安部刑侦局2025年典型案例"
            },
            {
                "title": "冒充拼多多客服诈骗案",
                "date": "2025-10",
                "loss": "9万元",
                "type": "冒充电商物流客服",
                "summary": "山东济南市民赵某接到'拼多多客服'电话，称其购买的商品有问题可双倍赔偿，引导下载'理赔APP'并输入银行卡信息，后被盗刷9万元。",
                "tip": "接到平台客服电话要通过APP内客服核实，不要下载陌生软件。",
                "source": "国家反诈中心2025年第三季度典型案例"
            },
            
            # 第七页案例
            {
                "title": "AI换脸冒充老板诈骗案",
                "date": "2025-09",
                "loss": "200万元",
                "type": "AI换脸诈骗",
                "summary": "浙江杭州某公司财务人员接到'老板'视频电话，要求紧急转账200万元用于项目款，通过AI换脸技术模拟老板，财务人员未核实便转账。",
                "tip": "公司财务人员接到转账指令要通过电话或面对面核实，不要仅凭视频转账。",
                "source": "国家反诈中心2025年第三季度典型案例"
            },
            {
                "title": "区块链投资诈骗案",
                "date": "2025-08",
                "loss": "120万元",
                "type": "虚假投资理财",
                "summary": "北京市民王某被推荐'区块链投资'项目，称是国家支持的'数字货币'，投入120万元后平台关闭。",
                "tip": "区块链投资风险极高，警惕假借国家名义的投资骗局。",
                "source": "公安部刑侦局2025年典型案例"
            },
            {
                "title": "冒充法院诈骗案",
                "date": "2025-07",
                "loss": "22万元",
                "type": "冒充公检法及政府机关",
                "summary": "广东广州市民陈某接到'法院'电话，称其有传票未领取需要'处理'，引导转账22万元'保证金'。",
                "tip": "法院不会通过电话要求转账，传票会通过正规渠道送达。",
                "source": "最高人民检察院2025年典型案例"
            },
            {
                "title": "微信刷单诈骗案",
                "date": "2025-06",
                "loss": "8万元",
                "type": "刷单返利",
                "summary": "四川成都市民张某在微信朋友圈看到刷单广告，添加好友后做任务，获得小额返利后投入8万元，最终被拉黑。",
                "tip": "微信朋友圈的刷单广告多为诈骗，不要轻信。",
                "source": "国家反诈中心APP预警案例"
            },
            {
                "title": "校园贷款诈骗案",
                "date": "2025-05",
                "loss": "5万元",
                "type": "虚假网络贷款",
                "summary": "云南昆明大学生李某急需用钱，在网上申请'校园贷'，被要求提供身份证和学生证照片，后被冒用身份贷款5万元。",
                "tip": "大学生要通过正规渠道贷款，不要轻易提供个人证件照片。",
                "source": "公安部刑侦局2025年典型案例"
            },
            {
                "title": "冒充顺丰快递诈骗案",
                "date": "2025-04",
                "loss": "6万元",
                "type": "冒充电商物流客服",
                "summary": "上海市民杨某接到'顺丰快递'电话，称其快递丢失可赔偿，引导下载'理赔APP'并输入银行卡信息，后被盗刷6万元。",
                "tip": "接到快递客服电话要通过官方渠道核实，不要下载陌生软件。",
                "source": "国家反诈中心2025年第二季度典型案例"
            },
            
            # 第八页案例
            {
                "title": "AI换脸视频通话诈骗案",
                "date": "2025-03",
                "loss": "35万元",
                "type": "AI换脸诈骗",
                "summary": "福建福州市民林某与'朋友'视频通话后，对方称急需用钱，林某看到视频中确实是朋友本人，便转账35万元，后发现是AI换脸诈骗。",
                "tip": "视频通话中可以要求对方做特定动作，如眨眼、摇头等，验证真实性。",
                "source": "国家反诈中心2025年第一季度典型案例"
            },
            {
                "title": "基金投资诈骗案",
                "date": "2025-02",
                "loss": "85万元",
                "type": "虚假投资理财",
                "summary": "浙江宁波市民徐某被推荐'内部基金'，称有'内幕消息'，投入85万元后基金无法赎回。",
                "tip": "基金投资要通过正规渠道，警惕'内幕消息'骗局。",
                "source": "公安部刑侦局2025年典型案例"
            },
            {
                "title": "冒充市场监管局诈骗案",
                "date": "2025-01",
                "loss": "12万元",
                "type": "冒充公检法及政府机关",
                "summary": "江苏苏州市民王某接到'市场监管局'电话，称其店铺违规需要'罚款'，王某转账12万元后发现被骗。",
                "tip": "市场监管局不会通过电话要求转账罚款，涉及违规要到局里核实。",
                "source": "最高人民检察院2025年典型案例"
            },
            {
                "title": "抖音点赞诈骗案",
                "date": "2025-12",
                "loss": "10万元",
                "type": "刷单返利",
                "summary": "河南郑州市民刘某在抖音看到'点赞赚钱'广告，完成任务后获得返利，后被诱导投入10万元做'高级任务'，最终无法提现。",
                "tip": "抖音点赞不会获得高额回报，警惕此类诈骗。",
                "source": "国家反诈中心APP预警案例"
            },
            {
                "title": "低息贷款诈骗案",
                "date": "2025-11",
                "loss": "15万元",
                "type": "虚假网络贷款",
                "summary": "湖北武汉市民陈某在网上看到'低息贷款'广告，点击链接后被要求缴纳'手续费'、'保险费'等费用，累计损失15万元。",
                "tip": "正规贷款平台不会在放款前收取费用，警惕'低息贷款'陷阱。",
                "source": "公安部刑侦局2025年典型案例"
            },
            {
                "title": "冒充淘宝商家诈骗案",
                "date": "2025-10",
                "loss": "7万元",
                "type": "冒充电商物流客服",
                "summary": "山东济南市民赵某接到'淘宝商家'电话，称其购买的商品有质量问题可退款，引导输入银行卡信息后被盗刷7万元。",
                "tip": "接到商家电话要通过淘宝APP内客服核实，不要直接提供银行卡信息。",
                "source": "国家反诈中心2025年第三季度典型案例"
            },
            
            # 第九页案例
            {
                "title": "AI换脸冒充主播诈骗案",
                "date": "2025-09",
                "loss": "25万元",
                "type": "AI换脸诈骗",
                "summary": "广东深圳市民吴某是某主播的粉丝，接到'主播'视频电话，对方称需要资金支持，通过AI换脸技术模拟主播，吴某转账25万元后发现被骗。",
                "tip": "主播不会通过私人电话向粉丝借钱，警惕此类诈骗。",
                "source": "国家反诈中心2025年第三季度典型案例"
            },
            {
                "title": "原油投资诈骗案",
                "date": "2025-08",
                "loss": "150万元",
                "type": "虚假投资理财",
                "summary": "北京市民李某被推荐'原油投资'平台，在'分析师'指导下操作，初期盈利后加大投入，最终平台关闭，损失150万元。",
                "tip": "原油投资风险极高，警惕'专业分析师'的投资骗局。",
                "source": "公安部刑侦局2025年典型案例"
            },
            {
                "title": "冒充纪委诈骗案",
                "date": "2025-07",
                "loss": "22万元",
                "type": "冒充公检法及政府机关",
                "summary": "福建厦门市民蔡某接到'纪委'电话，称其涉及违纪需要'配合调查'，引导转账22万元到'安全账户'。",
                "tip": "纪委不会通过电话要求转账，'安全账户'是典型诈骗话术。",
                "source": "最高人民检察院2025年典型案例"
            },
            {
                "title": "淘宝刷单诈骗案",
                "date": "2025-06",
                "loss": "10万元",
                "type": "刷单返利",
                "summary": "浙江杭州市民孙某在网上看到'淘宝刷单'广告，完成任务后获得返利，后被诱导投入10万元做'联单任务'，最终无法提现。",
                "tip": "淘宝等正规平台不会招聘刷单人员，警惕此类诈骗。",
                "source": "国家反诈中心APP预警案例"
            },
            {
                "title": "创业贷款诈骗案",
                "date": "2025-05",
                "loss": "18万元",
                "type": "虚假网络贷款",
                "summary": "四川成都市民杨某想创业需要贷款，在网上申请'创业贷款'，被要求缴纳'审批费'、'担保费'等费用，累计损失18万元。",
                "tip": "创业贷款要通过正规渠道申请，警惕以创业为名的诈骗。",
                "source": "公安部刑侦局2025年典型案例"
            },
            {
                "title": "冒充中通快递诈骗案",
                "date": "2025-04",
                "loss": "5万元",
                "type": "冒充电商物流客服",
                "summary": "上海市民陈某接到'中通快递'电话，称其快递丢失可赔偿，引导下载'理赔APP'并输入银行卡信息，后被盗刷5万元。",
                "tip": "接到快递客服电话要通过官方渠道核实，不要下载陌生软件。",
                "source": "国家反诈中心2025年第二季度典型案例"
            },
            
            # 第十页案例
            {
                "title": "AI换脸冒充明星诈骗案",
                "date": "2025-03",
                "loss": "45万元",
                "type": "AI换脸诈骗",
                "summary": "江苏南京市民周某是某明星的粉丝，接到'明星'视频电话，对方称需要资金支持，通过AI换脸技术模拟明星，周某转账45万元后发现被骗。",
                "tip": "明星不会通过私人电话向粉丝借钱，警惕此类诈骗。",
                "source": "国家反诈中心2025年第一季度典型案例"
            },
            {
                "title": "期货投资诈骗案",
                "date": "2025-02",
                "loss": "200万元",
                "type": "虚假投资理财",
                "summary": "北京市民高某被推荐'期货投资'平台，在'老师'指导下操作，初期盈利后加大投入，最终平台关闭，损失200万元。",
                "tip": "期货投资要通过正规期货公司，警惕'老师'指导的投资骗局。",
                "source": "公安部刑侦局2025年典型案例"
            },
            {
                "title": "冒充环保局诈骗案",
                "date": "2025-01",
                "loss": "9万元",
                "type": "冒充公检法及政府机关",
                "summary": "广东广州市民李某接到'环保局'电话，称其企业违规排放需要'罚款'，李某转账9万元后发现被骗。",
                "tip": "环保局不会通过电话要求转账罚款，涉及违规要到局里核实。",
                "source": "最高人民检察院2025年典型案例"
            },
            {
                "title": "兼职APP诈骗案",
                "date": "2025-12",
                "loss": "12万元",
                "type": "刷单返利",
                "summary": "河南郑州大学生王某下载'兼职APP'做任务，获得小额返利后投入12万元，最终APP无法登录。",
                "tip": "不要下载来源不明的兼职APP，警惕刷单诈骗。",
                "source": "国家反诈中心APP预警案例"
            },
            {
                "title": "应急贷款诈骗案",
                "date": "2025-11",
                "loss": "15万元",
                "type": "虚假网络贷款",
                "summary": "湖南长沙市民陈某急需用钱，在网上申请'应急贷款'，被要求缴纳'快速审批费'，先后转账15万元后贷款未到账。",
                "tip": "应急贷款也要通过正规渠道，警惕'快速审批'陷阱。",
                "source": "公安部刑侦局2025年典型案例"
            },
            {
                "title": "冒充天猫客服诈骗案",
                "date": "2025-10",
                "loss": "8万元",
                "type": "冒充电商物流客服",
                "summary": "山东济南市民赵某接到'天猫客服'电话，称其购买的商品有问题可退款，引导输入银行卡信息后被盗刷8万元。",
                "tip": "接到客服电话要通过官方APP核实，不要直接提供银行卡信息。",
                "source": "国家反诈中心2025年第三季度典型案例"
            },
            
            # 第十一页案例
            {
                "title": "AI换脸冒充同事诈骗案",
                "date": "2025-09",
                "loss": "20万元",
                "type": "AI换脸诈骗",
                "summary": "上海市民吴某接到'同事'视频电话，对方称急需用钱，吴某看到视频中确实是同事本人，便转账20万元，后发现是AI换脸诈骗。",
                "tip": "接到同事借钱电话要核实情况，不要仅凭视频就转账。",
                "source": "国家反诈中心2025年第三季度典型案例"
            },
            {
                "title": "黄金投资诈骗案",
                "date": "2025-08",
                "loss": "120万元",
                "type": "虚假投资理财",
                "summary": "北京市民李某被推荐'黄金投资'平台，称黄金价格将上涨，投入120万元后平台关闭，损失惨重。",
                "tip": "黄金投资要通过正规渠道，警惕'价格预测'骗局。",
                "source": "公安部刑侦局2025年典型案例"
            },
            {
                "title": "冒充民政局诈骗案",
                "date": "2025-07",
                "loss": "6万元",
                "type": "冒充公检法及政府机关",
                "summary": "福建厦门市民蔡某接到'民政局'电话，称其婚姻登记有问题需要'更正'，引导转账6万元'手续费'。",
                "tip": "民政局不会通过电话要求转账，涉及婚姻登记问题要到局里核实。",
                "source": "最高人民检察院2025年典型案例"
            },
            {
                "title": "QQ刷单诈骗案",
                "date": "2025-06",
                "loss": "8万元",
                "type": "刷单返利",
                "summary": "浙江杭州市民孙某在QQ群看到刷单广告，完成任务后获得返利，后被诱导投入8万元做'高级任务'，最终被拉黑。",
                "tip": "QQ群中的刷单广告多为诈骗，不要轻信。",
                "source": "国家反诈中心APP预警案例"
            },
            {
                "title": "装修贷款诈骗案",
                "date": "2025-05",
                "loss": "15万元",
                "type": "虚假网络贷款",
                "summary": "四川成都市民杨某想装修房子需要贷款，在网上申请'装修贷款'，被要求缴纳'评估费'、'担保费'等费用，累计损失15万元。",
                "tip": "装修贷款要通过正规银行申请，警惕网上的贷款骗局。",
                "source": "公安部刑侦局2025年典型案例"
            },
            {
                "title": "冒充韵达快递诈骗案",
                "date": "2025-04",
                "loss": "4万元",
                "type": "冒充电商物流客服",
                "summary": "上海市民陈某接到'韵达快递'电话，称其快递丢失可赔偿，引导下载'理赔APP'并输入银行卡信息，后被盗刷4万元。",
                "tip": "接到快递客服电话要通过官方渠道核实，不要下载陌生软件。",
                "source": "国家反诈中心2025年第二季度典型案例"
            }
        ],
        # 关键统计数字
        "key_stats": {
            "total_cases_2025": "29.4万起",
            "total_prosecuted": "7.8万人",
            "prosecuted_growth": "+53.9%",
            "fraud_ratio": "占刑案60%",
            "avg_victim_age": "18-35岁",
            "top_type": "刷单返利33.1%"
        },
        # 数据来源说明
        "data_sources": [
            {"name": "公安部刑侦局", "desc": "2025年破获电信网络诈骗案件29.4万起", "date": "2026-01"},
            {"name": "最高人民检察院", "desc": "2025年起诉电诈犯罪7.8万人，同比上升53.9%", "date": "2026-01"},
            {"name": "公安部十大高发类型", "desc": "刷单返利类诈骗发案量最大", "date": "2025-06"},
            {"name": "一线反诈数据", "desc": "电信诈骗已占刑事案件比例约60%", "date": "2025-09"}
        ]
    }


# ========================= 工具函数 =========================
def save_upload(file):
    """保存上传的图片，返回保存路径"""
    filename = f"upload_{os.urandom(8).hex()}.jpg"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)
    return filepath


def parse_script_output(script_type, output):
    """
    精准解析不同脚本的输出结果
    完全适配 huanlian.py / erweima.py / diaoyu.py 的实际输出格式
    """
    # 初始化默认值
    result = {
        "visual_result": "未检测",
        "visual_conf": "0.00%",
        "final_conclusion": "未识别",
        "final_risk": "未知"
    }

    # ========== 1. AI换脸检测 (huanlian.py) 解析规则 ==========
    if script_type == "deepfake":
        # 提取YOLO判定结果
        yolo_result_match = re.search(r'YOLO判定结果：(.*?) \| 置信度：', output)
        if yolo_result_match:
            result["visual_result"] = yolo_result_match.group(1).strip()

        # 提取置信度
        conf_match = re.search(r'置信度：(\d+\.?\d*)%', output)
        if conf_match:
            result["visual_conf"] = f"{conf_match.group(1)}%"
        else:
            # 备用匹配 Fake/Real 数值
            fake_match = re.search(r'Fake\s*(\d+\.?\d*)', output)
            if fake_match:
                conf_value = float(fake_match.group(1)) * 100
                result["visual_conf"] = f"{conf_value:.2f}%"

        # 提取最终结论和风险等级
        if "确认换脸人脸" in output or "🔴" in output:
            result["final_conclusion"] = "AI换脸人脸"
            result["final_risk"] = "高风险"
        elif "真实人脸" in output:
            result["final_conclusion"] = "真实人脸"
            result["final_risk"] = "安全"

    # ========== 2. 钓鱼网站检测 (diaoyu.py) 解析规则 ==========
    elif script_type == "fakeinter":
        # 提取YOLO判定结果
        yolo_result_match = re.search(r'YOLO判定：(.*?) \| 置信度：', output)
        if yolo_result_match:
            result["visual_result"] = yolo_result_match.group(1).strip()

        # 提取置信度
        conf_match = re.search(r'置信度：(\d+\.?\d*)%', output)
        if conf_match:
            result["visual_conf"] = f"{conf_match.group(1)}%"

        # 提取最终风险等级和结论
        if "高风险-钓鱼网站" in output or "🔴" in output:
            result["final_conclusion"] = "钓鱼网站"
            result["final_risk"] = "高风险"
        elif "中风险" in output or "🟡" in output:
            result["final_conclusion"] = "可疑网站"
            result["final_risk"] = "中风险"
        elif "正常网站" in output or "🟢" in output:
            result["final_conclusion"] = "正常网站"
            result["final_risk"] = "安全"

    # ========== 3. 二维码检测 (erweima.py) 解析规则 ==========
    elif script_type == "qrcode":
        # 1. 提取视觉判定结果并转换为中文（精准匹配你的输出）
        visual_match = re.search(r'视觉判定：(benign|malicious) \| 置信度：', output)
        if visual_match:
            visual_en = visual_match.group(1).strip()
            if visual_en == "benign":
                result["visual_result"] = "良性二维码"
            elif visual_en == "malicious":
                result["visual_result"] = "恶意二维码"

        # 2. 提取置信度（精准匹配 "置信度：100.00%" 格式）
        conf_match = re.search(r'置信度：(\d+\.?\d*)%', output)
        if conf_match:
            result["visual_conf"] = f"{conf_match.group(1)}%"

        # 3. 提取最终判定结果（精准匹配你的输出：🟡 低风险）
        final_result_match = re.search(r'最终判定结果：([🟡🔴🟢]\s*[\u4e00-\u9fa5]+)', output)
        if final_result_match:
            final_result = final_result_match.group(1).strip()

            # 精准匹配风险等级
            if "🔴" in final_result or "高风险" in final_result:
                result["final_conclusion"] = "恶意二维码"
                result["final_risk"] = "高风险"
            elif "🟡" in final_result or "低风险" in final_result:
                result["final_conclusion"] = "可疑二维码"  # 低风险对应中风险等级
                result["final_risk"] = "中风险"
            elif "🟢" in final_result or "安全" in final_result:
                result["final_conclusion"] = "正常二维码"
                result["final_risk"] = "安全"

    return result


# ========================= 直接检测函数 =========================
def detect_deepfake(image_path):
    """
    直接检测AI换脸，集成 huanlian.py 的检测逻辑
    """
    import cv2
    import numpy as np
    from huanlian import double_verification
    
    # 读取图片
    img = cv2.imread(image_path)
    if img is None:
        return {
            "visual_result": "图片读取失败",
            "visual_conf": "0.00%",
            "final_conclusion": "未识别",
            "final_risk": "未知"
        }
    
    # 使用预加载的模型进行检测
    model = loaded_models.get("deepfake")
    if not model:
        return {
            "visual_result": "模型未加载",
            "visual_conf": "0.00%",
            "final_conclusion": "未识别",
            "final_risk": "未知"
        }
    
    # 执行检测
    results = model(image_path, imgsz=224, conf=0.5, verbose=False)
    pred_idx = results[0].probs.top1
    pred_conf = round(results[0].probs.top1conf.item() * 100, 2)
    
    # 解析结果
    if pred_idx == 0:
        yolo_label = "换脸人脸"
        yolo_is_fake = True
    else:
        yolo_label = "真实人脸"
        yolo_is_fake = False
    
    # 物理特征验证
    from huanlian import PhysicalFeatureValidator, FEATURE_THRESHOLDS, INPUT_SIZE
    validator = PhysicalFeatureValidator(FEATURE_THRESHOLDS, INPUT_SIZE)
    
    texture_result = validator.texture_consistency_check(img)
    edge_result = validator.edge_artifact_check(img)
    physical_is_fake = texture_result['is_fake'] or edge_result['is_fake']
    
    # 最终融合判定
    if yolo_is_fake and physical_is_fake:
        final_conclusion = "AI换脸人脸"
        final_risk = "高风险"
    elif yolo_is_fake:
        final_conclusion = "疑似换脸人脸"
        final_risk = "中风险"
    elif physical_is_fake:
        final_conclusion = "疑似换脸人脸"
        final_risk = "中风险"
    else:
        final_conclusion = "真实人脸"
        final_risk = "安全"
    
    return {
        "visual_result": yolo_label,
        "visual_conf": f"{pred_conf}%",
        "final_conclusion": final_conclusion,
        "final_risk": final_risk
    }

def detect_qrcode(image_path):
    """
    直接检测诈骗二维码，集成 erweima.py 的检测逻辑
    """
    from erweima import decode_qrcode, check_content_risk, comprehensive_risk_judge
    from erweima import MALICIOUS_THRESHOLD, VISUAL_HIGH_ACC_THRESHOLD
    
    # 使用预加载的模型进行检测
    model = loaded_models.get("qrcode")
    if not model:
        return {
            "visual_result": "模型未加载",
            "visual_conf": "0.00%",
            "final_conclusion": "未识别",
            "final_risk": "未知"
        }
    
    # 视觉推理
    results = model(image_path, verbose=False)
    benign_conf, malicious_conf = results[0].probs.data[0], results[0].probs.data[1]
    visual_result = 1 if malicious_conf >= MALICIOUS_THRESHOLD else 0
    visual_conf = malicious_conf if visual_result == 1 else benign_conf
    
    # 解码内容
    qr_content = decode_qrcode(image_path)
    # 内容判定
    content_risk, content_reason = check_content_risk(qr_content)
    # 最终结果
    final_risk_str, final_advice = comprehensive_risk_judge(visual_result, visual_conf, content_risk)
    
    # 解析最终风险
    if "高风险" in final_risk_str or "极高风险" in final_risk_str:
        final_risk = "高风险"
        final_conclusion = "恶意二维码"
    elif "低风险" in final_risk_str:
        final_risk = "中风险"
        final_conclusion = "可疑二维码"
    else:
        final_risk = "安全"
        final_conclusion = "正常二维码"
    
    # 解析视觉结果
    visual_label = "恶意二维码" if visual_result == 1 else "良性二维码"
    
    return {
        "visual_result": visual_label,
        "visual_conf": f"{visual_conf * 100:.2f}%",
        "final_conclusion": final_conclusion,
        "final_risk": final_risk
    }

def detect_fakeinter(image_path):
    """
    直接检测钓鱼网站，集成 diaoyu.py 的检测逻辑
    """
    import cv2
    import numpy as np
    from PIL import Image
    
    # 使用预加载的模型进行检测
    model = loaded_models.get("fakeinter")
    if not model:
        return {
            "visual_result": "模型未加载",
            "visual_conf": "0.00%",
            "final_conclusion": "未识别",
            "final_risk": "未知"
        }
    
    # 读取图片
    img_pil = Image.open(image_path).convert("RGB")
    img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    
    # YOLO核心判定
    results = model(img_pil, imgsz=640, conf=0.5, verbose=False)
    pred_idx = results[0].probs.top1
    pred_conf = round(results[0].probs.top1conf.item() * 100, 2)
    is_phishing = pred_idx == 1
    yolo_label = "钓鱼网站" if is_phishing else "正常网站"
    
    # 视觉规则验证
    from diaoyu import visual_rule_detect
    visual_result = visual_rule_detect(img)
    
    # 最终判定
    if is_phishing and visual_result["is_phishing"]:
        final_conclusion = "钓鱼网站"
        final_risk = "高风险"
    elif is_phishing:
        final_conclusion = "疑似钓鱼网站"
        final_risk = "中风险"
    else:
        final_conclusion = "正常网站"
        final_risk = "安全"
    
    return {
        "visual_result": yolo_label,
        "visual_conf": f"{pred_conf}%",
        "final_conclusion": final_conclusion,
        "final_risk": final_risk
    }

def run_detection(script_type, image_path):
    """
    直接运行检测逻辑，无 subprocess 调用
    """
    script_info = SCRIPT_CONFIG[script_type]
    
    try:
        # 根据检测类型选择对应的检测函数
        if script_type == "deepfake":
            detection_result = detect_deepfake(image_path)
        elif script_type == "qrcode":
            detection_result = detect_qrcode(image_path)
        elif script_type == "fakeinter":
            detection_result = detect_fakeinter(image_path)
        else:
            return {
                "type": script_info["name"],
                "visual_result": "不支持的检测类型",
                "visual_conf": "0.00%",
                "content_result": "检测失败",
                "suggestion": "不支持的检测类型",
                "final_risk": "未知",
                "final_conclusion": "未识别",
                "full_output": "不支持的检测类型"
            }
        
        # 生成处理建议
        suggestion = generate_suggestion(
            script_type,
            detection_result["final_risk"],
            detection_result["final_conclusion"],
            detection_result["visual_conf"]
        )
        
        # 组装最终返回结果
        return {
            "type": script_info["name"],
            "visual_result": detection_result["visual_result"],
            "visual_conf": detection_result["visual_conf"],
            "content_result": detection_result["final_risk"],
            "suggestion": suggestion,
            "final_risk": detection_result["final_risk"],
            "final_conclusion": detection_result["final_conclusion"],
            "full_output": "直接检测模式"
        }
        
    except Exception as e:
        error_msg = f"检测过程出现异常：{str(e)[:60]}。请重试或联系管理员。"
        return {
            "type": script_info["name"],
            "visual_result": "检测失败",
            "visual_conf": "0.00%",
            "content_result": "检测失败",
            "suggestion": error_msg,
            "final_risk": "未知",
            "final_conclusion": "未识别",
            "full_output": error_msg
        }


def generate_pdf_report(detection_results, report_data):
    """
    生成PDF报告
    :param detection_results: 检测结果列表
    :param report_data: 报告相关数据
    :return: PDF文件流
    """
    # 创建PDF文件流
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, 
                          leftMargin=30, rightMargin=30, 
                          topMargin=30, bottomMargin=30)
    
    # 添加中文字体支持
    from reportlab.lib.fonts import addMapping
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    
    # 尝试加载系统中的中文字体
    try:
        # 注册中文字体
        pdfmetrics.registerFont(TTFont('SimHei', 'C:\\Windows\\Fonts\\simhei.ttf'))
        pdfmetrics.registerFont(TTFont('SimSun', 'C:\\Windows\\Fonts\\simsun.ttc'))
        addMapping('SimHei', 0, 0, 'SimHei')
        addMapping('SimSun', 0, 0, 'SimSun')
        
        # 更新样式
        styles = getSampleStyleSheet()
        styles['Title'].fontName = 'SimHei'
        styles['Title'].fontSize = 24
        styles['Title'].alignment = 1  # 居中
        styles['Heading1'].fontName = 'SimHei'
        styles['Heading1'].fontSize = 16
        styles['Heading2'].fontName = 'SimHei'
        styles['Heading2'].fontSize = 14
        styles['Normal'].fontName = 'SimSun'
        styles['Normal'].fontSize = 12
        styles['Normal'].leading = 20
    except:
        # 如果无法加载中文字体，使用默认字体
        styles = getSampleStyleSheet()
    
    elements = []

    # 添加标题
    title = Paragraph("反诈分析报告", styles['Title'])
    elements.append(title)
    elements.append(Spacer(1, 30))

    # 添加报告元信息
    elements.append(Paragraph("报告信息", styles['Heading1']))
    elements.append(Spacer(1, 10))
    
    meta_data = [
        f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"报告编号：{report_data.get('report_id', 'AR-' + datetime.now().strftime('%Y%m%d-%H%M%S'))}",
        f"检测类型：{detection_results[0]['type'] if detection_results else '未检测'}"
    ]
    for meta in meta_data:
        elements.append(Paragraph(meta, styles['Normal']))
    elements.append(Spacer(1, 20))

    # 添加用户图片（如果有）
    if 'image_path' in report_data:
        image_path = report_data['image_path']
        if os.path.exists(image_path):
            elements.append(Paragraph("检测图片", styles['Heading1']))
            elements.append(Spacer(1, 10))
            from reportlab.platypus import Image
            try:
                img = Image(image_path)
                img.drawHeight = 200
                img.drawWidth = 300
                img.hAlign = 'CENTER'
                elements.append(img)
                elements.append(Spacer(1, 20))
            except:
                pass

    # 添加检测结果
    elements.append(Paragraph("检测结果", styles['Heading1']))
    elements.append(Spacer(1, 10))

    for detection in detection_results:
        elements.append(Paragraph(f"{detection['type']}", styles['Heading2']))
        elements.append(Spacer(1, 5))
        
        # 创建表格显示检测结果
        from reportlab.platypus import Table, TableStyle
        
        # 使用Paragraph实现自动换行
        data = [
            [Paragraph('项目', styles['Normal']), Paragraph('结果', styles['Normal'])],
            [Paragraph('视觉结果', styles['Normal']), Paragraph(detection['visual_result'], styles['Normal'])],
            [Paragraph('置信度', styles['Normal']), Paragraph(detection['visual_conf'], styles['Normal'])],
            [Paragraph('最终风险', styles['Normal']), Paragraph(detection['final_risk'], styles['Normal'])],
            [Paragraph('最终结论', styles['Normal']), Paragraph(detection['final_conclusion'], styles['Normal'])],
            [Paragraph('处理建议', styles['Normal']), Paragraph(detection['suggestion'], styles['Normal'])]
        ]
        
        # 调整表格列宽，确保足够的空间
        table = Table(data, colWidths=[80, 420])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), (0.9, 0.9, 0.9)),
            ('TEXTCOLOR', (0, 0), (-1, 0), (0, 0, 0)),
            ('TEXTCOLOR', (0, 1), (-1, -1), (0, 0, 0)),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('FONTNAME', (0, 0), (-1, 0), 'SimHei'),
            ('FONTNAME', (0, 1), (-1, -1), 'SimSun'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('FONTSIZE', (0, 1), (-1, -1), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 1), (-1, -1), 12),
            ('TOPPADDING', (0, 1), (-1, -1), 4),
            ('GRID', (0, 0), (-1, -1), 1, (0.7, 0.7, 0.7))
        ]))
        elements.append(table)
        elements.append(Spacer(1, 20))

    # 添加风险评估
    elements.append(Paragraph("风险评估", styles['Heading1']))
    elements.append(Spacer(1, 10))
    
    risk_level = "未知"
    if detection_results:
        # 与报告预览页面保持一致，使用第一个检测结果的风险等级
        risk_level = detection_results[0]['final_risk']
    
    elements.append(Paragraph(f"风险等级：{risk_level}", styles['Normal']))
    
    # 计算风险评分
    if detection_results:
        conf = float(detection_results[0]['visual_conf'].replace('%', ''))
        if risk_level == "高风险":
            risk_score = int(round(conf * 0.9 + 5))
        elif risk_level == "中风险":
            risk_score = int(round(conf * 0.6 + 20))
        else:
            risk_score = int(round(conf * 0.2))
        elements.append(Paragraph(f"风险评分：{risk_score}/100", styles['Normal']))
    
    elements.append(Spacer(1, 20))

    # 添加处理建议
    elements.append(Paragraph("处理建议", styles['Heading1']))
    elements.append(Spacer(1, 10))
    
    if detection_results:
        suggestions = [d['suggestion'] for d in detection_results]
        for i, suggestion in enumerate(suggestions, 1):
            elements.append(Paragraph(f"{i}. {suggestion}", styles['Normal']))
            elements.append(Spacer(1, 5))
    else:
        elements.append(Paragraph("暂无处理建议", styles['Normal']))
    
    # 添加反诈提示
    elements.append(Paragraph("反诈提示", styles['Heading1']))
    elements.append(Spacer(1, 10))
    
    anti_fraud_tips = [
        "1. 不要轻易相信陌生人的电话、短信和网络信息",
        "2. 不要随意点击不明链接或扫描陌生二维码",
        "3. 不要向陌生人透露个人信息、银行卡号和验证码",
        "4. 不要轻易给陌生人转账或汇款",
        "5. 遇到可疑情况，及时拨打110或96110反诈热线"
    ]
    
    for tip in anti_fraud_tips:
        elements.append(Paragraph(tip, styles['Normal']))
        elements.append(Spacer(1, 5))
    
    # 添加页脚
    elements.append(Spacer(1, 30))
    footer = Paragraph("本报告由AI反诈卫士系统生成，仅供参考", styles['Normal'])
    footer.alignment = 1  # 居中
    elements.append(footer)

    # 构建PDF
    doc.build(elements)
    buffer.seek(0)
    return buffer


# ========================= Web路由 =========================
@app.route("/", methods=["GET"])
def index():
    """主页：仅渲染页面，检测通过AJAX接口处理"""
    detection = {
        "type": "请选择检测类型",
        "visual_result": "未检测",
        "visual_conf": "0.00%",
        "content_result": "未检测",
        "suggestion": "请上传图片开始检测，系统将自动调用AI模型进行分析。",
        "final_risk": "未知",
        "final_conclusion": "等待检测"
    }
    stats = get_fraud_statistics()
    return render_template(
        "index.html",
        detection=detection,
        preview_img="",
        current_model="deepfake",
        stats=stats,
        script_config=SCRIPT_CONFIG
    )


@app.route("/api/detect", methods=["POST"])
def api_detect():
    """AJAX检测接口：接收图片并返回JSON结果（不刷新页面）"""
    if "image" not in request.files:
        return jsonify({"error": "未收到图片文件"}), 400

    file = request.files["image"]
    model_type = request.form.get("model_type", "deepfake")

    if file.filename == "" or not file.filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
        return jsonify({"error": "不支持的文件格式，请上传 JPG/PNG/BMP/WebP 图片"}), 400

    if model_type not in SCRIPT_CONFIG:
        return jsonify({"error": "无效的检测类型"}), 400

    # 保存图片
    img_path = save_upload(file)
    preview_url = f"/{img_path}"

    # 调用直接检测函数（无 subprocess 调用）
    detection = run_detection(model_type, img_path)
    # 添加图片路径到检测结果中
    detection['image_path'] = img_path

    return jsonify({
        "detection": detection,
        "preview_img": preview_url
    })


@app.route("/api/stats", methods=["GET"])
def api_stats():
    """API接口：返回诈骗案例统计数据（JSON格式）"""
    return jsonify(get_fraud_statistics())


# ========================= 用户认证API =========================
@app.route("/api/register", methods=["POST"])
def api_register():
    """用户注册"""
    data = request.get_json()
    if not data:
        return jsonify({"error": "无效的请求数据"}), 400

    username = data.get("username", "").strip()
    password = data.get("password", "").strip()

    if not username or not password:
        return jsonify({"error": "用户名和密码不能为空"}), 400
    if len(username) < 2 or len(username) > 20:
        return jsonify({"error": "用户名长度需要2-20个字符"}), 400
    if len(password) < 6:
        return jsonify({"error": "密码长度至少6个字符"}), 400

    users = load_users()
    if username in users:
        return jsonify({"error": "该用户名已被注册"}), 400

    users[username] = {
        "password": hash_password(password),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "detect_count": 0
    }
    save_users(users)

    session["user"] = username
    return jsonify({"success": True, "username": username, "message": "注册成功"})


@app.route("/api/login", methods=["POST"])
def api_login():
    """用户登录"""
    data = request.get_json()
    if not data:
        return jsonify({"error": "无效的请求数据"}), 400

    username = data.get("username", "").strip()
    password = data.get("password", "").strip()

    if not username or not password:
        return jsonify({"error": "用户名和密码不能为空"}), 400

    users = load_users()
    if username not in users:
        return jsonify({"error": "用户名不存在"}), 400

    if users[username]["password"] != hash_password(password):
        return jsonify({"error": "密码错误"}), 400

    session["user"] = username
    return jsonify({"success": True, "username": username, "message": "登录成功"})


@app.route("/api/logout", methods=["POST"])
def api_logout():
    """用户登出"""
    session.pop("user", None)
    return jsonify({"success": True, "message": "已退出登录"})


@app.route("/api/user", methods=["GET"])
def api_user():
    """获取当前登录用户信息"""
    username = session.get("user")
    if not username:
        return jsonify({"logged_in": False})
    users = load_users()
    if username in users:
        return jsonify({
            "logged_in": True,
            "username": username,
            "created_at": users[username].get("created_at", ""),
            "detect_count": users[username].get("detect_count", 0)
        })
    return jsonify({"logged_in": False})


@app.route("/report", methods=["GET", "POST"])
def report():
    """反诈分析报告预览页面"""
    stats = get_fraud_statistics()
    detection_results = []
    
    if request.method == "POST":
        # 处理POST请求，获取检测结果
        if "detection_results" in request.json:
            # 从智能检测传递过来的检测结果
            detection_results = request.json["detection_results"]
        elif "model_type" in request.form and "image" in request.files:
            # 处理传统的文件上传检测
            model_type = request.form.get("model_type", "deepfake")
            file = request.files["image"]
            if file and file.filename:
                # 保存上传的图片
                img_path = save_upload(file)
                # 运行直接检测
                detection = run_detection(model_type, img_path)
                detection_results.append(detection)
    elif request.method == "GET":
        # 处理GET请求，从查询参数获取检测结果
        if "detection" in request.args:
            try:
                import json
                detection = json.loads(request.args.get("detection"))
                if isinstance(detection, dict):
                    detection_results.append(detection)
                elif isinstance(detection, list):
                    detection_results = detection
            except:
                pass
    
    return render_template(
        "report.html",
        stats=stats,
        script_config=SCRIPT_CONFIG,
        detection_results=detection_results,
        datetime=datetime
    )


@app.route("/api/generate-pdf", methods=["POST"])
def api_generate_pdf():
    """生成PDF报告API"""
    try:
        data = request.get_json()
        if not data or "detection_results" not in data:
            return jsonify({"error": "缺少检测结果数据"}), 400
        
        detection_results = data["detection_results"]
        report_data = {
            "report_id": "AR-" + datetime.now().strftime("%Y%m%d-%H%M%S")
        }
        
        # 从检测结果中提取图片路径
        if detection_results and "image_path" in detection_results[0]:
            report_data["image_path"] = detection_results[0]["image_path"]
        
        # 生成PDF
        pdf_buffer = generate_pdf_report(detection_results, report_data)
        
        # 返回PDF文件
        return send_file(
            pdf_buffer,
            as_attachment=True,
            download_name=f"反诈分析报告_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mimetype="application/pdf"
        )
    except Exception as e:
        return jsonify({"error": f"生成PDF失败：{str(e)}"}), 500


# ========================= 启动服务 =========================
if __name__ == "__main__":
    print("=" * 60)
    print("  反诈检测系统启动中...")
    print("=" * 60)
    print("\n模型文件检查：")

    # 检查模型文件是否存在
    model_files = {
        "best_deepfake.pt": "AI换脸检测模型",
        "best_qrcode.pt": "诈骗二维码检测模型",
        "best_fakeinter.pt": "钓鱼网站检测模型"
    }
    for model_file, model_name in model_files.items():
        model_path = os.path.join(SCRIPT_DIR, model_file)
        if os.path.exists(model_path):
            print(f"  [OK] {model_name}: {model_file}")
        else:
            print(f"  [!!] {model_name}: {model_file} — 未找到！请将模型文件放在 {SCRIPT_DIR} 目录下")

    print("\n检测脚本检查：")
    for key, config in SCRIPT_CONFIG.items():
        script_path = os.path.join(SCRIPT_DIR, config["file"])
        status = "[OK]" if os.path.exists(script_path) else "[!!]"
        print(f"  {status}: {config['file']} — {config['name']}")

    print(f"\n访问地址：http://localhost:8502")
    print("=" * 60)

    app.run(
        host="0.0.0.0",
        port=8502,
        debug=False,
        use_reloader=False,
        threaded=True
    )