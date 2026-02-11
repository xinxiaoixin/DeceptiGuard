from ultralytics import YOLO
import os

# 定义3个模型路径（和你重命名的一致）
model_paths = ["best_deepfake.pt", "best_fakeinter.pt", "best_qrcode.pt"]

# 逐个加载验证
for path in model_paths:
    if os.path.exists(path):
        model = YOLO(path)
        print(f"✅ {path} 模型加载成功！")
    else:
        print(f"❌ {path} 模型文件不存在，请检查路径/文件名！")