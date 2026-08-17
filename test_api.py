# -*- coding: utf-8 -*-
"""一次性测试脚本:验证阿里云百炼 Key + 视觉能力是否可用。
用法: python test_api.py 你的Key [模型名]
"""
import base64
import os
import sys

import cv2
import numpy as np
from openai import OpenAI

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

key = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("VLM_API_KEY", "")
model = sys.argv[2] if len(sys.argv) > 2 else "qwen-vl-plus"
base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"

if not key:
    print("缺少 Key!")
    sys.exit(1)

# 生成一张测试图:白底 + 红色圆形
img = np.full((240, 320, 3), 255, dtype=np.uint8)
cv2.circle(img, (160, 120), 80, (0, 0, 255), -1)   # BGR 红色
ok, buf = cv2.imencode(".jpg", img)
b64 = base64.b64encode(buf.tobytes()).decode("ascii")

print(f"测试模型: {model}")
print("发送图片+问题中...")
client = OpenAI(api_key=key, base_url=base_url)
resp = client.chat.completions.create(
    model=model,
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "图中最大的图形是什么颜色?用中文一句话回答。"},
            {"type": "image_url",
             "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ],
    }],
    max_tokens=100,
)
print("模型回答:", resp.choices[0].message.content.strip())
print("\n[OK] 视觉接口测试通过!可以正常使用了。")
