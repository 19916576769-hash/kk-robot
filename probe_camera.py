# -*- coding: utf-8 -*-
"""扫描电脑上可用的摄像头编号。"""
import sys

import cv2

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

found = False
for i in range(6):
    # 依次尝试 DSHOW、MSMF、默认后端
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(i, cv2.CAP_MSMF)
    if not cap.isOpened():
        cap = cv2.VideoCapture(i)
    if cap.isOpened():
        ok, frame = cap.read()
        if ok:
            h, w = frame.shape[:2]
            print(f"[OK] 摄像头 index={i}: 可用,画面 {w}x{h}")
            found = True
        else:
            print(f"[!]  index={i}: 能打开但读不到画面(可能被其他程序占用)")
        cap.release()
    else:
        print(f"[x]  index={i}: 不可用")

if not found:
    print("\n结论: 没有找到可用的摄像头。")
    print("笔记本(ThinkBook/联想)请依次检查:")
    print("  1) 按 Fn+F9(摄像头图标键)打开摄像头开关")
    print("  2) 屏幕顶部边框的物理拨片是否挡住镜头(滑开)")
    print("  3) 先用 Windows 自带\"相机\"App 测试:能看到自己=正常")
    print("  4) 设备管理器里看摄像头驱动是否正常(黄色感叹号=需装驱动)")
    print("  5) 摄像头正被其他软件(微信/腾讯会议等)占用时,也可能读不到")
