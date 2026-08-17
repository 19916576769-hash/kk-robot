# -*- coding: utf-8 -*-
"""
桌面视觉对话机器人 —— 文字版(带记忆)
========================================
用摄像头 + 云端视觉语言模型(VLM),让机器人"看见"你身边的物理世界,
结合画面和你对话、思考、回答。

记忆功能:
  - 文字记忆:记住最近 N 轮对话,存到 bot_memory.json,重启不忘
  - 视觉记忆:每隔一段时间自动把看到的场景总结成一句话存进记忆库,
             提问时把"过去的记忆"一起发给模型 —— 它记得看过的东西

支持 OpenAI 兼容接口,可自由切换:
  - 阿里云百炼 DashScope : qwen3-omni-flash (当前默认,有免费额度,支持图像+语音)
  - 阿里云百炼 DashScope : qwen-vl-plus (便宜)
  - 智谱 AI              : glm-4v-flash (免费)
  - 硅基流动 SiliconFlow : Qwen/Qwen2.5-VL-72B-Instruct (便宜,新用户送额度)

用法:
  python vision_bot.py --key 你的APIKey          # 摄像头模式(默认)
  python vision_bot.py --key 你的APIKey --image 图片路径   # 图片模式
可选参数:
  --base-url       接口地址(默认阿里云百炼)
  --model          模型名(默认 qwen3-omni-flash)
  --camera         摄像头编号(默认0)
  --memory-interval 自动观察场景的间隔秒数(默认60;0=关闭自动观察)
"""

import argparse
import base64
import json
import os
import sys
import threading
import time

import cv2
from openai import OpenAI

# ---------- 默认配置(可用命令行参数覆盖) ----------
DEFAULT_API_KEY = os.environ.get("VLM_API_KEY", "")
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen3-omni-flash"
DEFAULT_NAME = "KK"

CAPTURE_INTERVAL = 3.0   # 后台每几秒刷新一次最新画面
MAX_IMAGE_EDGE = 1024    # 画面最长边像素(压缩,省钱省带宽)
JPEG_QUALITY = 85        # JPEG 压缩质量

MEMORY_FILE = "bot_memory.json"   # 记忆存储文件(同目录)
MAX_HISTORY_TURNS = 20    # 文字记忆:最多记住最近多少轮对话
MAX_SCENE_MEMORY = 30     # 视觉记忆:最多存多少条场景记忆
SCENE_INTERVAL = 60       # 自动观察场景间隔(秒)
SCENE_CHANGE_THRESHOLD = 8.0  # 画面变化超过该值才记录(避免无效调用)

SYSTEM_PROMPT = (
    "你叫{name},是一个装有摄像头的桌面机器人。每次用户提问时,最近一条用户消息里都会"
    "附带一张当前摄像头拍到的画面(一张图片)。你要以那张图片为准,认真观察画面,"
    "结合对话历史和你的长期视觉记忆,思考后再回答。回答用中文,简洁自然,像朋友聊天一样。"
    "当用户叫你的名字时,要自然地回应。"
    "如果确实没有看到相关画面内容,就如实说明,不要编造。"
)

HELP_TEXT = """\
命令说明(直接输入文字就是提问):
  看看          -> 让我详细描述一下现在看到的画面
  记住          -> 立即把当前画面记入长期记忆
  记忆          -> 让我告诉你我记住了什么
  清空          -> 清空对话历史(忘掉说过的话)
  清空记忆      -> 清空视觉记忆(忘掉看过的场景)
  退出 / quit   -> 结束程序
直接叫我的名字,我也会回应你~
"""


def _clean(text):
    """去掉字符串里无法用 UTF-8 编码的坏字符(如 Windows 管道产生的代理区字符),
    避免发请求或打印时崩溃。"""
    if not isinstance(text, str):
        return str(text)
    return text.encode("utf-8", "replace").decode("utf-8", "replace")


def _load_memory():
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            mem = json.load(f)
        if not isinstance(mem, dict):
            mem = {}
        if not isinstance(mem.get("history"), list):
            mem["history"] = []
        if not isinstance(mem.get("scenes"), list):
            mem["scenes"] = []
        return mem
    except Exception:
        return {"history": [], "scenes": []}


def _save_memory(mem):
    try:
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(mem, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


class VisionBot:
    def __init__(self, api_key, base_url, model, camera_index=0,
                 image_path=None, memory_interval=SCENE_INTERVAL, name=DEFAULT_NAME):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.name = name
        self.system_prompt = SYSTEM_PROMPT.format(name=name)
        self.latest_image = None      # 最近一帧画面(base64,不含 data 前缀)
        self.memory = _load_memory()  # {"history": [...], "scenes": [...]}
        self.history = self.memory["history"]
        self._stop = threading.Event()
        self._scene_changed = True    # 首帧到达时也允许记录
        self._last_gray = None        # 上一帧灰度缩略图(变化检测用)
        self._memory_interval = memory_interval
        self._observe_warned = False

        if image_path:
            # ---- 图片模式:用一张图片代替摄像头(无摄像头时体验用) ----
            frame = cv2.imread(image_path)
            if frame is None:
                raise RuntimeError(
                    f"打不开图片: {image_path}\n"
                    "请确认路径正确,且是常见图片格式(jpg/png/bmp 等)。"
                )
            h, w = frame.shape[:2]
            scale = min(1.0, MAX_IMAGE_EDGE / max(h, w))
            if scale < 1.0:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
            if not ok:
                raise RuntimeError("图片编码失败。")
            self.latest_image = base64.b64encode(buf.tobytes()).decode("ascii")
            self.cap = None
            print(f"已加载图片(固定画面模式): {image_path}")
        else:
            # ---- 摄像头模式:后台持续抓取最新画面 ----
            self.cap = cv2.VideoCapture(camera_index)
            if not self.cap.isOpened() and sys.platform == "win32":
                self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                raise RuntimeError(
                    f"打不开摄像头 index={camera_index}。\n"
                    "1) 台式机:需要插一个 USB 摄像头(几十元)\n"
                    "2) 笔记本:检查摄像头开关/驱动是否正常\n"
                    "3) 摄像头被其他软件(微信/腾讯会议)占用时也会打不开\n"
                    "4) 没有摄像头的话,可以先加 --image 图片路径 用图片体验\n"
                    "也可运行 probe_camera.py 扫描可用编号。"
                )

            threading.Thread(target=self._capture_loop, daemon=True).start()
            print("摄像头已打开,正在获取画面...")
            for _ in range(100):          # 等第一帧(最多10秒)
                if self.latest_image is not None:
                    break
                time.sleep(0.1)

        # 自动观察线程:定期把场景总结存入视觉记忆
        if self.cap is not None and memory_interval > 0:
            threading.Thread(target=self._observe_loop, daemon=True).start()

    # ---------- 后台抓帧 ----------
    def _capture_loop(self):
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if ok:
                h, w = frame.shape[:2]
                scale = min(1.0, MAX_IMAGE_EDGE / max(h, w))
                if scale < 1.0:
                    frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
                ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                if ok:
                    self.latest_image = base64.b64encode(buf.tobytes()).decode("ascii")
                # 变化检测:与上一帧比,差异够大才允许记录记忆
                gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 48))
                if self._last_gray is not None:
                    diff = float(cv2.absdiff(gray, self._last_gray).mean())
                    if diff > SCENE_CHANGE_THRESHOLD:
                        self._scene_changed = True
                self._last_gray = gray
            self._stop.wait(CAPTURE_INTERVAL)

    # ---------- 自动观察(视觉记忆) ----------
    def _observe_loop(self):
        while not self._stop.is_set():
            self._stop.wait(self._memory_interval)
            if self._stop.is_set() or self.latest_image is None:
                continue
            if not self._scene_changed:
                continue
            self._scene_changed = False
            self.remember_now(quiet=True)

    def remember_now(self, quiet=False):
        """把当前画面总结成一句话,存入长期视觉记忆。"""
        if self.latest_image is None:
            print(f"{self.name} > 我还没看到画面,稍等一下~")
            return None
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text",
                         "text": "用一句简短的话(40字以内)描述你现在看到的场景,"
                                 "包括主要物体、人物、环境、光线变化。直接说内容,不要寒暄。"},
                        {"type": "image_url",
                         "image_url": {"url": f"data:image/jpeg;base64,{self.latest_image}"}},
                    ],
                }],
                temperature=0.3,
                max_tokens=80,
            )
            summary = _clean(resp.choices[0].message.content).strip()
        except Exception as e:
            if not self._observe_warned:
                print(f"[提示] 自动观察场景失败(不影响对话): {e}")
                self._observe_warned = True
            if not quiet:
                print(f"{self.name} > 刚才记场景失败了,再试一次?")
            return None

        self.memory["scenes"].append({
            "time": time.strftime("%m-%d %H:%M"),
            "text": summary,
        })
        if len(self.memory["scenes"]) > MAX_SCENE_MEMORY:
            self.memory["scenes"] = self.memory["scenes"][-MAX_SCENE_MEMORY:]
        _save_memory(self.memory)
        if not quiet:
            print(f"{self.name} > 记住了: {summary}")
        return summary

    # ---------- 组装记忆上下文 ----------
    def _memory_block(self):
        scenes = self.memory.get("scenes", [])
        if not scenes:
            return ""
        recent = scenes[-8:]
        lines = "\n".join(f"- {s['time']} {s['text']}" for s in recent)
        return "\n\n你的长期视觉记忆(过去看到过的场景):\n" + lines

    # ---------- 一次对话 ----------
    def ask(self, user_text: str) -> str:
        user_text = _clean(user_text).strip()
        if self.latest_image is None:
            raise RuntimeError("还没抓到画面,请稍等几秒再试。")

        if user_text.strip().lower() in ("看看", "看", "describe"):
            user_text = "请详细描述一下你现在看到的画面,包括物体、场景、光线等。"

        # 组装消息:系统提示(含记忆) + 文字历史 + 最新画面 + 当前问题
        messages = [{"role": "system", "content": self.system_prompt + self._memory_block()}]
        messages.extend(self.history)
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{self.latest_image}"}},
            ],
        })

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7,
            max_tokens=1024,
        )
        answer = _clean(resp.choices[0].message.content).strip()

        # 记录文字历史并持久化(重启不忘)
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": answer})
        if len(self.history) > MAX_HISTORY_TURNS * 2:
            self.history = self.history[-(MAX_HISTORY_TURNS * 2):]
        self.memory["history"] = self.history
        _save_memory(self.memory)
        return answer

    def show_memory(self):
        scenes = self.memory.get("scenes", [])
        print(f"{self.name} > 我记住了 {len(self.history)//2} 轮对话、{len(scenes)} 条场景记忆:")
        if scenes:
            for s in scenes[-8:]:
                print(f"      · [{s['time']}] {s['text']}")
        else:
            print("      (还没有场景记忆。可以说'记住'让我记下当前画面)")

    def close(self):
        self._stop.set()
        if self.cap is not None:
            self.cap.release()
        _save_memory(self.memory)


def main():
    # 避免 Windows GBK 控制台打印中文/符号时崩溃
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    # 管道输入(如 echo xxx | python ...)按 UTF-8 读,避免 BOM/乱码;交互输入不受影响
    if not sys.stdin.isatty():
        try:
            sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="桌面视觉对话机器人(带记忆)")
    parser.add_argument("--key", default=DEFAULT_API_KEY, help="API Key")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI兼容接口地址")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="模型名称")
    parser.add_argument("--camera", type=int, default=0, help="摄像头编号,默认0")
    parser.add_argument("--image", default=None,
                        help="用图片文件代替摄像头(没有摄像头时测试/体验用)")
    parser.add_argument("--memory-interval", type=int, default=SCENE_INTERVAL,
                        help="自动观察场景间隔秒数(默认60;0=关闭自动观察)")
    parser.add_argument("--name", default=DEFAULT_NAME, help="机器人的名字(默认KK)")
    args = parser.parse_args()

    if not args.key:
        print(
            "缺少 API Key!两种方式:\n"
            "  1. 先设置环境变量 VLM_API_KEY=你的key\n"
            "  2. 运行时加参数: python vision_bot.py --key 你的key\n"
            "免费/便宜渠道的注册方法见同目录 README.md"
        )
        sys.exit(1)

    try:
        bot = VisionBot(args.key, args.base_url, args.model,
                        args.camera, args.image, args.memory_interval, args.name)
    except Exception as e:
        print(f"[错误] {e}")
        sys.exit(1)

    print("=" * 56)
    print(f"{bot.name} 已启动 ✓")
    print(f"模型: {args.model}")
    print(f"记忆: 文字{MAX_HISTORY_TURNS}轮 / 场景自动观察每{args.memory_interval}秒"
          f"{' (已关闭)' if args.memory_interval == 0 else ''}")
    print(HELP_TEXT)
    print("=" * 56)

    try:
        while True:
            try:
                user = input("你 > ").strip().lstrip("\ufeff")  # 去掉可能的BOM头
            except EOFError:
                break
            if not user:
                continue
            if user.lower() in ("退出", "quit", "exit"):
                break
            if user in ("清空", "clear"):
                bot.history.clear()
                bot.memory["history"] = bot.history
                _save_memory(bot.memory)
                print(f"{bot.name} > 好的,我忘掉刚才的对话,重新开始~")
                continue
            if user in ("清空记忆", "forget"):
                bot.memory["scenes"] = []
                _save_memory(bot.memory)
                print(f"{bot.name} > 我忘掉所有看过的场景记忆了。")
                continue
            if user in ("记忆", "memory"):
                bot.show_memory()
                continue
            if user in ("记住", "remember"):
                bot.remember_now(quiet=False)
                continue

            print(f"{bot.name} > (思考中...)", flush=True)
            try:
                answer = bot.ask(user)
                print(f"{bot.name} > {answer}")
            except Exception as e:
                print(f"[错误] 调用模型失败: {e}")
                print("       请检查:网络 / API Key / 额度余额 / 接口地址是否正确。")
    finally:
        bot.close()
        print("\n已退出。记忆已保存,下次启动还在。")


if __name__ == "__main__":
    main()
