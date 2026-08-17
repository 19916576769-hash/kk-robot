# -*- coding: utf-8 -*-
"""
KK 语音版 —— 看得见、听得懂、说得出
========================================
用摄像头 + 麦克风 + 阿里云 qwen3-omni-flash(原生接口),
让 KK 一边看着你的世界、一边听你说话、再用语音回答你。

要点:
  - 模型限制:一次只能一种非文字输入(图片 或 音频),不能混合。
    所以:打字提问 -> 图片+文字;说话提问 -> 音频+文字(文字里带画面描述)。
    画面描述由后台定时"看一眼"生成(视觉记忆)。
  - 音频输出需要流式模式,返回裸 PCM16(16kHz 单声道),程序负责加 WAV 头播放。

用法:
  python kk_voice.py --key 你的APIKey        # 摄像头 + 麦克风
  python kk_voice.py --key 你的APIKey --image 图片路径   # 无摄像头时测试
交互:
  直接回车 = 开始说话(再说一次回车结束,最长20秒)
  输入文字 = 打字提问(同样语音回答)
  看看/记住/记忆/清空/清空记忆/退出
"""

import argparse
import asyncio
import base64
import io
import json
import os
import sys
import threading
import time
import wave

import cv2
import dashscope
import edge_tts
import miniaudio
import numpy as np
import sounddevice as sd
from dashscope import MultiModalConversation

# ---------- 配置 ----------
DEFAULT_API_KEY = os.environ.get("VLM_API_KEY", "")
MODEL = "qwen3-omni-flash"
DEFAULT_NAME = "KK"
DEFAULT_VOICE = "zh-CN-XiaoxiaoNeural"   # edge音色: 晓晓(女,自然) / 晓伊 / 云希(男) / 云健(男) / 云扬(男,播报)
TTS_MODE = "edge"                        # edge=微软晓晓(自然,推荐) | omni=qwen原生音色(Cherry/Serena等)
PLAY_SPEED = 1.35             # 语音语速倍数(edge模式=原生变速; omni模式=变速不变调)
CAPTURE_INTERVAL = 3.0
MAX_IMAGE_EDGE = 1024
JPEG_QUALITY = 85
MEMORY_FILE = "kk_memory.json"
MAX_HISTORY_TURNS = 20
MAX_SCENE_MEMORY = 30
SCENE_INTERVAL = 60
SCENE_CHANGE_THRESHOLD = 8.0
RECORD_SR = 16000              # 录音采样率(发送给模型)
RECORD_DEVICE_SR = 44100       # 设备采样率(录音时用,再重采样)
MAX_RECORD_SEC = 20

SYSTEM_PROMPT = (
    "你叫{name},是一个装有摄像头和麦克风的桌面机器人。"
    "每次用户提问时:如果消息里附带图片,那是你当前看到的画面;"
    "如果附带音频,那是用户说的话(问题在里面);"
    "消息文字里也可能带有'当前画面'的描述。"
    "你要结合画面/音频/记忆,认真思考后回答。"
    "回答用中文,尽量简短自然,一两句话说完,不要寒暄、不要长篇大论。"
    "如果确实没有看到或听到相关内容,就如实说明,不要编造。"
)

HELP_TEXT = """\
交互说明:
  直接按回车      -> 开始说话(再按回车结束,最长20秒),KK会语音回答
  输入文字        -> 打字提问,KK也会语音回答
  看看            -> 刷新一次对当前画面的理解
  记住            -> 把当前画面存入长期记忆
  记忆            -> 查看记住了什么
  清空            -> 清空对话历史
  清空记忆        -> 清空场景记忆
  退出 / quit     -> 结束
"""


def _clean(text):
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


class KK:
    def __init__(self, api_key, camera_index=0, image_path=None,
                 memory_interval=SCENE_INTERVAL, name=DEFAULT_NAME, voice=DEFAULT_VOICE,
                 speed=PLAY_SPEED, tts=TTS_MODE):
        dashscope.api_key = api_key
        self.model = MODEL
        self.name = name
        self.voice = voice
        self.speed = speed
        self.tts = tts
        self.system_prompt = SYSTEM_PROMPT.format(name=name)
        self.latest_image = None
        self.scene_text = ""          # 最近一次画面描述
        self._scene_time = 0.0        # 上次"看一眼"的时间(0=从未看过)
        self.memory = _load_memory()
        self.history = self.memory["history"]
        self._stop = threading.Event()
        self._scene_changed = True
        self._last_gray = None
        self._memory_interval = memory_interval
        self._observe_warned = False

        if image_path:
            frame = cv2.imread(image_path)
            if frame is None:
                raise RuntimeError(f"打不开图片: {image_path}")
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
            self.cap = cv2.VideoCapture(camera_index)
            if not self.cap.isOpened() and sys.platform == "win32":
                self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                raise RuntimeError(
                    f"打不开摄像头 index={camera_index}。\n"
                    "可加 --image 图片路径 用图片模式体验;或检查摄像头开关。"
                )
            threading.Thread(target=self._capture_loop, daemon=True).start()
            print("摄像头已打开...")
            for _ in range(100):
                if self.latest_image is not None:
                    break
                time.sleep(0.1)

        if self.cap is not None and memory_interval > 0:
            threading.Thread(target=self._observe_loop, daemon=True).start()

    # ---------- 摄像头 ----------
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
                gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 48))
                if self._last_gray is not None:
                    if float(cv2.absdiff(gray, self._last_gray).mean()) > SCENE_CHANGE_THRESHOLD:
                        self._scene_changed = True
                self._last_gray = gray
            self._stop.wait(CAPTURE_INTERVAL)

    def _image_url(self):
        return f"data:image/jpeg;base64,{self.latest_image}"

    # ---------- 画面描述 / 视觉记忆 ----------
    def _describe_scene(self):
        if self.latest_image is None:
            return ""
        try:
            rsp = MultiModalConversation.call(
                model=self.model,
                messages=[{"role": "user", "content": [
                    {"image": self._image_url()},
                    {"text": "用一句简短的话(40字以内)描述你看到的场景:主要物体、人物、环境、光线。直接说内容。"},
                ]}],
                temperature=0.3,
                max_tokens=80,
            )
            if rsp.status_code != 200:
                return ""
            txt = ""
            for ch in (rsp.output.get("choices") or []):
                for part in (ch.get("message", {}).get("content") or []):
                    txt += part.get("text", "")
            return _clean(txt).strip()
        except Exception as e:
            if not self._observe_warned:
                print(f"[提示] 场景观察失败(不影响对话): {e}")
                self._observe_warned = True
            return ""

    def _observe_loop(self):
        while not self._stop.is_set():
            self._stop.wait(self._memory_interval)
            if self._stop.is_set() or self.latest_image is None:
                continue
            if not self._scene_changed:
                continue
            self._scene_changed = False
            desc = self._describe_scene()
            if desc:
                self.scene_text = desc
                self._scene_time = time.time()
                self.memory["scenes"].append({
                    "time": time.strftime("%m-%d %H:%M"),
                    "text": desc,
                })
                if len(self.memory["scenes"]) > MAX_SCENE_MEMORY:
                    self.memory["scenes"] = self.memory["scenes"][-MAX_SCENE_MEMORY:]
                _save_memory(self.memory)

    def look_now(self):
        print(f"{self.name} > 我看一下...", flush=True)
        desc = self._describe_scene()
        if desc:
            self.scene_text = desc
            self._scene_time = time.time()
            print(f"{self.name} > 我现在看到: {desc}")
        else:
            print(f"{self.name} > 我暂时看不了画面。")

    # ---------- 录音 ----------
    def record_question(self):
        """按回车开始、再按回车结束;返回 base64 WAV(16k)。太安静返回 None。"""
        print(f"🎤 开始录音(请说话,说完按回车,最长{MAX_RECORD_SEC}秒)...", flush=True)
        blocks = []
        try:
            stream = sd.InputStream(samplerate=RECORD_DEVICE_SR, channels=1, dtype="int16",
                                    callback=lambda d, *a: blocks.append(d.copy()))
        except Exception as e:
            print(f"[错误] 打不开麦克风: {e}")
            return None
        stream.start()
        t0 = time.time()
        # 等待"按回车结束"或超时
        if sys.platform == "win32":
            import msvcrt
            while time.time() - t0 < MAX_RECORD_SEC:
                if msvcrt.kbhit():
                    msvcrt.getch()
                    break
                time.sleep(0.05)
        else:
            stop_flag = threading.Event()
            def _wait():
                try:
                    input()
                except Exception:
                    pass
                stop_flag.set()
            threading.Thread(target=_wait, daemon=True).start()
            while not stop_flag.is_set() and time.time() - t0 < MAX_RECORD_SEC:
                time.sleep(0.1)
        stream.stop()
        stream.close()

        if not blocks:
            print("(没有录到声音)")
            return None
        data = np.concatenate(blocks).ravel()
        if len(data) == 0:
            print("(没有录到声音)")
            return None
        # 重采样到 16k
        if RECORD_DEVICE_SR != RECORD_SR:
            n_out = int(len(data) / RECORD_DEVICE_SR * RECORD_SR)
            x = np.arange(len(data))
            xi = np.linspace(0, len(data) - 1, n_out)
            data = np.interp(xi, x, data.astype(np.float32)).astype(np.int16)
        rms = float(np.sqrt((data.astype(float) ** 2).mean()))
        if rms < 8.0:
            print("(太安静了,没听清你说什么~)")
            return None
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RECORD_SR)
            w.writeframes(data.tobytes())
        return base64.b64encode(buf.getvalue()).decode("ascii")

    # ---------- 请求(流式,返回 文字 + PCM音频) ----------
    def _ask_stream(self, content, temperature=0.7, max_tokens=1024):
        messages = [{"role": "system", "content": self.system_prompt + self._memory_block()}]
        messages.extend(self.history)
        messages.append({"role": "user", "content": content})
        rsp = MultiModalConversation.call(
            model=self.model,
            messages=messages,
            stream=True,
            modalities=["text", "audio"],
            audio={"voice": self.voice, "format": "wav"},
            temperature=temperature,
            max_tokens=max_tokens,
        )
        text = ""
        pcm = b""
        for chunk in rsp:
            out = getattr(chunk, "output", None)
            if not isinstance(out, dict):
                continue
            for ch in out.get("choices") or []:
                for part in (ch.get("message", {}).get("content") or []):
                    if not isinstance(part, dict):
                        continue
                    if part.get("text"):
                        text += part["text"]
                    if part.get("audio"):
                        pcm += base64.b64decode(part["audio"]["data"])
        return _clean(text).strip(), pcm

    def ask_voice(self, audio_b64):
        # 画面描述过期(>30秒)或还没有时,先快速看一眼,保证说话时也有画面可用
        if not self.scene_text or time.time() - self._scene_time > 30:
            desc = self._describe_scene()
            if desc:
                self.scene_text = desc
                self._scene_time = time.time()
        scene = self.scene_text or "我还没有看过画面。"
        content = [
            {"audio": f"data:audio/wav;base64,{audio_b64}"},
            {"text": f"用户说的话在音频里,请听清楚并直接回答。你当前看到的画面:{scene}"},
        ]
        return self._answer(content)

    def ask_text(self, user_text):
        content = [{"text": user_text}]
        if self.latest_image is not None:
            content.insert(0, {"image": self._image_url()})
        return self._answer(content)

    def _answer(self, content):
        """返回 (text, pcm)。edge模式 pcm 为空,语音由 edge-tts 从文字生成。"""
        if self.tts == "edge":
            return self._ask_plain(content), b""
        return self._ask_stream(content)

    def _ask_plain(self, content, temperature=0.7, max_tokens=1024):
        """非流式文字回答(edge 模式用,省时省钱)。"""
        messages = [{"role": "system", "content": self.system_prompt + self._memory_block()}]
        messages.extend(self.history)
        messages.append({"role": "user", "content": content})
        rsp = MultiModalConversation.call(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if rsp.status_code != 200:
            raise RuntimeError(f"API 错误: {getattr(rsp, 'message', rsp)}")
        txt = ""
        for ch in (rsp.output.get("choices") or []):
            for part in (ch.get("message", {}).get("content") or []):
                if isinstance(part, dict):
                    txt += part.get("text", "")
        return _clean(txt).strip()

    def _memory_block(self):
        scenes = self.memory.get("scenes", [])
        if not scenes:
            return ""
        recent = scenes[-8:]
        lines = "\n".join(f"- {s['time']} {s['text']}" for s in recent)
        return "\n\n你的长期视觉记忆(过去看到过的场景):\n" + lines

    # ---------- 记忆 ----------
    def remember(self, text):
        self.memory["scenes"].append({"time": time.strftime("%m-%d %H:%M"), "text": text})
        if len(self.memory["scenes"]) > MAX_SCENE_MEMORY:
            self.memory["scenes"] = self.memory["scenes"][-MAX_SCENE_MEMORY:]
        _save_memory(self.memory)

    def show_memory(self):
        scenes = self.memory.get("scenes", [])
        print(f"{self.name} > 我记住了 {len(self.history)//2} 轮对话、{len(scenes)} 条场景记忆:")
        if scenes:
            for s in scenes[-8:]:
                print(f"      · [{s['time']}] {s['text']}")
        else:
            print("      (还没有场景记忆)")

    def remember_history(self, user_text, answer):
        self.history.append({"role": "user", "content": [{"text": user_text}]})
        self.history.append({"role": "assistant", "content": [{"text": answer}]})
        if len(self.history) > MAX_HISTORY_TURNS * 2:
            self.history = self.history[-(MAX_HISTORY_TURNS * 2):]
        self.memory["history"] = self.history
        _save_memory(self.memory)

    def close(self):
        self._stop.set()
        if self.cap is not None:
            self.cap.release()
        _save_memory(self.memory)


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if not sys.stdin.isatty():
        try:
            sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="KK 语音版(看+听+说)")
    parser.add_argument("--key", default=DEFAULT_API_KEY, help="阿里云百炼 API Key")
    parser.add_argument("--camera", type=int, default=0, help="摄像头编号,默认0")
    parser.add_argument("--image", default=None, help="用图片代替摄像头(测试用)")
    parser.add_argument("--name", default=DEFAULT_NAME, help="机器人的名字(默认KK)")
    parser.add_argument("--voice", default=DEFAULT_VOICE,
                        help="edge音色(默认晓晓): 女声 zh-CN-XiaoxiaoNeural/zh-CN-XiaoyiNeural; "
                             "男声 zh-CN-YunxiNeural/zh-CN-YunjianNeural/zh-CN-YunyangNeural")
    parser.add_argument("--tts", default=TTS_MODE,
                        help="语音引擎: edge=微软晓晓(自然,推荐) | omni=qwen原生(Cherry/Serena等)")
    parser.add_argument("--speed", type=float, default=PLAY_SPEED,
                        help="语速倍数(默认1.35, 1.0=原速, 1.6=更快)")
    parser.add_argument("--memory-interval", type=int, default=SCENE_INTERVAL,
                        help="自动观察画面间隔秒数(默认60;0=关闭)")
    args = parser.parse_args()

    if not args.key:
        print("缺少 API Key!用 --key 传入,或设置环境变量 VLM_API_KEY。")
        sys.exit(1)

    try:
        kk = KK(args.key, args.camera, args.image, args.memory_interval,
                args.name, args.voice, args.speed, args.tts)
    except Exception as e:
        print(f"[错误] {e}")
        sys.exit(1)

    print("=" * 56)
    print(f"{kk.name} 已启动(语音版)✓ 语音引擎: {kk.tts} 音色: {kk.voice} 语速: {kk.speed}x")
    print(HELP_TEXT)
    print("=" * 56)

    try:
        while True:
            try:
                line = input(f"你 > ").strip().lstrip("\ufeff")
            except EOFError:
                break
            if not line:
                # 直接回车 -> 说话
                audio_b64 = kk.record_question()
                if audio_b64 is None:
                    continue
                print(f"{kk.name} > (听懂了,思考中...)", flush=True)
                try:
                    text, pcm = kk.ask_voice(audio_b64)
                    kk.remember_history("(语音提问)", text)
                    print(f"{kk.name} > {text}")
                    _output(kk, text, pcm)
                except Exception as e:
                    print(f"[错误] {e}")
                continue

            if line.lower() in ("退出", "quit", "exit"):
                break
            if line in ("看看", "look"):
                kk.look_now()
                continue
            if line in ("记住", "remember"):
                desc = kk._describe_scene()
                if desc:
                    kk.scene_text = desc
                    kk._scene_time = time.time()
                    kk.remember(desc)
                    print(f"{kk.name} > 记住了: {desc}")
                else:
                    print(f"{kk.name} > 看不了画面,记不了。")
                continue
            if line in ("记忆", "memory"):
                kk.show_memory()
                continue
            if line in ("清空", "clear"):
                kk.history.clear()
                kk.memory["history"] = kk.history
                _save_memory(kk.memory)
                print(f"{kk.name} > 好的,我忘掉刚才的对话~")
                continue
            if line in ("清空记忆", "forget"):
                kk.memory["scenes"] = []
                _save_memory(kk.memory)
                print(f"{kk.name} > 场景记忆清空了。")
                continue

            # 文字提问
            print(f"{kk.name} > (思考中...)", flush=True)
            try:
                text, pcm = kk.ask_text(line)
                kk.remember_history(line, text)
                print(f"{kk.name} > {text}")
                _output(kk, text, pcm)
            except Exception as e:
                print(f"[错误] 调用失败: {e}")
    finally:
        kk.close()
        print("\n已退出。记忆已保存。")


def _trim_silence(pcm, threshold=40):
    """只去掉真正的首尾静音,并保留结尾 150ms 尾音,避免裁掉轻收尾的最后一个字。"""
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    n = len(x)
    w = int(RECORD_SR * 0.03)
    if n < w * 2:
        return x
    rms = np.array([np.sqrt((x[i:i + w] ** 2).mean()) for i in range(0, n - w + 1, w)])
    idx = np.where(rms > threshold)[0]
    if len(idx) == 0:
        return x
    start = max(0, idx[0] * w - w)
    end = min(n, (idx[-1] + 1) * w + int(RECORD_SR * 0.15))
    return x[start:end]


def _time_stretch(x, speed):
    """变速不变调(WSOLA 时间拉伸)。x: int16 数组; speed>1 变快,音调保持不变。"""
    if speed <= 1.0 or len(x) < 800:
        return x
    xf = x.astype(np.float64)
    N = 400            # 帧长 25ms@16k
    Sa = 200           # 分析跳
    Ss = max(1, int(round(Sa / speed)))   # 合成跳
    L = N - Ss         # 重叠长度
    Delta = min(50, max(1, L - 1))
    n_frames = max(1, (len(xf) - N) // Sa)
    y = np.zeros(n_frames * Ss + N, dtype=np.float64)
    y[0:N] = xf[0:N]   # 第一帧
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, L))  # 平滑淡化窗 0->1
    ta, ts = Sa, Ss
    for _ in range(1, n_frames):
        frame = xf[ta:ta + N]
        best_d, best_c = 0, -1e18
        for d in range(-Delta, 1):          # 只允许 δ<=0,保证不产生空洞
            seg = y[ts + d:ts + d + L]
            c = float(np.dot(seg, frame[:L]))
            if c > best_c:
                best_c, best_d = c, d
        p = ts + best_d
        y[p:p + L] = y[p:p + L] * (1 - ramp) + frame[:L] * ramp
        y[p + L:p + N] = frame[L:N]
        ta += Sa
        ts += Ss
    out_len = max(1, int(len(x) / speed))
    return np.clip(y[:out_len], -32768, 32767).astype(np.int16)


def _play(pcm, speed):
    """播放 qwen 原生语音(去静音 + 变速不变调提速)。失败就静音,不中断对话。"""
    if not pcm:
        return
    try:
        x = _trim_silence(pcm)
        x = _time_stretch(x, speed)
        sd.play(x.astype(np.int16), RECORD_SR)
        sd.wait()
    except Exception as e:
        print(f"(播放语音失败,已静音: {e})")


def _edge_synth(text, voice, rate_pct):
    """用 edge-tts(微软晓晓等)合成语音,返回 MP3 字节。"""
    rate = f"{rate_pct:+d}%"
    c = edge_tts.Communicate(text, voice=voice, rate=rate)
    buf = b""

    async def _collect():
        nonlocal buf
        async for chunk in c.stream():
            if chunk["type"] == "audio":
                buf += chunk["data"]

    asyncio.run(_collect())
    return buf


def _to_mono16k(decoded):
    """把 miniaudio 解码结果转成 16k 单声道 int16。"""
    x = np.frombuffer(decoded.samples, dtype=np.int16)
    if decoded.nchannels > 1:
        x = x.reshape(-1, decoded.nchannels).mean(axis=1).astype(np.int16)
    if decoded.sample_rate != RECORD_SR and len(x) > 0:
        n = int(len(x) / decoded.sample_rate * RECORD_SR)
        xi = np.linspace(0, len(x) - 1, max(1, n))
        x = np.interp(xi, np.arange(len(x)), x.astype(np.float32)).astype(np.int16)
    return x


def _speak_edge(text, voice, speed):
    """用 edge-tts 说话: 合成 -> 解码 -> 播放(不裁尾,避免最后一个字被吃掉)。"""
    if not text:
        return
    try:
        rate_pct = max(0, min(60, int(round((speed - 1.0) * 100))))
        mp3 = _edge_synth(text, voice, rate_pct)
        if not mp3:
            return
        dec = miniaudio.decode(mp3, output_format=miniaudio.SampleFormat.SIGNED16)
        x = _to_mono16k(dec)
        if len(x) == 0:
            return
        sd.play(x.astype(np.int16), RECORD_SR)
        sd.wait()
    except Exception as e:
        print(f"(语音合成失败,仅显示文字: {e})")


def _output(kk, text, pcm):
    """按 TTS 模式输出语音。"""
    if kk.tts == "edge":
        _speak_edge(text, kk.voice, kk.speed)
    else:
        _play(pcm, kk.speed)


if __name__ == "__main__":
    main()
