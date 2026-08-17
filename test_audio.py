# -*- coding: utf-8 -*-
"""实测流式模式下 qwen3-omni-flash 的音频输出。"""
import base64
import io
import json
import sys
import wave

import dashscope
from dashscope import MultiModalConversation

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

dashscope.api_key = sys.argv[1]

print("=== 流式 + 音频输出 ===")
try:
    rsp = MultiModalConversation.call(
        model="qwen3-omni-flash",
        messages=[{"role": "user", "content": [{"text": "你好,用一句话介绍你自己。"}]}],
        stream=True,
        modalities=["text", "audio"],
        audio={"voice": "Cherry", "format": "wav"},
    )
    chunks = []
    for chunk in rsp:
        chunks.append(chunk)
        # 打印前3个chunk的结构
        if len(chunks) <= 3:
            print("--- chunk keys:", list(chunk.output.keys()) if hasattr(chunk, "output") else "?")
            print(json.dumps(chunk.output if hasattr(chunk, "output") else str(chunk),
                             ensure_ascii=False)[:300])
    print("chunk 总数:", len(chunks))

    # 收集所有音频数据
    audio_parts = []
    texts = []
    for c in chunks:
        out = getattr(c, "output", None)
        if not isinstance(out, dict):
            continue
        for ch in out.get("choices", []) or []:
            msg = ch.get("message", {})
            for part in msg.get("content", []) or []:
                if "text" in part:
                    texts.append(part["text"])
                if "audio" in part:
                    audio_parts.append(part["audio"])
            # 也可能在 output.audio
        if out.get("audio"):
            audio_parts.append(out["audio"])
    print("文字片段:", "".join(texts)[:120])
    print("音频片段数:", len(audio_parts))
    if audio_parts:
        first = audio_parts[0]
        print("音频片段字段:", list(first.keys()) if isinstance(first, dict) else type(first))
        # 尝试拼装(每片可能是 base64 的增量)
        datas = [p["data"] for p in audio_parts if isinstance(p, dict) and p.get("data")]
        print("含data的片段:", len(datas))
        if datas:
            # 有些实现每片都是完整wav,有些需要拼接
            for idx, d in enumerate(datas[:2]):
                try:
                    raw = base64.b64decode(d)
                    with wave.open(io.BytesIO(raw), "rb") as w:
                        print(f"片段{idx}: 完整WAV {w.getframerate()}Hz {w.getnframes()}帧")
                except Exception:
                    print(f"片段{idx}: 非独立WAV,长度 {len(raw)}")
            if len(datas) > 1:
                # 尝试拼接后解析
                joined = b"".join(base64.b64decode(d) for d in datas)
                try:
                    with wave.open(io.BytesIO(joined), "rb") as w:
                        print(f"拼接后: 完整WAV {w.getframerate()}Hz {w.getnframes()}帧")
                except Exception as e:
                    print("拼接后解析失败:", e)
except Exception as e:
    print("失败:", str(e)[:500])
