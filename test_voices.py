# -*- coding: utf-8 -*-
"""批量实测 qwen3-omni-flash 支持哪些音色。"""
import base64
import sys

import dashscope
from dashscope import MultiModalConversation

for s in (sys.stdout, sys.stderr):
    try:
        s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

dashscope.api_key = sys.argv[1]

CANDIDATES = ["Cherry", "Serena", "Ethan", "Ava", "Xavier", "Claire",
              "Kayla", "Ryan", "Daniel", "Daisy", "Luna", "Owen",
              "Sunny", "Iris", "Hana", "Leo", "Nova", "Aria"]

ok = []
fail = []
for voice in CANDIDATES:
    try:
        pcm = b""
        rsp = MultiModalConversation.call(
            model="qwen3-omni-flash",
            messages=[{"role": "user", "content": [{"text": "你好"}]}],
            stream=True,
            modalities=["text", "audio"],
            audio={"voice": voice, "format": "wav"},
            max_tokens=30,
        )
        for c in rsp:
            out = getattr(c, "output", None)
            if isinstance(out, dict):
                for ch in (out.get("choices") or []):
                    for part in (ch.get("message", {}).get("content") or []):
                        if isinstance(part, dict) and part.get("audio"):
                            pcm += base64.b64decode(part["audio"]["data"])
        if pcm:
            ok.append(f"{voice}({len(pcm)/2/16000:.1f}s)")
        else:
            fail.append(voice)
        print(f"[{voice}] 可用, 音频 {len(pcm)/2/16000:.1f} 秒")
    except Exception as e:
        msg = str(e)[:120].replace("\n", " ")
        fail.append(voice)
        print(f"[{voice}] 不可用: {msg}")

print("\n可用音色:", ", ".join(ok))
print("不可用:", ", ".join(fail))
