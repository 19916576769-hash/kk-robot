# 桌面视觉对话机器人 KK

让电脑上的摄像头"看见"你的物理世界,你打字提问,它结合画面思考并回答。
它叫 **KK**,启动后直接叫它的名字,它也会回应你。

**两个版本**:
- `start_vision_bot.bat` —— 文字版:打字提问,看画面回答
- `start_kk_voice.bat` —— **语音版:看得见 + 听得懂 + 说得出**(推荐!)

```
摄像头 ──最新一帧──> 云端VLM(视觉语言模型) ──回答──> 你
                           ↑
                    你的问题 + 对话历史
```

## 一、准备环境(一次性)

1. 安装 Python 3.9+ : https://www.python.org/downloads/ (安装时勾选 "Add to PATH")
2. 安装依赖(在 `vision-bot` 文件夹里打开终端):

   ```bash
   pip install -r requirements.txt
   ```

3. 准备摄像头:笔记本自带摄像头,或买个几十块的 USB 摄像头插上。

## 二、申请 API Key(三选一,按预算)

| 渠道 | 费用 | 模型 | 注册地址 |
|---|---|---|---|
| **阿里云百炼** | **`qwen3-omni-flash` 有免费额度**,便宜 | `qwen3-omni-flash` | https://bailian.console.aliyun.com |
| **智谱 AI** | **免费**(glm-4v-flash 不收费) | `glm-4v-flash` | https://open.bigmodel.cn |
| **硅基流动** SiliconFlow | 新用户送额度,便宜 | `Qwen/Qwen2.5-VL-72B-Instruct` | https://siliconflow.cn |

> **本项目默认使用阿里云百炼的 `qwen3-omni-flash`(有免费额度,已实测可用)**。
> 它同时支持图像和音频,以后做语音版可以直接用。
> 若免费额度用完,可充值几块钱改用 `qwen-vl-plus`(约 0.0015 元/千 token,
> 一张图约 0.002 元),或在控制台关闭"仅使用免费额度"模式。

注册后在控制台创建一个 API Key,复制保存好。

## 三、运行

**方式 A:双击启动(已配置好阿里云百炼,最简单)**

- 文字版:双击 `start_vision_bot.bat`
- **语音版(推荐):双击 `start_kk_voice.bat`** —— 看得见 + 听得懂 + 说得出

**方式 B:命令行(手动传 Key)**

```bash
python vision_bot.py --key sk-你的key          # 文字版
python kk_voice.py --key sk-你的key            # 语音版
```

**方式 C:没有摄像头?先用图片模式体验(看图对话)**

```bash
python vision_bot.py --image 任意图片路径.jpg
```

程序会固定用这张图片作为"看到的画面",可以立刻体验完整功能。
摄像头到位后删掉 `--image` 参数即可。

> 先运行 `python probe_camera.py` 可以检测电脑上有没有可用的摄像头、
> 以及可用编号是几(台式机通常需要插 USB 摄像头)。

**方式 D:先设环境变量(以后不用每次输 Key)**

```bash
set VLM_API_KEY=sk-你的key
python vision_bot.py
```

**切换渠道示例:**

```bash
# 智谱(免费)
python vision_bot.py --key 你的key --base-url https://open.bigmodel.cn/api/paas/v4/ --model glm-4v-flash

# 阿里云百炼(默认)
python vision_bot.py --key 你的key --base-url https://dashscope.aliyuncs.com/compatible-mode/v1 --model qwen3-omni-flash

# 阿里云百炼 qwen-vl-plus(免费额度用完时)
python vision_bot.py --key 你的key --base-url https://dashscope.aliyuncs.com/compatible-mode/v1 --model qwen-vl-plus
```

## 四、使用

启动后直接打字提问,例如:

- `看看` —— 让它描述当前看到的画面
- `我桌上有什么?` —— 结合画面回答
- `猜猜我现在在干什么` —— 它会观察画面推理
- `退出` —— 结束

### 记忆功能(已内置)

| 命令 | 作用 |
|---|---|
| `记住` | 立即把当前画面总结成一句话存入长期记忆 |
| `记忆` | 查看它记住了什么(对话轮数 + 场景记忆列表) |
| `清空` | 清空对话历史(忘掉说过的话) |
| `清空记忆` | 清空场景记忆(忘掉看过的场景) |

- **文字记忆**:自动记住最近 20 轮对话,**重启程序也不会忘**
- **视觉记忆**:摄像头模式下每隔 60 秒自动把"看到的场景"总结成一句话存起来
  (画面变化不大时不会重复记,省钱);提问时会把最近几条记忆一起发给它
- 记忆保存在同目录的 `bot_memory.json`,删掉这个文件 = 彻底失忆
- 自动观察会消耗少量 API 调用:可加 `--memory-interval 0` 关闭,
  或 `--memory-interval 300` 改成 5 分钟观察一次

> 原理:程序后台每 3 秒刷新一次最新画面;每次提问时,把**当前最新帧 + 对话历史 + 长期记忆 + 你的问题**一起发给 VLM,所以它始终"看着"现在、也记得过去。

### 🎤 KK 语音版(推荐)

双击 `start_kk_voice.bat` 启动,交互方式:

| 你做什么 | KK 做什么 |
|---|---|
| 直接按**回车** | 开始录音 → 你说话 → 再按回车结束(最长20秒)→ KK 听懂并用**语音**回答 |
| 输入文字 | 打字提问,KK 也用**语音**回答 |
| 说/输入 `看看` | 刷新对当前画面的理解 |
| 说/输入 `记住` `记忆` `清空` | 管理记忆 |

原理:音频用阿里云原生接口(`dashscope` SDK),`qwen3-omni-flash` 直接理解录音并生成语音。
因为模型限制"一次只能一种非文字输入",所以:
- 说话提问时 → 音频 + 画面描述文字(画面描述由后台每60秒"看一眼"生成)
- 打字提问时 → 图片 + 文字
- 记忆文件是 `kk_memory.json`(与文字版分开)
- **语音引擎(默认 `edge`)**:用微软 **edge-tts(晓晓等音色)**,自然度远超 qwen 原生语音,
  更接近豆包/真人。想切回 qwen 原生音色:`--tts omni`
- edge 音色:`--voice` 选择,默认 **晓晓 zh-CN-XiaoxiaoNeural**(女声,自然)
  - 女声:`zh-CN-XiaoxiaoNeural`(晓晓) / `zh-CN-XiaoyiNeural`(晓伊)
  - 男声:`zh-CN-YunxiNeural`(云希) / `zh-CN-YunjianNeural`(云健) / `zh-CN-YunyangNeural`(云扬,播报风)
- KK 回答默认**简短 + 1.35倍语速**:想更快 `--speed 1.6`,要原速 `--speed 1.0`
- ⚠️ 仅 `--tts omni` 模式下的 `Sunny` 是四川话口音;edge 模式所有音色都是标准普通话
- edge-tts 需要能联网访问微软服务;失败时自动降级为只显示文字

## 五、常见问题

- **打不开摄像头**:插好摄像头后加参数换编号 `--camera 1` 或 `--camera 2` 重试。
- **报错 401 / 无权限**:Key 复制错了,或该模型没开通,检查渠道控制台。
- **报错余额不足 / 429**:额度用完了,换免费渠道(智谱 glm-4v-flash)。
- **回答与画面不符**:把摄像头对准目标物体;光线暗会看不清,可加个小台灯。
- **网络慢/失败**:云端 API 需要联网,稳定网络下每次回答约 1~5 秒。

## 六、下一步可以做什么

1. **✅ 语音已完成**:麦克风录音直接给 `qwen3-omni-flash`,它听懂并生成语音回答,
   不需要额外的 whisper/edge-tts。
2. **主动播报**:写个定时器,让它对比场景记忆和当前画面,发现变化就主动"开口"告诉你
   (比如"窗外天黑了""有人进来了")。
3. **本地化**:以后想离线,可用 Ollama 跑 Qwen2.5-VL 小模型,接口几乎一样,只改 `--base-url`。
4. **接 ROS2**:以后想让这个"大脑"控制会动的机器人,把本程序的输出接到 ROS2 话题即可。
