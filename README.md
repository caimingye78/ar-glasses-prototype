# AR 眼镜 $0 原型 v0.1 — 手机 + Mac

把 iPhone 当成眼睛、Mac 当成大脑，复刻 @cabbitar 那条“AR 眼镜接 Claude”
帖子里 70% 的体验，**硬件成本 0 元**（用的就是你已有的 iPhone + Mac）。

## 能做什么

- iPhone 连拍摄像头（Mac 上就是一个普通摄像头）或 Mac 内置摄像头实时取画面
- 本地 YOLOv8n 在 Mac 上检测 + 追踪：人、车、公交车、红绿灯等，全部离线，5-10 fps
- 画面中心红色十字 = **注视点代理**：没有眼动仪，先用“画面正中心 = 你在看的东西”代替
- 只有中心 640×640 裁切图会发给 Gemini 看：按空格立刻问，或自动模式每 5 秒最多问 1 次
- Gemini 用 1-2 行简体中文回答画面中心是什么、能不能看清价格 / 车牌
- 报出商品 + 价格时，自动记入 `shopping_list.json`（商品、价格、累计总额）
- 答案同时写进 `answers.log`（带时间戳），截图存进 `snapshots/`

## 明确不做的事（v0.1）

- **不认人脸、不报名字**：`face_recognition` / dlib 太重，且拍路人认身份有隐私和法律风险。
  人脸识别是 v0.2 的独立模块，只认你自己提前录入的人。
- **没有眼动追踪**：市面消费级眼镜都没有开放的内置眼动摄像头，见可行性评估。
- **没有镜片显示**：答案显示在 Mac 窗口里，先验证“看哪、问哪”这个闭环。
- **绝不把 30fps 视频发给大模型**：贵、慢、没必要。本地先检测，大模型只看一张裁切图。

## 怎么跑（Mac）

```bash
bash ~/Downloads/install-ar-prototype.command   # 先装一次（见下）
cd ~/ar-glasses-prototype
source .venv/bin/activate
python3 main.py --list-cameras                  # 看 iPhone 摄像头是几号
python3 main.py --camera 1                      # 把 1 换成 iPhone 的编号
```

第一次运行会自动下载 `yolov8n.pt`（约 6MB）。

### Gemini 免费 key（只在要问 Gemini 时需要）

1. 去 Google AI Studio（aistudio.google.com）领一个免费 API key
2. 写进 `~/.zshrc`，只写一次：
   ```bash
   export GEMINI_API_KEY=你的key
   ```
   然后 `source ~/.zshrc`。**key 只留在你自己 Mac 的配置文件里，绝不发给任何人、不写进代码。**
3. 不想配 key 也能玩：`python3 main.py --no-gemini`，纯本地 YOLO，零 API 成本。

### 按键

| 键 | 作用 |
|---|---|
| 空格 | 立刻问 Gemini 一次（画面中心裁切图） |
| A | 开关自动问答（默认开，每 5 秒最多 1 次） |
| S | 保存截图到 `snapshots/` |
| Q | 退出 |

### 无摄像头测试

```bash
python3 main.py --image testdata/street.jpg              # 单图检测 + 问 Gemini
python3 main.py --image testdata/street.jpg --no-gemini  # 只检测，不花 API
python3 test_gemini_vision.py --model gemini-3.5-flash-lite --image testdata/street.jpg
```

## 成本

- 硬件：$0（iPhone + Mac 已有）
- YOLO：$0（本地运行）
- Gemini：免费层。实测可用的模型见 `test_gemini_vision.py` 的验证记录；
  如果某模型报 404（已下架）或 429（该模型无免费额度），换 `--model gemini-3.8-flash` 再试。

## 隐私提醒

只在你自己的东西、或已征得同意的人身上测试。不要在公共场合对路人做
人脸识别、不要批量读路人车牌并记录。购物清单只记你自己买的东西。

## 文件

- `main.py` — 原型本体（摄像头 / YOLO / Gemini / 购物清单 / 叠加显示）
- `test_gemini_vision.py` — 单图发给 Gemini 的验证脚本
- `requirements.txt` — 依赖（Mac 用 `opencv-python` 含窗口显示）
- `testdata/street.jpg` — Ultralytics 官方演示街景图（bus.jpg），用于无摄像头测试
- `answers.log` / `shopping_list.json` / `snapshots/` — 运行时自动生成

## 已知限制

- 连续推流时 iPhone / 眼镜类设备续航只有半小时到一小时量级；先短时间试。
- Gemini 一次往返约 2-5 秒，不是真实时：适合“看一眼、问一句”，不适合高速追踪。
- iPhone 连拍摄像头要求 iPhone 与 Mac 同一 Apple ID、蓝牙和 Wi-Fi 都开着；
  若 `main.py` 打不开，先在 FaceTime 里选一次 iPhone 摄像头，再用 `--list-cameras` 看编号。
- 画面中心 ≠ 真实注视点：你转头时中心会跟着动，低头看手机时中心是地面。
  这是 v0.1 故意接受的近似，真眼动要等 v0.2 的外挂硬件。
