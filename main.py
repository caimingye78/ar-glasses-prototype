#!/usr/bin/env python3
"""$0 手机 + Mac AR 眼镜原型 v0.1

链路：iPhone 连拍摄像头（Mac 上就是一个摄像头）或 Mac 内置摄像头
    → 本地 YOLOv8n 检测 + 追踪（5-10 fps，全部离线）
    → 画面中心十字 = 注视点代理（没有眼动仪，先用画面中心代替）
    → 只有中心 640x640 裁切图会发给 Gemini 看（空格键，或自动模式每 5 秒最多 1 次）
    → 答案叠加显示在画面上，并写入 answers.log；报出商品 + 价格时记入 shopping_list.json

不做的事（v0.1 明确排除）：人脸认名字（太重，且涉及他人隐私，留给 v0.2 单独做，
只认你自己提前录入的人）、眼动追踪、镜片显示。
30fps 视频绝不直接发给大模型：贵、慢、没必要。

Gemini 鉴权（按顺序试，密钥绝不写进代码）：
  1. 环境变量 GEMINI_API_KEY（Mac 上推荐：去 Google AI Studio 领免费 key，
     export GEMINI_API_KEY=... 写进 ~/.zshrc）
  2. 本 VM 的 custom.google-gemini 注册凭据（dynamic_credentials surrogate）
  两个都没有时，--no-gemini 模式仍可跑纯 YOLO；问 Gemini 时会明确报错而不是静默失败。

按键：空格 = 立刻问 Gemini 一次 ｜ A = 开关自动问答 ｜ S = 保存截图 ｜ Q = 退出
用法：
    python3 main.py --list-cameras
    python3 main.py --camera 1
    python3 main.py --no-gemini                    # 零 API 成本，只跑 YOLO
    python3 main.py --image testdata/street.jpg     # 无摄像头测试：单图检测 + 问 Gemini
    python3 main.py --image testdata/street.jpg --no-gemini
"""
import argparse
import base64
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SNAP_DIR = HERE / "snapshots"
ANSWERS_LOG = HERE / "answers.log"
SHOPPING_FILE = HERE / "shopping_list.json"
YOLO_MODEL = "yolov8n.pt"          # 约 6MB，首次运行自动下载
CROP_SIZE = 640                    # 发给 Gemini 的中心裁切边长
JPEG_QUALITY = 80
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_MODEL_DEFAULT = "gemini-3.5-flash-lite"  # 2026-12-09 实测可用；gemini-2.5-flash 已 404 下架

PROMPT = (
    "请用简体中文回答，只用 1-2 行短句：画面中心是什么东西？"
    "如果能看清商品名和价格，写成「商品：XXX；价格：数字」；"
    "如果能看清车牌号，写出车牌号；都没有就写「无商品、无车牌」。"
)

# ---------- Gemini ----------

def _apply_gemini_auth(req):
    """给请求加上 Gemini 鉴权；返回说明字符串，失败时抛错。
    优先环境变量 GEMINI_API_KEY；其次用 VM 已注册的 custom.google-gemini
    凭据（dynamic_credentials 会把 surrogate 放进 x-goog-api-key 请求头，
    真 key 只在服务端换出来，绝不进代码和日志）。"""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        req.add_header("x-goog-api-key", key)
        return "env GEMINI_API_KEY"
    try:
        sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
        from dynamic_credentials import add_surrogate_to_request
        add_surrogate_to_request(
            req, "custom.google-gemini",
            allowed_hosts=["generativelanguage.googleapis.com"])
        return "custom.google-gemini 注册凭据"
    except Exception as e:
        raise RuntimeError(
            "没有 Gemini 凭据：请 export GEMINI_API_KEY=你的免费 key，"
            f"或用 --no-gemini 只跑本地 YOLO（原因：{e}）")


def ask_gemini(jpeg_bytes: bytes, model: str) -> str:
    """把一张 JPEG 裁切图发给 Gemini，返回 1-2 行中文答案。密钥不进日志。"""
    import urllib.request
    import urllib.error

    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    body = {"contents": [{"parts": [
        {"text": PROMPT},
        {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
    ]}]}
    req = urllib.request.Request(
        f"{GEMINI_BASE}/models/{model}:generateContent",
        data=json.dumps(body).encode("utf-8"), method="POST")
    req.add_header("Content-Type", "application/json")
    _apply_gemini_auth(req)  # 环境变量 key，或 VM 注册凭据的 surrogate
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            out = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Gemini HTTP {e.code}: "
                           f"{e.read().decode('utf-8', errors='replace')[:300]}")
    try:
        return out["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError):
        raise RuntimeError(f"Gemini 返回无法解析：{json.dumps(out, ensure_ascii=False)[:300]}")


def log_answer(answer: str, model: str):
    stamp = datetime.now().isoformat(timespec="seconds")
    with open(ANSWERS_LOG, "a", encoding="utf-8") as f:
        f.write(f"{stamp} [{model}] {answer}\n")
    print(f"[{stamp}] Gemini: {answer}")


def maybe_add_to_shopping(answer: str):
    """尽力从答案里抠「商品：XXX；价格：数字」，抠到就记账并返回记录。"""
    m = re.search(r"商品[:：]\s*([^；;，,]+?)\s*[；;]?\s*价格[:：]\s*([\d]+(?:\.[\d]+)?)",
                  answer)
    if not m:
        return None
    item, price = m.group(1).strip(), float(m.group(2))
    records = []
    if SHOPPING_FILE.exists():
        try:
            records = json.loads(SHOPPING_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            records = []
    total = round(sum(r.get("price") or 0 for r in records) + price, 2)
    rec = {"time": datetime.now().isoformat(timespec="seconds"),
           "item": item, "price": price, "total": total}
    records.append(rec)
    SHOPPING_FILE.write_text(json.dumps(records, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    print(f"购物清单：+ {item} ¥{price}，累计 ¥{total}")
    return rec

# ---------- 中文叠加显示（OpenCV 自带字体不支持中文，用 PIL 画） ----------

def _find_cjk_font():
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",            # macOS
        "/System/Library/Fonts/STHeiti Light.ttc",        # macOS
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    for p in Path("/usr/share/fonts").rglob("*CJK-Regular.ttc"):
        return str(p)
    return None


def draw_text_cn(frame, text, x, y, size=22):
    """在画面左上画半透明底 + 中文文字；找不到中文字体时退回英文提示。"""
    from PIL import Image, ImageDraw, ImageFont
    text = " ".join(str(text).split())  # 答案常带换行：先压成一行再折行，否则 PIL 量宽会报错
    font_path = _find_cjk_font()
    lines, cur = [], ""
    for ch in text:  # 按字折行，每行约 24 字，最多 2 行
        cur += ch
        if len(cur) >= 24:
            lines.append(cur)
            cur = ""
    if cur:
        lines.append(cur)
    lines = lines[:2]
    if not font_path:
        cv2.putText(frame, "Gemini answer in console / answers.log",
                    (x, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 255), 2)
        return frame
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img, "RGBA")
    font = ImageFont.truetype(font_path, size)
    h = size * len(lines) + 16
    w = max(draw.textlength(line, font=font) for line in lines) + 16
    draw.rectangle([x, y, x + int(w), y + h], fill=(0, 0, 0, 160))
    for i, line in enumerate(lines):
        draw.text((x + 8, y + 8 + i * size), line, font=font, fill=(255, 255, 0))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

# ---------- 摄像头 ----------

def list_cameras(max_index=5):
    """逐个试 0..max_index-1，返回 [(index, 宽, 高)]。"""
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        ok, frame = cap.read()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            found.append((i, w, h))
        cap.release()
    return found


def centre_crop_jpeg(frame, size=CROP_SIZE):
    """取画面中心 size×size 裁切，返回 JPEG 字节（发给 Gemini 用）。"""
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    half = size // 2
    x0, y0 = max(0, cx - half), max(0, cy - half)
    x1, y1 = min(w, cx + half), min(h, cy + half)
    crop = frame[y0:y1, x0:x1]
    ok, buf = cv2.imencode(".jpg", crop,
                           [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("中心裁切图编码失败")
    return buf.tobytes(), (x0, y0, x1, y1)


def draw_frame(frame, results, crop_box, last_answer):
    """画检测框 + 注视点十字 + 中心裁切框 + Gemini 答案。"""
    if results is not None:
        for box in results.boxes:
            x0, y0, x1, y1 = (int(v) for v in box.xyxy[0].tolist())
            cls = results.names[int(box.cls[0])]
            conf = float(box.conf[0])
            tid = ""
            if box.id is not None:
                tid = f"#{int(box.id[0])} "
            label = f"{tid}{cls} {conf:.2f}"
            cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.putText(frame, label, (x0, max(20, y0 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.drawMarker(frame, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 28, 2)
    cv2.circle(frame, (cx, cy), 10, (0, 0, 255), 1)
    x0, y0, x1, y1 = crop_box
    cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 255, 0), 1)
    if last_answer:
        try:
            frame = draw_text_cn(frame, last_answer, 10, 10)
        except Exception as e:  # 叠加显示绝不能拖垮检测主流程
            print(f"中文叠加显示失败（答案见 answers.log）：{e}")
            cv2.putText(frame, "Gemini answer in answers.log",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255), 2)
    return frame

# ---------- 主流程 ----------

def run_image_mode(args, model):
    """无摄像头测试：单图检测，可选问 Gemini，结果存 snapshots/，不弹窗。"""
    frame = cv2.imread(args.image)
    if frame is None:
        print(f"读不到图片：{args.image}")
        return 2
    results = model.predict(frame, verbose=False, imgsz=640, conf=0.35)[0]
    names = [results.names[int(b.cls[0])] for b in results.boxes]
    print(f"图片 {args.image} {frame.shape[1]}x{frame.shape[0]}："
          f"检出 {len(names)} 个目标：{names}")
    jpeg, crop_box = centre_crop_jpeg(frame)
    answer = ""
    if not args.no_gemini:
        try:
            answer = ask_gemini(jpeg, args.model)
            log_answer(answer, args.model)
            maybe_add_to_shopping(answer)
        except Exception as e:
            print(f"Gemini 问答失败（检测结果不受影响）：{e}")
    out = draw_frame(frame.copy(), results, crop_box, answer)
    SNAP_DIR.mkdir(exist_ok=True)
    out_path = SNAP_DIR / f"annotated_{Path(args.image).stem}.jpg"
    cv2.imwrite(str(out_path), out)
    print(f"标注图已保存：{out_path}")
    return 0


def run_live(args, model):
    if args.list_cameras:
        cams = list_cameras()
        print("可用摄像头：" + (str(cams) if cams else "一个都没有"))
        return 0
    print("正在打开摄像头……（iPhone 连拍摄像头：先确认 iPhone 与 Mac 同一 Apple ID、"
          "蓝牙/Wi-Fi 开着，并在 FaceTime 里能选到 iPhone 摄像头）")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cams = list_cameras()
        print(f"打不开摄像头 {args.camera}。当前能打开的摄像头：{cams or '无'}")
        print("排查：1) FaceTime 里先选一次 iPhone 摄像头；"
              "2) 换 --camera <编号>，用 --list-cameras 看编号；"
              "3) 无摄像头可用时先跑 python3 main.py --image testdata/street.jpg")
        return 2
    auto = not args.no_auto
    last_ask = 0.0
    last_answer = ""
    frame_no = 0
    results = None
    print("窗口已打开。空格=问 Gemini ｜ A=开关自动问答 ｜ S=截图 ｜ Q=退出")
    print(f"自动问答：{'开' if auto else '关'}，间隔 ≥{args.gemini_interval} 秒，"
          f"模型 {args.model}，--no-gemini 时不发任何请求")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("摄像头断流，退出。")
            break
        frame_no += 1
        if frame_no % 3 == 1:  # 每 3 帧检测 1 次，省电省算力
            results = model.track(frame, persist=True, verbose=False,
                                  imgsz=640, conf=0.35)[0]
        jpeg, crop_box = centre_crop_jpeg(frame)
        now = time.time()
        want = (auto and now - last_ask >= args.gemini_interval)
        cv2.imshow("AR Glasses Prototype v0.1 (Q 退出)", draw_frame(
            frame.copy(), results, crop_box, last_answer))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if key in (ord("s"), ord("S")):
            SNAP_DIR.mkdir(exist_ok=True)
            p = SNAP_DIR / f"snapshot_{datetime.now():%Y%m%d_%H%M%S}.jpg"
            cv2.imwrite(str(p), frame)
            print(f"截图已保存：{p}")
        if key in (ord("a"), ord("A")):
            auto = not auto
            print(f"自动问答：{'开' if auto else '关'}")
        if key == 32:  # 空格：立刻问，但 1 秒内不重复发
            want = now - last_ask >= 1.0
        if want and not args.no_gemini:
            last_ask = now
            try:
                last_answer = ask_gemini(jpeg, args.model)
                log_answer(last_answer, args.model)
                maybe_add_to_shopping(last_answer)
            except Exception as e:
                last_answer = f"Gemini 失败：{e}"
                print(last_answer)
    cap.release()
    cv2.destroyAllWindows()
    return 0


def main():
    p = argparse.ArgumentParser(description="AR 眼镜 $0 原型：手机摄像头 + Mac 本地 YOLO + Gemini 看中心")
    p.add_argument("--camera", type=int, default=0, help="摄像头编号（默认 0）")
    p.add_argument("--list-cameras", action="store_true", help="列出可用摄像头后退出")
    p.add_argument("--image", help="单图测试模式：不打开摄像头，对这张图检测")
    p.add_argument("--no-gemini", action="store_true", help="只跑本地 YOLO，不发任何 API 请求")
    p.add_argument("--model", default=GEMINI_MODEL_DEFAULT, help="Gemini 视觉模型")
    p.add_argument("--gemini-interval", type=float, default=5.0,
                   help="自动问答最小间隔（秒），默认 5")
    p.add_argument("--no-auto", action="store_true", help="关掉自动问答，只用空格手动问")
    args = p.parse_args()

    from ultralytics import YOLO
    print(f"加载 YOLO 模型 {YOLO_MODEL}（首次运行自动下载约 6MB）……")
    model = YOLO(YOLO_MODEL)
    if args.image or args.list_cameras:
        if args.list_cameras:
            cams = list_cameras()
            print("可用摄像头：" + (str(cams) if cams else "一个都没有"))
            return 0
        return run_image_mode(args, model)
    return run_live(args, model)


if __name__ == "__main__":
    sys.exit(main())
