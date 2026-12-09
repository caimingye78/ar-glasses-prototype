#!/usr/bin/env python3
"""把一张图片发给 Gemini 看，验证哪个免费模型真的能看图。

用法：
    python3 test_gemini_vision.py --model gemini-2.5-flash --image testdata/street.jpg
    python3 test_gemini_vision.py --model gemini-3.8-flash --image testdata/street.jpg

复用 ~/workspace/custom-connectors/custom.google-gemini/bin/gemini.py 的鉴权方式：
已注册的 custom.google-gemini 凭据经 dynamic_credentials 换成 surrogate，
放在 x-goog-api-key 请求头里发给 generativelanguage.googleapis.com。
密钥本身绝不会出现在命令行、日志或文件里。
"""
import argparse
import base64
import json
import sys
import urllib.request
import urllib.error

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import add_surrogate_to_request, read_json_response

BASE = "https://generativelanguage.googleapis.com/v1beta"
ALLOWED = ["generativelanguage.googleapis.com"]

PROMPT = (
    "请用简体中文回答，只用 1-2 行短句：画面中心是什么东西？"
    "如果能看清商品名和价格，写成「商品：XXX；价格：数字」；"
    "如果能看清车牌号，写出车牌号；都没有就写「无商品、无车牌」。"
)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("redirect refused, verify the endpoint")


def ask_vision(model: str, image_path: str, prompt: str = PROMPT) -> dict:
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    body = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
            ]
        }]
    }
    req = urllib.request.Request(
        f"{BASE}/models/{model}:generateContent",
        data=json.dumps(body).encode("utf-8"), method="POST")
    req.add_header("Content-Type", "application/json")
    add_surrogate_to_request(req, "custom.google-gemini", allowed_hosts=ALLOWED)
    try:
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=60) as resp:
            return read_json_response(resp)
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode('utf-8', errors='replace')}",
              file=sys.stderr)
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description="测试 Gemini 看图（免费层）")
    p.add_argument("--model", default="gemini-3.5-flash-lite")  # 2026-12-09 实测可用；2.5-flash 已下架 404
    p.add_argument("--image", default="testdata/street.jpg")
    p.add_argument("--prompt", default=PROMPT)
    args = p.parse_args()
    out = ask_vision(args.model, args.image, args.prompt)
    try:
        text = out["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError):
        text = json.dumps(out, ensure_ascii=False)
    print(f"模型: {args.model}")
    print(f"图片: {args.image}")
    print(f"回答: {text.strip()}")
    print(f"用量: {json.dumps(out.get('usageMetadata', {}), ensure_ascii=False)}")


if __name__ == "__main__":
    main()
