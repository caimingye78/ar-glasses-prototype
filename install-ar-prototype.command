#!/bin/bash
# install-ar-prototype.command — 在 Mac 上安装 AR 眼镜 $0 原型
#
# 跑法（MuseLink 写到 Mac 的文件默认没有执行权限，双击会报“没有正确的访问权限”，
# 所以不要只双击，用下面这行）：
#     bash ~/Downloads/install-ar-prototype.command
#
# 它会做：新建 ~/ar-glasses-prototype/，从本脚本所在目录复制 main.py /
# requirements.txt / README.md / test_gemini_vision.py / testdata，建 venv，
# 装依赖，预下载 yolov8n.pt（约 6MB）。不装任何付费软件，不写任何密钥。
# Gemini key 请事后自己 export（见 README.md），本脚本不碰密钥。
set -e
SRC="$(cd "$(dirname "$0")" && pwd)"
DEST="$HOME/ar-glasses-prototype"

echo "== AR 眼镜原型安装 =="
echo "来源目录：$SRC"
echo "安装到：$DEST"

for f in main.py requirements.txt README.md test_gemini_vision.py; do
  if [ ! -f "$SRC/$f" ]; then
    echo "缺文件：$SRC/$f"
    echo "请确认 main.py / requirements.txt / README.md / test_gemini_vision.py"
    echo "和本脚本在同一个文件夹（~/Downloads）里，再跑一次。"
    exit 1
  fi
done

mkdir -p "$DEST/snapshots" "$DEST/testdata"
cp "$SRC/main.py" "$SRC/requirements.txt" "$SRC/README.md" "$SRC/test_gemini_vision.py" "$DEST/"
[ -d "$SRC/testdata" ] && cp "$SRC/testdata/"*.jpg "$DEST/testdata/" 2>/dev/null || true

if ! command -v python3 >/dev/null 2>&1; then
  echo "没找到 python3：请先装 Xcode Command Line Tools：xcode-select --install"
  exit 1
fi
echo "python3：$(python3 --version)"

cd "$DEST"
[ -d .venv ] || python3 -m venv .venv
./.venv/bin/pip install -q --upgrade pip
./.venv/bin/pip install -q -r requirements.txt
echo "正在预下载 YOLO 模型 yolov8n.pt（约 6MB，首次一次）……"
./.venv/bin/python -c "from ultralytics import YOLO; YOLO('yolov8n.pt'); print('YOLO 模型就绪')"

echo ""
echo "== 装好了 =="
echo "下一步（在终端里跑）："
echo "  cd ~/ar-glasses-prototype && source .venv/bin/activate"
echo "  python3 main.py --list-cameras        # 先看 iPhone 摄像头是几号"
echo "  python3 main.py --camera 1            # 把 1 换成 iPhone 的编号"
echo ""
echo "要问 Gemini：先去 Google AI Studio 领免费 key，写进 ~/.zshrc："
echo "  export GEMINI_API_KEY=你的key"
echo "不想配 key：python3 main.py --no-gemini（纯本地 YOLO，零成本）"
echo "按键：空格=问 Gemini ｜ A=自动问答开关 ｜ S=截图 ｜ Q=退出"
