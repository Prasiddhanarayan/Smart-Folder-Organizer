#!/usr/bin/env bash
# One-command local setup for Smart Folder Organizer (macOS / Linux)
set -euo pipefail

cd "$(dirname "$0")"

echo "📂 Setting up Smart Folder Organizer..."

# 1. Pick Python 3
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || true)}"
if [ -z "$PYTHON_BIN" ]; then
  echo "❌ Python 3 not found. Please install Python 3.10+ (e.g., brew install python)."
  exit 1
fi
echo "✅ Using Python: $($PYTHON_BIN --version)"

# 2. Create isolated virtual environment
if [ ! -d ".venv" ]; then
  echo "🔧 Creating virtual environment (.venv)..."
  "$PYTHON_BIN" -m venv .venv
fi

# 3. Install dependencies
echo "📦 Installing Python dependencies..."
.venv/bin/pip install --upgrade pip -q
.venv/bin/pip install -r requirements.txt -q

# 4. Create safe local folders & default personal profile template
mkdir -p test_inbox sorted_output demo models
if [ ! -f "models/face_detection_yunet_2023mar.onnx" ] || [ ! -f "models/face_recognition_sface_2021dec.onnx" ]; then
  echo "🧠 Downloading offline OpenCV YuNet + SFace face models (~37 MB)..."
  .venv/bin/python -c "from src.face_engine import ensure_face_models; ensure_face_models()" || true
fi
if [ ! -f "user_context.yaml" ] && [ -f "user_context.example.yaml" ]; then
  cp user_context.example.yaml user_context.yaml
  echo "📝 Created user_context.yaml from template (edit in the app's 'My Profile' tab)."
fi

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
  echo "🔑 Created .env from .env.example (optional: add GEMINI_API_KEY, or use 100% offline Ollama)."
fi

chmod +x Launch_Organizer.command 2>/dev/null || true

# 5. Place clickable localhost launcher directly on Desktop
REPO_DIR="$(pwd)"
SHORTCUT="$HOME/Desktop/Smart Folder Organizer.command"
cat > "$SHORTCUT" <<EOF
#!/usr/bin/env bash
set -euo pipefail
URL="http://localhost:8501"
if curl -sf "\$URL/_stcore/health" >/dev/null 2>&1; then
  open "\$URL"
  exit 0
fi
cd "$REPO_DIR"
(sleep 2 && open "\$URL" 2>/dev/null || true) &
exec .venv/bin/streamlit run app.py --server.port 8501 --server.headless true
EOF
chmod +x "$SHORTCUT"

echo ""
echo "🎉 Setup complete!"
echo "👉 Double-click 'Smart Folder Organizer.command' on your Desktop to open http://localhost:8501"
echo "📂 Pick any folder right inside the app (Downloads, Desktop, Documents, or Browse...)."
