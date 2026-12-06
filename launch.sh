#!/bin/zsh
APP_DIR="/Users/m4/.gemini/antigravity/scratch/medical-epub-translator"
cd "$APP_DIR" || exit 1

export PATH="/opt/homebrew/bin:/usr/local/bin:/Applications/Ollama.app/Contents/Resources:$PATH"

# Let Ollama translate 6 paragraphs at once (the app sends 6 chunks across 2 chapters).
# Ollama.app reads this from launchctl; restart it once if it was running with another setting.
if [ "$(launchctl getenv OLLAMA_NUM_PARALLEL)" != "6" ]; then
    launchctl setenv OLLAMA_NUM_PARALLEL 6
    if pgrep -xq Ollama; then
        osascript -e 'quit app "Ollama"' >/dev/null 2>&1
        sleep 3
    fi
fi

# Start Ollama (used for offline Tencent Hy-MT3 translation) if it is not already running
if ! curl -s -m 2 http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    if [ -d "/Applications/Ollama.app" ]; then
        open -g -a Ollama
        for i in {1..20}; do curl -s -m 1 http://127.0.0.1:11434/api/tags >/dev/null 2>&1 && break; sleep 0.5; done
    elif command -v ollama >/dev/null 2>&1; then
        OLLAMA_NUM_PARALLEL=6 nohup ollama serve >/tmp/ollama_serve.log 2>&1 &
    fi
fi

if ! lsof -i :8000 -sTCP:LISTEN >/dev/null 2>&1; then
    nohup "$APP_DIR/.venv/bin/uvicorn" backend.main:app --host 0.0.0.0 --port 8000 >/tmp/medical_epub_translator.log 2>&1 &
    # Wait up to 15 seconds for uvicorn to start listening
    for i in {1..30}; do
        if lsof -i :8000 -sTCP:LISTEN >/dev/null 2>&1; then
            break
        fi
        sleep 0.5
    done
fi

if [ -d "/Applications/Google Chrome.app" ]; then
    open -na "Google Chrome" --args --app="http://127.0.0.1:8000"
else
    open "http://127.0.0.1:8000"
fi
