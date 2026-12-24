git clone https://github.com/Ans1110/dl-hw.git
cd dl-hw
uv sync

# 下載本機語言模型，並確認 Ollama 正在執行
ollama pull qwen2.5:7b

# 設定檔
cp .env.example .env

# 下載景點開放資料，產生 data/attractions.jsonl
uv run python scripts/build_attractions.py

# 訓練語意理解模型
uv run python scripts/train_nlu.py

# 啟動
uv run uvicorn travel_assistant.web.app:app --app-dir src --port 8000