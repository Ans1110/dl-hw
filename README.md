# 台灣旅遊行程助理（起始專案）

跟著 `ai_engineering_tutorial_3.html` 的 **Part VII 專題：台灣旅遊行程助理** 一章一章完成。
這個專案已經能執行，但每一題要你寫的函式目前是 `raise NotImplementedError(...)`；題目、提示、驗收指令都在教學裡。

```bash
uv venv ~/.venvs/travel-assistant                             # 虛擬環境放在 iCloud 同步範圍外
ln -s ~/.venvs/travel-assistant .venv                         # 要先建立再連結：連到不存在的資料夾時 uv sync 會失敗
uv sync
cp .env.example .env        # 金鑰可以之後再填
uv run pytest               # 失敗的測試 = 還沒完成的題目
```

| 章 | 里程碑 | 測試 |
|---|---|---|
| 1 | 開發環境與本機 LLM | `tests/test_m0_*.py` |
| 2 | 資料層 | `tests/test_m1_*.py` |
| 3 | NLU | `tests/test_m2_*.py` |
| 4 | 景點知識庫 | `tests/test_m3_*.py` |
| 5 | 排程器 | `tests/test_m4_*.py` |
| 6 | 對話流程 | `tests/test_m5_*.py` |
| 7 | Web App | `tests/test_m6_*.py` |
| 8 | 評估與完善 | `tests/test_m7_*.py` |

設計說明見 [PLAN.md](PLAN.md)。
