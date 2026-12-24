"""在終端機和助理對話：uv run python scripts/chat.py（輸入 q 離開）"""
import time

from travel_assistant.agent.factory import build_assistant


def main():
    a = build_assistant()
    print("助理準備好了。")
    while True:
        text = input("\n你：").strip()
        if text in ("q", "quit", "exit"):
            break
        t0 = time.time()
        print(f"助理：{a.send('cli', text)}\n（{time.time() - t0:.1f} 秒）")


if __name__ == "__main__":
    main()
