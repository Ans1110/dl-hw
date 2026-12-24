"""下載觀光署景點開放資料，轉成 data/attractions.jsonl。

uv run python scripts/build_attractions.py
"""

from collections import Counter

from travel_assistant.config import get_settings
from travel_assistant.data.attractions import download, load_folder, save_jsonl


def main():
    folder = download(
        get_settings().cache_path.parent / "opendata"
    )  # 原始檔 16 MB，不放專案資料夾
    items = load_folder(folder)
    save_jsonl(items, "data/attractions.jsonl")
    print(f"{len(items)} 個景點 → data/attractions.jsonl")
    print("各城市：", dict(Counter(a.city for a in items).most_common()))
    print(
        "有營業時間：",
        sum(a.hours is not None for a in items),
        "  有門票資訊：",
        sum(a.fee is not None for a in items),
    )


if __name__ == "__main__":
    main()
