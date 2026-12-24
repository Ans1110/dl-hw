"""人工檢查 llm_candidates.json 之後，把不合格的刪掉，存成 llm_augmented.json。

REJECT 的每一項都是人工看過、判斷不合格的句子；原因寫在註解。
uv run python scripts/apply_review.py
"""
import json
from pathlib import Path

REJECT = {
    # --- 句子不通順、語意改變 ---
    "{DATE}想去{TO}從{FROM}玩{DUR}的時候", "{DATE}我想去{TO}之前先從{FROM}開始玩{DUR}",
    "{DATE}這幾天打算從{FROM}起飛去{TO}玩{DUR}", "想去{TO}玩{DUR}的有{PEOPLE}，預算{BUDGET}。",
    "{TO}玩{DUR}的有{PEOPLE}，預算{BUDGET}。", "{TO}那一週{DUR}的行程怎麼排比較好？",
    "{TO}那幾天{DUR}的行程怎麼排比較合理？", "{PEOPLE}在{DATE}想搭{TRANS}去{TO}玩{DUR}有人",
    "{DUR}待在{TO}想去，有{SPOT}當然更好。", "出發去{TO}，{FROM}{DUR}，預算{BUDGET}，幫我安排一下。",
    "{DATE}最近想去看看{TO}", "走走{TO}，{DATE}有空要去看看",
    "到{TO}的{TRANS}票價多少{FROM}", "{FROM}前往{TO}的{TRANS}票價是幾錢", "到{SPOT}搭什麼車去{TO}？",
    "去{TO}到{SPOT}搭什麼交通工具？", "去{TO}搭什麼車比較適合到{SPOT}？", "去{TO}到{SPOT}選什麼車比較好？",
    "{PREF}的部分有什麼可以推薦的{TO}？", "附近還有什麼好玩的{SPOT}？", "有沒有{PREF}一點的{TO}推薦呢",
    "可以推薦一些{PREF}的{TO}嗎", "去{TO}的{DATE}有什麼推薦？", "{TO}的{DATE}有什麼好玩的地方？",
    "有什麼推薦的{TO}去處在{DATE}？", "去哪裡玩都好{TO}{PREF}", "想請{TO}{PREF}推薦個好地方去",
    "可以請{TO}{PREF}給個遊玩建議嗎？去哪裡比較好玩？", "聽說{TO}{PREF}有推薦的景點嗎？去哪裡好呢？",
    "別把明天排著去{SPOT}", "明天安排別去{SPOT}了", "加個{PREF}附近的景點看看",
    "去了{SPOT}實在不太開心，換個地方試試看。", "參加第一天的{SPOT}活動", "來到第一天的{SPOT}",
    "在第一天造訪{SPOT}", "改成{PEOPLE}人數", "太趕了，行程改長一點{DUR}。", "我們得把行程拉長一點{DUR}。",
    "要約個位子嗎{SPOT}", "{SPOT}這星期一有上班嗎？", "有開{SPOT}嗎？是星期一耶。",
    # --- 意圖變了：「改成…{DUR}」變成在問要多久；「去{TO}當然好了」不是修改行程 ---
    "改成這趟行程要花多少時間呢{DUR}", "改成要花多久時間呢{DUR}", "改成這趟旅行大約要花多少時間{DUR}",
    "改成可以告訴我這趟行程的大致時間嗎{DUR}", "改成這趟出遊預計要花多久{DUR}",
    "去{TO}當然好了", "{TO}去吧，沒問題", "好啦，去{TO}吧", "去{TO}真開心", "{TO}去就對了",
    "出發日期是{DATE}", "{DATE}就要出發囉", "打算{DATE}出發", "{DATE}見面見面", "約在{DATE}出發",
    "有沒有推薦{PREF}周邊的景點呢", "你說要改預算對吧，就改成{BUDGET}吧",
    "今天心情不錯，有什麼好玩的事嗎", "最近有沒有什麼好玩的", "今天天氣真好，適合出去走走",
    "這樣可以嗎",                                       # 是問句，不是確認
    "幫我查一下明天的出行塞車狀況",                       # 交通狀況和旅遊有關，不算範圍外
    # --- 助理的口吻（使用者不會這樣說）---
    "推薦去{TO}的話，適合{PREF}的景點有很多哦！", "去{TO}一定要去看看適合{PREF}的地方！",
    "想推薦個適合{PREF}的景點在{TO}。", "辛苦了，有什麼需要幫忙的嗎",
    # --- 混入英文 ---
    "{DATE}想在{TO}玩{DUR}，請幫我安排一下 itinerary。", "來個{TO}的{PREF}之旅，{DUR}的行程 Planner。",
    "想請 Planner 幫忙來趟{TO}的{PREF}之旅，{DUR}。", "Planner，拜託幫我來趟{TO}的{PREF}之旅，{DUR}的哦。",
    "去哪裡比較Cheap點呢{FROM}到{TO}", "從{DATE}earliest 幾點從{FROM}到{TO}的{TRANS}",
    "想問{DATE}earliest 幾點有從{FROM}到{TO}的{TRANS}", "{DATE}earliest 去{TO}的{TRANS}幾點可以出發從{FROM}",
    "從{FROM}到{TO}的{TRANS}earliest{DATE}幾點出發", "{SPOT}對小孩來說 comfy 不？", "{SPOT}-Free嗎？",
    "幫我查一下德國的時Zone是什麼",
    # --- 提示詞外洩、轉換錯誤 ---
    "每行一句，不要編號，不要其他說明。",                 # 模型把我們的指令當成一句話輸出
    "我想了解一下機器學習的演演算法",                     # OpenCC 重複轉換（已修正 to_taiwan）
}


def main():
    src = Path("data/nlu/llm_candidates.json")
    d = json.loads(src.read_text(encoding="utf-8"))
    kept, dropped = {"templates": {}, "no_slot": {}}, 0
    for part in ("templates", "no_slot"):
        for intent, rows in d[part].items():
            kept[part][intent] = [r for r in rows if r not in REJECT]
            dropped += len(rows) - len(kept[part][intent])
    missing = REJECT - {r for part in d.values() for rows in part.values() for r in rows}
    assert not missing, f"REJECT 裡有候選檔沒有的句子：{missing}"
    out = Path("data/nlu/llm_augmented.json")
    out.write_text(json.dumps(kept, ensure_ascii=False, indent=1), encoding="utf-8")
    total = sum(len(v) for part in d.values() for v in part.values())
    print(f"候選 {total} 句，刪除 {dropped} 句，保留 {total - dropped} 句 → {out}")


if __name__ == "__main__":
    main()
