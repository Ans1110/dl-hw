"""用模板產生「有標註」的訓練句子：一次同時得到意圖標籤和槽位標籤。

模板句的缺點是句型單調（模型會背句型），所以：
1. 測試集用人工寫的句子（data/nlu/test_human.jsonl），不用模板句；
2. 再用本機 LLM 改寫一部分模板句，增加句型變化（paraphrase.py）。
"""
import random

from travel_assistant.nlu.schema import Example, parse_annotated

V = {
    "FROM": ["台北", "新北", "台中", "台南", "高雄", "花蓮", "桃園", "新竹", "嘉義", "板橋", "台北車站", "左營"],
    "TO": ["台北", "新北", "台中", "台南", "高雄", "花蓮", "台東", "宜蘭", "嘉義", "墾丁", "府城", "臺南", "臺中", "淡水", "九份"],
    "DATE": ["明天", "後天", "這週六", "下週六", "下週五", "這個週末", "週末", "12月5日", "十二月二十號", "1/10",
             "下個月", "元旦", "過年", "連假", "下週三早上", "明天早上", "今天下午", "聖誕節", "下禮拜天"],
    "DUR": ["一天", "兩天", "三天", "四天", "五天", "兩天一夜", "三天兩夜", "四天三夜", "一日遊", "一週", "半天"],
    "TRANS": ["高鐵", "台鐵", "火車", "客運", "開車", "自強號", "區間車", "機車"],
    "PEOPLE": ["兩個人", "三個人", "一家四口", "一個人", "我們四個", "兩大一小", "我跟我女友", "五個朋友", "爸媽和我"],
    "BUDGET": ["一萬", "五千", "兩萬以內", "一萬五", "3000元", "八千塊", "兩萬五", "一萬塊", "6000"],   # 只標金額，不含「預算」
    "PREF": ["美食", "親子", "古蹟", "夜市", "自然", "文青", "博物館", "老街", "海邊", "拍照", "溫泉", "廟宇",
             "咖啡廳", "步道", "室內", "不要太累"],
    "SPOT": ["國立故宮博物院", "故宮", "中正紀念堂", "艋舺龍山寺", "西門町", "北投溫泉博物館", "淡水老街", "九份老街",
             "十分老街", "野柳地質公園", "審計新村", "宮原眼科", "國立自然科學博物館", "高美濕地", "赤崁樓",
             "安平古堡", "神農街", "奇美博物館", "林百貨", "安平樹屋", "旗津", "佛光山", "衛武營", "七星潭",
             "清水斷崖", "東大門夜市", "松園別館", "鯉魚潭", "士林夜市", "台北101", "駁二", "逢甲夜市"],
}

TEMPLATES = {
    "plan_trip": [
        "{DATE}想從{FROM}去{TO}玩{DUR}", "幫我排{TO}{DUR}的行程", "{PEOPLE}想去{TO}玩{DUR}，預算{BUDGET}",
        "{DATE}要去{TO}，幫我規劃{DUR}", "想安排{TO}{DUR}，偏好{PREF}", "請規劃一趟{TO}的{PREF}之旅，{DUR}",
        "{PEOPLE}{DATE}從{FROM}出發去{TO}", "{TO}{DUR}怎麼排比較好", "我想去{TO}玩，預算{BUDGET}，{PEOPLE}",
        "幫我安排{DATE}{TO}{DUR}的{PREF}行程", "{DATE}{PEOPLE}想搭{TRANS}去{TO}玩{DUR}", "排個{TO}行程，想去{SPOT}",
        "想去{TO}待{DUR}，有{SPOT}更好", "{FROM}出發，{TO}{DUR}，預算{BUDGET}，幫我排", "幫我規劃{TO}行程",
        "{DATE}想去{TO}走走", "可以幫我排{DUR}的{TO}嗎", "要帶{PEOPLE}去{TO}，{DUR}，喜歡{PREF}",
    ],
    "query_transport": [
        "{FROM}到{TO}搭{TRANS}要多久", "{DATE}有沒有{FROM}到{TO}的{TRANS}", "從{FROM}去{TO}怎麼去最快",
        "{FROM}到{TO}的{TRANS}票價多少", "{FROM}去{TO}搭什麼比較便宜", "{DATE}從{FROM}到{TO}最早的{TRANS}幾點",
        "從{FROM}到{SPOT}要怎麼去", "{TO}到{SPOT}搭什麼車", "{FROM}到{TO}{TRANS}還是{TRANS}比較好",
        "{PEOPLE}從{FROM}去{TO}，交通怎麼安排", "去{SPOT}可以搭{TRANS}嗎", "{FROM}到{TO}開車多久",
    ],
    "recommend": [
        "{TO}有什麼{PREF}推薦", "推薦{TO}適合{PREF}的景點", "{TO}哪裡好玩", "{TO}有什麼必去的地方",
        "{PEOPLE}去{TO}適合去哪", "{TO}附近有沒有{PREF}", "推薦幾個{TO}的{PREF}", "{SPOT}附近還有什麼好玩的",
        "{DATE}去{TO}有什麼推薦", "想找{TO}的{PREF}，有推薦嗎", "{TO}{PREF}去哪裡好",
    ],
    "modify_plan": [
        "第二天不要去{SPOT}", "改成{DUR}", "可以把交通換成{TRANS}嗎", "改成{DATE}出發", "多加一個{PREF}的景點",
        "預算改成{BUDGET}", "不要{SPOT}了，換一個", "第一天加入{SPOT}", "人數改成{PEOPLE}", "把{SPOT}換成{SPOT}",
        "行程太趕了，改成{DUR}", "改去{TO}好了", "回程改搭{TRANS}", "把最後一天刪掉", "可以多排一點{PREF}嗎",
        "不想去{PREF}，換成{PREF}",
    ],
    "ask_info": [
        "{SPOT}幾點開門", "{SPOT}門票多少", "{SPOT}要預約嗎", "{SPOT}星期一有開嗎", "{SPOT}大概要逛多久",
        "{SPOT}有停車場嗎", "{SPOT}適合帶小孩嗎", "{SPOT}在哪裡", "{SPOT}是免費的嗎", "{SPOT}的營業時間",
    ],
    "chitchat": ["你好", "嗨", "謝謝你", "早安", "你是誰", "你會做什麼", "辛苦了", "晚安", "哈哈", "掰掰",
                 "你好厲害", "在嗎", "我先去忙", "嗯嗯", "你叫什麼名字", "今天心情不錯"],
    "confirm": ["好", "好啊", "就這樣", "可以", "沒問題", "確認", "OK", "就照這個排", "好的，謝謝", "行",
                "這樣很好", "就決定是這個", "好喔，就這個行程", "對", "可以，就這樣安排", "嗯，確定"],
    "out_of_scope": ["幫我寫一段Python程式", "今天台積電股價多少", "推薦一部電影", "幫我翻譯這句英文",
                     "一加一等於多少", "幫我寫履歷", "明天會下雨嗎", "怎麼減肥", "幫我訂機票去東京",
                     "推薦一款手機", "解釋一下量子力學", "幫我算房貸", "日本簽證怎麼辦", "寫一首詩",
                     "今天NBA比分", "幫我改作文"],
}


def load_extra(path) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """讀取 LLM 擴充、人工檢查過的資料（data/nlu/llm_augmented.json）：(改寫的模板, 沒有槽位的新句子)。"""
    import json
    from pathlib import Path
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return d["templates"], d["no_slot"]


def fill(template: str, rng: random.Random) -> str:
    """把 {LABEL} 換成 [隨機值](LABEL)。同一句裡重複的標籤會選不同的值。"""
    out, used = template, set()
    while "{" in out:
        s = out.index("{")
        e = out.index("}", s)
        lab = out[s + 1:e]
        choices = [v for v in V[lab] if v not in used] or V[lab]
        val = rng.choice(choices)
        used.add(val)
        out = out[:s] + f"[{val}]({lab})" + out[e + 1:]
    return out


def generate(n_per_intent: int = 200, seed: int = 0, extra_templates: dict | None = None,
             extra_no_slot: dict | None = None) -> list[Example]:
    """每個意圖產生最多 n_per_intent 句（去重）。沒有槽位的意圖（閒聊、確認、範圍外）句子少，重複就略過。
    extra_*：LLM 擴充的模板與句子（見 paraphrase.py），和手寫模板合併使用。"""
    rng = random.Random(seed)
    out = []
    pools = {i: list(t) + list((extra_templates or {}).get(i, [])) + list((extra_no_slot or {}).get(i, []))
             for i, t in TEMPLATES.items()}
    for intent, temps in pools.items():
        seen: set[str] = set()
        for _ in range(n_per_intent * 5):
            if len(seen) >= n_per_intent:
                break
            tpl = rng.choice(temps)
            ann = fill(tpl, rng)
            if ann not in seen:
                seen.add(ann)
                src = "template" if tpl in TEMPLATES[intent] else "paraphrase"
                out.append(parse_annotated(ann, intent, source=src))
    rng.shuffle(out)
    return out
