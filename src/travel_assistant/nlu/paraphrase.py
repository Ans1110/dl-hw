"""用本機 LLM 擴充訓練資料，並且用程式檢查每一句（LLM 產生的資料不能直接相信）。

實測（qwen2.5:7b）：
- 直接改寫有標註的句子「[台北](FROM)…」，模型常把標記弄丟 → 改成改寫「模板」，佔位符 {TO} 短、好保留，
  改寫一個模板之後還能填入很多組值。
- 輸出偶爾混入簡體字 → to_taiwan。
- 請它寫「範圍外」的句子，它會寫出「台北到高雄搭火車要多久」這種其實是旅遊的問題 → 關鍵字過濾 + 人工檢查。
"""
import re
from collections import Counter

from langchain_core.language_models import BaseChatModel

from travel_assistant.llm import to_taiwan

PH = re.compile(r"\{([A-Z]+)\}")

TEMPLATE_PROMPT = """把下面這個旅遊助理使用者訊息的「句型」改寫成 {k} 種不同說法，像真人聊天時打的字（口語、可以省略主詞、可以換語序、長短不一）。
句型裡的 {{DATE}}、{{TO}} 這類大括號佔位符代表會被換成真實內容，必須全部原樣保留，不能翻譯、不能刪除、不能新增。
這是「使用者」對助理說的話，不是助理的回答。使用台灣繁體中文。每行一句，不要編號，不要其他說明。

句型：{template}"""

EXPAND_PROMPT = """旅遊助理的使用者會說各種話。請寫 {k} 句屬於「{desc}」的使用者訊息，要和例子不同、口語、長短不一，使用台灣繁體中文。
例子：
{examples}
每行一句，不要編號，不要其他說明。"""

EXPAND_DESC = {"chitchat": "閒聊、打招呼、道謝（和旅遊規劃無關的寒暄）",
               "confirm": "同意、確認助理剛才提出的行程",
               "out_of_scope": "和台灣旅遊完全無關的請求（寫程式、股票、數學、購物、健康等）"}

# 出現這些字的句子很可能其實和旅遊有關，不能當「範圍外」的訓練資料
TRAVEL_WORDS = ["台北", "臺北", "台中", "台南", "高雄", "花蓮", "新北", "宜蘭", "火車", "高鐵", "客運", "捷運",
                "景點", "行程", "旅遊", "玩", "住宿", "飯店", "民宿", "夜市", "好吃", "美食", "車站", "怎麼去"]


def clean_line(line: str) -> str:
    """去掉 LLM 常加的編號、項目符號、引號，並轉成台灣繁體。"""
    line = re.sub(r"^\s*(?:\d+[.、)]|[-*•])\s*", "", line.strip())
    return to_taiwan(line.strip("「」\"' "))


def valid_template(original: str, cand: str) -> bool:
    """改寫的模板合格條件：
    1. 佔位符的多重集合和原模板完全相同（不多、不少、不重複）；
    2. 和原模板不同；長度（不含佔位符）2～40 字；
    3. 佔位符後面不能緊接「天／日／夜」（{DUR} 本身就是「三天兩夜」，會變成「三天兩夜天」）；
    4. 不是助理的口吻（「推薦給你」「希望你」）。
    """
    ph = re.compile(r"\{[A-Z]+\}")
    if cand == original or Counter(ph.findall(cand)) != Counter(ph.findall(original)):
        return False
    if not 2 <= len(ph.sub("", cand)) <= 40:
        return False
    if re.search(r"\{[A-Z]+\}[天日夜]", cand):
        return False
    return not any(w in cand for w in ("給你", "希望你", "祝你", "為你", "您"))


def paraphrase_template(model: BaseChatModel, template: str, k: int = 5) -> list[str]:
    reply = model.invoke(TEMPLATE_PROMPT.format(k=k, template=template)).content
    out = []
    for line in reply.splitlines():
        cand = re.sub(r"\s*(\{[A-Z]+\})\s*", r"\1", clean_line(line))   # 「去 {TO} 玩」→「去{TO}玩」
        if valid_template(template, cand) and cand not in out:
            out.append(cand)
    return out[:k]


def expand_no_slot(model: BaseChatModel, intent: str, examples: list[str], k: int = 20) -> list[str]:
    """沒有槽位的意圖（閒聊、確認、範圍外）：請 LLM 直接寫新句子。"""
    reply = model.invoke(EXPAND_PROMPT.format(k=k, desc=EXPAND_DESC[intent], examples="\n".join(examples))).content
    seen, out = set(examples), []
    for line in reply.splitlines():
        cand = clean_line(line)
        if not cand or cand in seen or "{" in cand or not 1 <= len(cand) <= 40:
            continue
        if intent == "out_of_scope" and any(w in cand for w in TRAVEL_WORDS):
            continue
        seen.add(cand)
        out.append(cand)
    return out
