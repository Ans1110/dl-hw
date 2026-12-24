"""把槽位文字轉成程式能用的值：「三天兩夜」→ 3、「一萬五」→ 15000、「下週六」→ date。

規則寫不出來的（「下個月」「過年」到底是哪天？）回傳 None，交給對話流程追問，不要亂猜。
"""
import re
from datetime import date, timedelta

from travel_assistant.cities import normalize_city

_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_UNITS = {"十": 10, "百": 100, "千": 1000}


def _digit(ch: str) -> int | None:
    if ch.isascii() and ch.isdigit():
        return int(ch)
    return _DIGITS.get(ch)


def _small(s: str) -> int | None:
    """萬以下的數字：「十二」「一百零五」「兩千五」（=2500，最後的數字是上一個單位的下一位）。"""
    if s.isascii() and s.isdigit():
        return int(s)
    total, num, last_unit, zero = 0, None, None, False
    for ch in s:
        d = _digit(ch)
        if d is not None:
            if ch in "零〇":
                zero = True
            num = d if num is None else num * 10 + d
        elif ch in _UNITS:
            total += (1 if num is None else num) * _UNITS[ch]
            last_unit, num, zero = _UNITS[ch], None, False
        else:
            return None
    if num is not None:
        total += num * last_unit // 10 if last_unit and not zero else num
    return total


def cn_to_int(s: str) -> int | None:
    """中文或阿拉伯數字 → int。支援「十二」「二十五」「三百」「一萬五」（=15000）「1萬2」「兩千五」（=2500）。
    不是數字回傳 None。"""
    s = s.strip()
    if not s:
        return None
    if s.isascii() and s.isdigit():
        return int(s)
    if "萬" in s:
        left, right = s.split("萬", 1)
        hi = _small(left) if left else 1
        if hi is None:
            return None
        if not right:
            return hi * 10000
        d = _digit(right) if len(right) == 1 else None
        lo = d * 1000 if d is not None else _small(right)     # 「一萬五」= 15000、「一萬兩千」= 12000
        return None if lo is None else hi * 10000 + lo
    return _small(s)


_NUM = r"[0-9零〇一二兩三四五六七八九十百千萬]+"


def parse_days(text: str) -> int | None:
    """「三天兩夜」→3、「兩天一夜」→2、「一日遊」→1、「半天」→1、「一週」→7、「四天」→4。"""
    if "半天" in text:
        return 1
    m = re.search(rf"({_NUM})\s*(?:天|日)", text)
    if m:
        return cn_to_int(m.group(1))
    m = re.search(rf"({_NUM})\s*(?:週|周|星期|禮拜)", text)
    if m:
        n = cn_to_int(m.group(1))
        return None if n is None else n * 7
    m = re.search(rf"({_NUM})\s*夜", text)              # 只有「兩夜」→ 3 天
    if m:
        n = cn_to_int(m.group(1))
        return None if n is None else n + 1
    return None


def parse_people(text: str) -> int | None:
    """「兩個人」→2、「一家四口」→4、「我們四個」→4、「兩大一小」→3、「一個人」→1、「我跟我女友」→2。"""
    m = re.search(rf"({_NUM})大({_NUM})小", text)
    if m:
        a, b = cn_to_int(m.group(1)), cn_to_int(m.group(2))
        return a + b if a is not None and b is not None else None
    m = re.search(rf"({_NUM})\s*(?:個人|個|人|口|位)", text)
    if m:
        return cn_to_int(m.group(1))
    if re.search(r"我(?:跟|和|與)(?:我)?(?:女友|男友|老婆|老公|太太|先生|另一半|媽|爸|朋友)$", text):
        return 2
    if re.search(r"爸媽(?:和|跟)我|我(?:和|跟)爸媽", text):
        return 3
    if text in ("自己", "一個人", "我自己"):
        return 1
    return None


def parse_budget(text: str) -> int | None:
    """「一萬」→10000、「一萬五」→15000、「3000元」→3000、「八千塊」→8000、「兩萬以內」→20000。"""
    t = re.sub(r"預算|以內|以下|左右|大概|元|塊錢|塊|台幣|新台幣|NT\$?|\$|內", "", text, flags=re.I).strip()
    m = re.search(rf"{_NUM}|[0-9]+", t)
    return cn_to_int(m.group(0)) if m else None


_WEEKDAYS = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}


def parse_date(text: str, today: date) -> date | None:
    """相對或絕對日期 → date。過去的月日視為明年。說不準的（下個月、過年、連假）回傳 None。

    - 今天 / 明天 / 後天 / 大後天
    - 這週六、週六（今天之後最近的週六，含今天）、下週六（下一週的週六）、下下週六
    - 這個週末 / 週末 → 最近的週六
    - 12月5日、十二月五號、12/5
    """
    text = text.strip()
    for word, n in (("大後天", 3), ("後天", 2), ("明天", 1), ("今天", 0)):
        if word in text:
            return today + timedelta(days=n)
    this_monday = today - timedelta(days=today.weekday())
    m = re.search(r"(下下|下|這|本)?(?:個)?(?:週|周|星期|禮拜)(末|[一二三四五六日天])", text)
    if m:
        weeks = {"下下": 2, "下": 1}.get(m.group(1) or "", 0)
        w = 5 if m.group(2) == "末" else _WEEKDAYS[m.group(2)]
        if weeks:
            return this_monday + timedelta(days=7 * weeks + w)
        return today + timedelta(days=(w - today.weekday()) % 7)
    m = re.search(rf"({_NUM})\s*月\s*({_NUM})\s*(?:日|號|号)?", text) or re.search(r"(\d{1,2})/(\d{1,2})", text)
    if m:
        mo, d = cn_to_int(m.group(1)), cn_to_int(m.group(2))
        if mo is None or d is None:
            return None
        for year in (today.year, today.year + 1):
            try:
                when = date(year, mo, d)
            except ValueError:
                return None
            if when >= today:
                return when
    return None


TRANSPORT = {"高鐵": "高鐵", "台鐵": "台鐵", "臺鐵": "台鐵", "火車": "台鐵", "自強": "台鐵", "莒光": "台鐵",
             "區間": "台鐵", "普悠瑪": "台鐵", "太魯閣": "台鐵", "客運": "客運", "巴士": "客運", "開車": "開車",
             "自駕": "開車", "租車": "開車", "機車": "機車"}


def parse_transport(text: str) -> str | None:
    return next((v for k, v in TRANSPORT.items() if k in text), None)


def normalize_slots(raw: dict[str, list[str]], today: date):
    """BERT 抽出的 {標籤: [文字…]} → TripSlots。"""
    from travel_assistant.nlu.schema import TripSlots
    first = lambda lab: raw.get(lab, [None])[0]
    s = TripSlots()
    if first("TO"):
        s.destination = normalize_city(first("TO"))
    if first("FROM"):
        s.origin = normalize_city(first("FROM"))
    if first("DATE"):
        s.start_date = parse_date(first("DATE"), today)
    if first("DUR"):
        s.days = parse_days(first("DUR"))
    if first("PEOPLE"):
        s.people = parse_people(first("PEOPLE"))
    if first("BUDGET"):
        s.budget = parse_budget(first("BUDGET"))
    if first("TRANS"):
        s.transport = parse_transport(first("TRANS"))
    s.prefs = list(raw.get("PREF", []))
    s.spots = list(raw.get("SPOT", []))
    return s
