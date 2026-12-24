import json
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture():
    """fixture("tdx_thsr_od.json") → 解析後的 JSON。"""
    return lambda name: json.loads((FIXTURES / name).read_text(encoding="utf-8"))
