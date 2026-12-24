"""集中管理設定。所有金鑰都從環境變數或 .env 讀取，程式碼裡不寫死任何秘密。"""
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# 第一版涵蓋的城市（先做幾個城市，之後再擴充）
SUPPORTED_CITIES = ("台北", "新北", "台中", "台南", "高雄", "花蓮")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"

    tdx_client_id: str = ""
    tdx_client_secret: SecretStr = SecretStr("")
    google_maps_api_key: SecretStr = SecretStr("")
    nominatim_user_agent: str = "travel-assistant-dev"

    # 大檔案（訓練好的模型、API 快取）放在 iCloud 不會同步的地方：
    # 專案若在「桌面」或「文件」且開了 iCloud 同步，磁碟快滿時 macOS 會把檔案移到雲端，讀取時就會卡住。
    model_dir: Path = Path.home() / ".cache" / "travel_assistant" / "models"
    cache_path: Path = Path.home() / ".cache" / "travel_assistant" / "cache.sqlite"

    def missing_keys(self) -> list[str]:
        """回傳還沒設定的外部服務金鑰名稱（沒設定時，資料層會改用快取或估計值）。"""
        missing = []
        if not self.tdx_client_id or not self.tdx_client_secret.get_secret_value():
            missing.append("TDX_CLIENT_ID / TDX_CLIENT_SECRET")
        if not self.google_maps_api_key.get_secret_value():
            missing.append("GOOGLE_MAPS_API_KEY")
        return missing


@lru_cache
def get_settings() -> Settings:
    return Settings()
