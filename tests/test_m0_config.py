from travel_assistant.config import SUPPORTED_CITIES, Settings


def test_defaults_without_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)                  # 沒有 .env 的資料夾
    for k in ("TDX_CLIENT_ID", "TDX_CLIENT_SECRET", "GOOGLE_MAPS_API_KEY", "OLLAMA_MODEL"):
        monkeypatch.delenv(k, raising=False)
    s = Settings()
    assert s.ollama_model == "qwen2.5:7b"
    assert set(s.missing_keys()) == {"TDX_CLIENT_ID / TDX_CLIENT_SECRET", "GOOGLE_MAPS_API_KEY"}


def test_secrets_are_not_printed(monkeypatch):
    monkeypatch.setenv("GOOGLE_MAPS_API_KEY", "super-secret")
    s = Settings()
    assert "super-secret" not in repr(s)
    assert s.google_maps_api_key.get_secret_value() == "super-secret"


def test_big_files_live_outside_the_project():
    s = Settings(_env_file=None)
    assert ".cache" in s.model_dir.parts          # 不放在可能被 iCloud 同步的專案資料夾


def test_supported_cities():
    assert "台南" in SUPPORTED_CITIES and len(SUPPORTED_CITIES) == 6
