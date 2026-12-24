# 測試用的固定資料

| 檔案 | 來源 |
|---|---|
| `nominatim_chihkan.json` | 真實回應：Nominatim 查詢「赤崁樓」（2026-11-13 錄製） |
| `osrm_101_palace.json` | 真實回應：OSRM 台北 101 → 故宮的行車路線（2026-11-13 錄製，移除了 hint 欄位） |
| `tdx_*.json` | 依 TDX 官方 OpenAPI 規格（公共運輸-軌道 v2/v3）的欄位結構構造；**車次、時間、票價是範例值，不是真實資料** |
| `google_places_*.json` | 依 Google Places API (New) 文件的欄位結構構造；店家與時間是範例值 |

有了 TDX / Google 金鑰之後，可以把真實回應存成同名檔案替換（欄位結構相同，測試的期望值可能要跟著調整）。
