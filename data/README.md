# 資料

原始資料為 Lesinski 等人（2020）於 PLOS ONE 公開的附件 S1 Data（Excel），共 703 位德國菁英體育學校的青少年運動員。

## 下載

```bash
python data/download_data.py
```

檔案會存到 `data/raw/Lesinski2020_S1_Data.xlsx`，並以 SHA-256 核對與本研究使用的版本相同。也可以到論文頁面最下方的 Supporting information 手動下載：
https://doi.org/10.1371/journal.pone.0237423

`data/raw/` 已列入 `.gitignore`，原始檔不會上傳。

## 核對結果

| 項目 | 結果 |
| --- | --- |
| 原始工作表列數 | 704 列，其中 1 列空白 |
| 有效筆數 | 703 筆，與原論文一致 |
| 性別 | 女 284、男 419（原論文內文寫女 283、男 420，但其各運動人數加總為女 284、男 419；本研究以原始資料為準） |
| 缺少年齡 | 2 位排球選手 |
| 重複資料 | 無 |

## 授權

PLOS ONE 文章與附件以 CC BY 4.0 授權。使用本資料請引用原論文。
