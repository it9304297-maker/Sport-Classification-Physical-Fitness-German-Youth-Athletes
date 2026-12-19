# 應用可解釋機器學習探討青少年運動員運動項目之關鍵體適能要素

Sport classification from physical fitness in German elite young athletes — explainable machine learning

本研究以 Lesinski 等人（2020）公開之德國菁英青少年運動員資料，依 Lee 等人（2024）的方法進行運動項目兩兩分類，並以 SHAP 找出區分各運動項目的關鍵體適能要素，同時比較男女選手的差異。

## 研究問題

1. 在體適能差異較大的運動配對中，機器學習能否準確區分不同運動項目的選手？
2. 區分各運動配對的前三項關鍵體適能要素為何？
3. 男性與女性選手的關鍵體適能要素是否相同？

## 資料

Lesinski, M., Schmelcher, A., Herz, M., Puta, C., Gabriel, H., Arampatzis, A., Laube, G., Büsch, D., & Granacher, U. (2020). Maturation-, age-, and sex-specific anthropometric and physical fitness percentiles of German elite young athletes. *PLOS ONE, 15*(8), e0237423. https://doi.org/10.1371/journal.pone.0237423

原始資料不放在本 repo，請依 [data/README.md](data/README.md) 下載。

## 實驗紀錄

每個實驗一個資料夾，內含程式 `run.py`、說明 `README.md`、輸出 `outputs/` 與執行紀錄 `run_log.txt`。

| 編號 | 實驗 | 狀態 |
| --- | --- | --- |
| [01](experiments/01_data_cleaning) | 資料整理：13 項指標、資料品質檢查 | 完成 |
| [02](experiments/02_pair_screening) | 篩選差異大的項目與運動配對 | 完成 |
| [03](experiments/03_xgboost_baseline) | XGBoost 初步兩兩分類（未調參，前期分析） | 完成 |
| [04](experiments/04_sport_selection) | 選定運動：手球、柔道、獨木舟、游泳、排球（5 種、10 組配對） | 完成 |
| [05](experiments/05_feature_differences) | 五種運動間差異最大的項目（描述統計） | 完成 |
| [06](experiments/06_all_18_sports) | 18 種運動全部納入的差異分析（153 組配對） | 完成 |
| [07](experiments/07_lee_six_models) | 依 Lee 等人方法：六種模型、調參、SHAP 前三項、相似度熱圖 | 完成 |
| [08](experiments/08_lee_six_models_12_items) | 同實驗 07，10 組統一使用 12 項（不含握力） | 完成 |
| [09](experiments/09_xgboost_feature_importance) | XGBoost 特徵重要性，與 SHAP 對照 | 完成 |
| [10](experiments/10_stability) | 結果穩定性：重複交叉驗證、30 個隨機種子、置換檢定 | 完成 |
| [11](experiments/11_sex_separated) | 男女分開分析與比較 | 完成 |
| [12](experiments/12_age_maturity) | 年齡與成熟度校正 | 完成 |

## 重現步驟

```bash
pip install -r requirements.txt
python data/download_data.py
python experiments/01_data_cleaning/run.py
python experiments/02_pair_screening/run.py
python experiments/03_xgboost_baseline/run.py
python experiments/04_sport_selection/run.py
python experiments/05_feature_differences/run.py
python experiments/06_all_18_sports/run.py
python experiments/07_lee_six_models/run.py
python experiments/08_lee_six_models_12_items/run.py
python experiments/09_xgboost_feature_importance/run.py
python experiments/10_stability/run.py
python experiments/11_sex_separated/run.py
python experiments/12_age_maturity/run.py
```

執行環境：Python 3.13，套件版本見 `requirements.txt`。所有指令都從 repo 根目錄執行。

## 可重現性設定

依前期研究提出的檢核表，每個實驗都記錄：

- 資料來源與樣本數，並與原論文核對
- 資料切分方式（80/20、依運動分層）
- 缺值處理（只用訓練資料的中位數補值）
- 類別不平衡處理（SMOTE 只用在訓練資料）
- 模型與超參數
- 隨機種子（主結果 seed 42，另以 seed 1–30 檢查穩定性）
- 評估指標與基準準確率（全部預測為多數類別）
- 套件版本

## 參考文獻

資料來源：

Lesinski, M., Schmelcher, A., Herz, M., Puta, C., Gabriel, H., Arampatzis, A., Laube, G., Büsch, D., & Granacher, U. (2020). Maturation-, age-, and sex-specific anthropometric and physical fitness percentiles of German elite young athletes. *PLOS ONE, 15*(8), e0237423. https://doi.org/10.1371/journal.pone.0237423

方法來源：

Lee, Y.-H., Chang, J., Lee, J.-E., Jung, Y.-S., Lee, D., & Lee, H.-S. (2024). Essential elements of physical fitness analysis in male adolescent athletes using machine learning. *PLOS ONE, 19*(4), e0298870. https://doi.org/10.1371/journal.pone.0298870
