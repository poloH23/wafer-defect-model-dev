# 變更紀錄

本檔案記錄這個專案所有值得注意的變更。

格式遵循 [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/)，版號遵循
[語意化版本](https://semver.org/lang/zh-TW/)。

記錄範圍：本檔案記錄的是「**使用**這個 repo 的人會感受到的變化」。實驗 run 與其指標
記錄在 MLflow，建模決策的理由記錄在 `docs/`。

English: [CHANGELOG.md](CHANGELOG.md)

## [未發布]

### 資安

- 將 `soupsieve` 的下限提高至 `>= 4.0.0`（2.9.2 → 4.1.3），修補 CVE-2026-126190 與
  CVE-2026-126191（各 CVSS 3.1 7.5，High），以及 CVE-2026-126192 與 CVE-2026-126193
  （Moderate）：解析或比對 CSS selector 時的多項式／指數級時間複雜度，以及 selector parser
  沒有深度上限的遞迴。4.0 是 major 版本，其不相容變更只涉及 selector 的語意。這是僅用於
  開發階段的依賴，經 `pipreqs` → `nbconvert` → `beautifulsoup4` 間接引入；本專案不解析
  不可信的 HTML 或 selector。
- 將 `tornado` 的下限提高至 `>= 6.6.1`（6.6 → 6.6.1），修補 CVE-2026-126347（CVSS 3.1
  3.1，Low）：6.6.0 對 `RedirectHandler` open redirect 的修補並不完整，漏掉了以三個以上
  斜線開頭、瀏覽器與 Python `urllib` 解析結果不同的 URL。僅用於開發階段，經 `ipykernel` 與
  `jupyter-client` 引入；本專案不執行任何 Tornado 網頁伺服器。
- 將 `opentelemetry-api` 的下限提高至 `>= 1.45.2`，修補 CVE-2026-126360（CVSS 3.1 5.3，
  Moderate）：擷取特製的 `traceparent` 值時會發生正規表示式阻斷服務（ReDoS）。
  `opentelemetry-sdk`、`-proto`、`-semantic-conventions` 彼此精確釘選版本，因此四個套件
  一起升級（1.45.1 → 1.45.2、0.66b1 → 0.66b2）。經 MLflow 間接引入；本專案不從不可信的
  輸入擷取 trace context，實際暴露風險低。
- 三者皆以下限形式記錄於 `constraints.txt`。由 2026-11-23 的排程 dependency audit 發現。
- 將 `filelock` 的下限提高至 `>= 4.3.0`（4.2.4 → 4.3.3），修補 30 項漏洞公告，例如
  CVE-2026-144405（29 項在 4.3.0 修補，1 項在 4.2.12 修補）。幾乎全部涉及本專案的依賴
  沒有使用的鎖類型（`ReadWriteLock`、`SoftReadWriteLock`、`StrictSoftFileLock`、非同步鎖）
  或 Windows；唯一影響 Unix 上一般 `FileLock` 的一項，需要另一個本機帳號先建立鎖檔。經
  `torch`、`virtualenv` 與 `pip-audit` 間接引入；本專案沒有直接使用 `filelock`，實際暴露
  風險低。
- 將 `mlflow` 的下限提高至 `>= 3.18.0`（3.17.2 → 3.18.0），修補 CVE-2026-53995（CVSS 3.1
  8.2，High）：對使用 `FileStore` 後端的 tracking server 送出特製的 trace ID，可造成路徑
  穿越。公告的修正版本從 3.17.2 改為 3.18.0，3.18.0 在 `FileStore` 對 trace ID 加入了進一步
  的驗證。`mlflow` 精確釘選 `mlflow-skinny` 與 `mlflow-tracing` 的版本，因此三個套件一起
  升級；3.18.0 另外新增了 `python-multipart` 依賴。本專案的 tracking 後端是 SQLite 而不是
  `FileStore`，實際暴露風險低。升級會把 `mlflow.db` 遷移到新的資料庫結構，而且無法還原：
  測試中，MLflow 3.18.0 第一次開啟 3.17.2 的 SQLite 資料庫時就完成了遷移。請在安裝新的
  鎖定檔之前備份 `mlflow.db`，再執行 `mlflow db upgrade sqlite:///mlflow.db`。`models:/`
  下載的內容不再包含 `registered_model_meta`，`model.onnx` 不受影響。
- 兩者皆以下限形式記錄於 `constraints.txt`。由 2026-12-07 的排程 dependency audit 發現。

### 新增

- `scripts/plot_showcase_figure.py` 與 `make showcase-figure`：涵蓋全部十個候選架構的
  準確度對延遲圖，中英文各一份，數據取自已提交的報告表格。

### 修正

- 資料集取得說明原先指向作者的 repo，該 repo 有 MixedWM38 的說明文件但並未提供
  `Wafer_Map_Datasets.npz`。現已改指向 Kaggle —— 其 SHA-256 與已提交的切分摘要值相符 ——
  並補上資料集作者提供的引用格式與使用條款。

## [1.0.2] - 2026-11-08

處理 1.0.0 所建立的排程 dependency audit 首次回報的問題，並補上這次處理過程本身所
暴露出來的防護機制。

### 資安

- 將 `hydra-core` 的下限提高至 `>= 1.3.8`，修補 GHSA-wf6j-7hvr-gr93（CVSS 3.1
  7.8，High）。Hydra 的 legacy target blocklist 未能阻擋 PyYAML 的 unsafe loading
  函式，若不可信的 config 進入 legacy `instantiate()` / `call()` 路徑，可導致任意
  程式碼執行。本專案僅載入自有 config，實際暴露風險低。
- 將 `pyasn1` 的下限提高至 `>= 0.6.5`，修補 CVE-2026-119194、-119195、-119196、
  -119197（各 CVSS 3.1 7.5，High）。BER/CER/DER 解碼器存在 quadratic-complexity
  阻斷服務漏洞。經 `google-auth` 間接引入；訓練流程不解碼外部提供的 ASN.1 輸入。
- 兩者皆以下限形式記錄於 `constraints.txt`，而非交由 resolver 決定，因此後續重新
  編譯不會無聲地退回有漏洞的版本。

### 新增

- `tools/check_requirements.py`：一次列出 requirements 檔案中**所有**無法解析的行，
  並檢查同時出現在多個 lock 檔的套件版本是否一致。`pip-audit` 與 `pip` 都只會停在
  第一個壞行，否則每一個壞行都要耗掉一次 CI 執行。
- `make check-env`：當前作用中的 conda 環境與 `ENV` 不符時直接失敗。

### 變更

- **`make requirements`、`test`、`sanity-check`、`train`、`export-onnx` 現在會拒絕
  在專案 conda 環境之外執行。** `conda-dev` 不受限（它的工作就是建立該環境），
  `audit` 不受限（它只讀 lock 檔）。
- `pip` 由 26.2.2（vendored certifi 2026.10.19）釘選至 26.3（vendored certifi
  2026.10.23、truststore 0.10.5）。並無對應的 advisory；此次提升是為了讓 vendored
  信任庫保持在最新狀態 — 那正是這個釘選存在的理由。
- CI：`actions/checkout` v4 → v5、`actions/setup-python` v5 → v6。兩者原先仍宣告
  `node20`，而 GitHub 已於 2026-09-23 自 Actions runner 移除 Node 20，導致它們被
  強制以 Node 24 執行並產生 deprecation 警告。v5 與 v6 分別是兩個 action 首個改用
  Node 24 的版本。
- CI：`runs-on: ubuntu-latest` → `ubuntu-26.04`。GitHub 自 2026-10-19 起將
  `ubuntu-latest` 標籤遷移至 Ubuntu 26.04（預計 2026-11-19 完成），理由是該版本已達
  production 可用的 GA 狀態 — 屬例行的 image 生命週期更新，並非資安事件因應。主動
  釘選可維持 CI 可重現性，並避免標籤語意在遷移期間改變。
- 覆蓋率統計排除 `tests/` 與 `tools/`，它們屬於開發工具而非產品程式碼。

## [1.0.1] - 2026-10-26

### 新增

- 針對乾淨 clone 的環境建置指南。

### 變更

- 統一為單一條 conda 建置路徑，本機建置與 CI 共用，因此 `make conda-dev` 與 CI job
  執行的是同一份腳本。`src` 的安裝納入環境初始化流程，因此乾淨 clone 後即可建立環境
  並執行每一個步驟。
- 兩份 README 於公開前完成並校正。
- 整理 repository 設定。

## [1.0.0] - 2026-10-24

初始版本：完整的模型開發專案，從資料集分析到交付 ONNX 模型，使用 Mixed-type Wafer
Map Defect 資料集。

### 新增

- **資料集 EDA**：NPZ 分析、影像與 CSV 封裝、通用影像讀取器，以及對照官方文件標示
  範圍的像素值分布報告，並提供未記載像素值的可設定處理政策。
- **資料流程**：config 驅動的固定 train/val/test 切分，支援排除特定樣本與移除完全
  重複的影像（split v2）。檔案雜湊在切分與訓練之間共用，因此每次 run 都會記錄其
  資料來源譜系。
- **設定系統**：模型與訓練的具型別 schema，並對照類別數驗證。
- **模型**：涵蓋具小輸入 stem 的 ResNet、MobileNetV3、EfficientNet-B0、
  ShuffleNetV2 的工廠，各自採用一致的小輸入調整，另加一系列 slim ResNet。所有模型
  都在同一處依其 config 建構。
- **訓練**：多標籤 BCE 搭配計算得出的 `pos_weight`、免閾值的 macro AP、early
  stopping、learning-rate warmup、final-epoch 協定、單批次 sanity check，以及錨定
  專案根目錄的 MLflow 追蹤。seed 與 learning rate 可逐次覆寫。
- **超參數搜尋**：以 Optuna 對 slim ResNet 進行可續跑的多目標搜尋（驗證誤差對
  FLOPs），並可將選定的 trial 匯出為確認實驗用的 config。
- **效能量測**：針對三個佈署目標（cloud GPU、CPU server、edge）量測模型大小、延遲
  與吞吐量。
- **評估**：自 MLflow run 以 seed 為單位比較實驗 config；驗證誤差分析，包含逐樣本
  機率與錯誤信心度，並附掛回該 run；基於規則的 Edge_Loc / Edge_Ring 邊緣覆蓋診斷；
  閾值調校；bootstrap 信賴區間；以及拒絕重複執行的單次 test split 評估。
- **可解釋性**：Grad-CAM 分析，含定位、方向與隨機化檢查，另加 Edge_Loc 的邊緣輪廓
  診斷。
- **交付**：將選定模型匯出、驗證並註冊為自帶權重的 ONNX 檔案，並產生 model card。
  ShuffleNetV2 1.0x 在三個佈署目標上皆為最佳選擇；選型協定與結果見
  `docs/model_selection.md`。
- **相依管理**：手工維護的 `.in` 檔案以 pip-compile 編譯為兩份 lock 檔，其中
  `requirements.txt` 受 `requirements-dev.txt` 約束，因此兩者釘選相同版本。
  `make requirements` 重新編譯；`UPGRADE="pkg ..."` 可釋放指定的釘選。
- **文件**：模型選型協定、搜尋設計、方法論、結果與限制 — 包含 Edge_Loc /
  Edge_Ring 標籤歧義 — 每份文件皆附繁體中文版本。
- Apache 2.0 授權。

### 資安

- CI 中的相依套件稽核：以 `pip-audit` 檢查 lock 檔，每週執行並於每次 push 觸發。
- `pip` 改由帶 hash 的直接 URL 安裝，因此即使 TLS 連線遭攔截，bootstrap 仍可驗證。
  此措施是為因應 eMudhra / emSign CA 憑證事件 — 舊版 pip 會透過其 vendored certifi
  信任該 CA，與系統信任庫的設定無關。
- 針對開發期間由稽核發現的已知漏洞套件，在 `constraints.txt` 記錄安全下限，包含
  `certifi` 與 `virtualenv`，以及在本版本審查期間才公布 advisory 的 `filelock` 與
  `mlflow`。

[未發布]: https://github.com/poloH23/wafer-defect-model-dev/compare/v1.0.2...HEAD
[1.0.2]: https://github.com/poloH23/wafer-defect-model-dev/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/poloH23/wafer-defect-model-dev/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/poloH23/wafer-defect-model-dev/releases/tag/v1.0.0
