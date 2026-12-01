# Deep Learning Extensions & Experiment Specification (`dl_extensions`)

**課程**：NYCU 2026 Fall Deep Learning Practice 期末專題  
**執行環境**：Windows PowerShell / `.\tmp\routing-text-env\Scripts\python.exe` / RTX 5070 Ti (16 GB VRAM, CUDA 12.8, PyTorch 2.10)  
**目標對象**：交給 Codex 實作、執行實驗、輸出統計檢定表格與海報圖表

---

## 1. 專案定位與研究動機（為什麼要加這套 Deep Learning 系統？）

### 1.1 現有 Baseline 的優點與明確缺口
1. **CPU 18 維文字核路由器（`scripts/panel_text_kernel.py`、`scripts/fit_roster_panel.py`）**：
   - 在相同 200 題冷啟動預算下，大幅贏過同等預算重訓的 EmbedLLM（13 模型 +0.93 pp、37 模型 +3.39 pp、112 模型官方 3,000 題 +4.69 pp、112 模型另留 1,503 題 +5.54 pp），且推論極快（112 模型擬合 1.53 秒、單題推論 ~0.44–0.68 ms）。
   - **缺口**：核心完全是傳統 ML（TF-IDF + 格式特徵 + SVD + Kernel Ridge），不具備語意推理表徵，在 112 模型基準上仍落後使用完整 3 萬題訓練的確定性 EmbedLLM 約 **4.4 個百分點**（61.90% vs 66.33%）；且無法內生估計模型向量的不確定度，在更少探題數（如 $k \in \{20, 40, 60\}$）時容易過擬合。
2. **重裝備 GPU 多模型路線（`src/coldstart/nominal_response.py` + `src/coldstart/answer_evidence.py`）**：
   - 透過 6–8 顆輔助小 LLM 讀題與 9 組 `NominalResponse` Ensemble，在 13/37 模型池達到極高準確率（13 模型 65.76%、37 模型 73.06%）。
   - **缺口**：準備輔助特徵需 ~2 小時 GPU 時間、單批 48 題線上服務耗時 96–132 秒，完全無法實際低延遲部署。
3. **現有主動選題 / 提早停考（`reports/FINAL_REPORT.md`）**：
   - 原本使用的數學啟發式（EVPI、Fisher 資訊、D-optimal）在競爭型模型池上無法贏過簡單的均衡隨機抽題（$-0.10$ pp）。

### 1.2 本計畫新增的三大 Deep Learning 模組
我們保留現有超強 CPU 18D Baseline 作為嚴格對照與殘差底座，並依照「必做核心主軸 + 進階亮點」新增三個純 PyTorch 實作、可端到端驗證的深度學習模組：

| 模組 | 層級 | 解決的痛點 | 核心技術 | 對應課程主題 |
| :--- | :--- | :--- | :--- | :--- |
| **Module 1: `VSetOnboardingEncoder`** | **必做核心 A** | 低探題數（20–100 題）SVD 不穩、缺不確定度估計、需 9 模型 Ensemble 才能保守派單 | **Variational Set Transformer**（Set Attention + PMA Pooling + VAE-style $(\mu, \sigma)$）＋ **Episodic Meta-Training** | Attention / VAE 不確定度表徵 |
| **Module 2: `DistilledResidualRouter`** | **必做核心 B** | TF-IDF 看不懂語意邏輯；重裝備 6–8 輔助 LLM 太慢（96–132 秒/48 題） | **Pure-PyTorch LoRA** 微調 `all-mpnet-base-v2` ＋ **多教師知識蒸餾** ＋ **信心閘門殘差融合（Confidence-Gated Residual over CPU-18D）** | Transformer Fine-tuning / Knowledge Distillation |
| **Module 3: `DQNProbingAgent`** | **進階亮點** | EVPI / Fisher 啟發式選題輸給隨機抽題、無法隨模型強弱學會何時停考 | **Dueling Double DQN** 在離散「題型 × 難度分桶」上選擇下一批探題或提早 `STOP`（直接讀取 Module 1 的即時 $\mu_t, \sigma_t$） | Deep RL (Lab 5 / Lab 7) |

### 1.3 三人組員分工建議（對應 12/24 A1 海報展示）
- **組員 A（核心表徵與不確定度）**：Module 1 `VSetOnboardingEncoder`（Meta-training、DeepSets vs Set Transformer 消融、$\beta$-uncertainty 校準曲線與極低預算 $k=20..200$ 表現）。
- **組員 B（語意蒸餾與殘差路由）**：Module 2 `DistilledResidualRouter`（Pure-PyTorch LoRA、教師蒸餾、Standalone vs Residual Fusion、112 模型與外部資料集零樣本遷移、Accuracy-Latency Pareto 圖）。
- **組員 C（RL 智慧考官與系統整合）**：Module 3 `DQNProbingAgent`（離散分桶環境與 Reward 設計、DQN 訓練與停考曲線、統一評測流水線與 A1 海報圖表整合）。

---

## 2. 執行環境、硬體限制與嚴格守則（Codex 必讀）

### 2.1 已驗證的軟體與硬體環境
- **Python 執行檔（務必全程使用此 venv）**：`.\tmp\routing-text-env\Scripts\python.exe`
- **GPU**：`NVIDIA GeForce RTX 5070 Ti`（16 GB VRAM，`torch 2.10.0.dev20251209+cu128`）
- **已安裝套件**：`torch`, `transformers==4.57.1`, `sentence-transformers==5.1.2`, `accelerate==1.11.0`, `scipy==1.15.3`, `pandas==2.3.3`, `matplotlib==3.10.6`, `joblib==1.5.2`, `catboost==1.2.8`, `tabicl`。
- **明確缺漏（禁止自行 `pip install`）**：`peft` 與 `datasets` **未安裝**。Module 2 的 LoRA **必須自己用純 PyTorch 實作 `LoRALinear`**（約 25 行，不要依賴 `peft`）。

### 2.2 鎖定版本的預訓練骨幹（與專案快取一致）
- **主要文字編碼器**：`sentence-transformers/all-mpnet-base-v2`，revision `e8c3b32edf5434bc2275fc9bab85f82640a19130`（參見 `src/coldstart/distilled_text.py`）。
- **可選次要實驗骨幹**：`Qwen/Qwen2.5-0.5B-Instruct`，revision `7ae557604adf67be50417f59c2c2f167def9a775`（參見 `src/coldstart/capability_text.py`，僅在主幹完成後行有餘力時作比較）。

### 2.3 非破壞性檔案隔離規則（Non-Destructive Isolation）
所有新增程式碼與輸出必須完全隔離於以下目錄，**嚴禁覆蓋或修改**既有的 `artifacts/main_v2/`、`artifacts/capability_routing/`、`reports/routing/`、或破壞現有 `python -m pytest -q`：
- 新增函式庫模組：`src/coldstart/dl_router/`
  - `__init__.py`
  - `set_encoder.py`（Module 1）
  - `distilled_residual.py`（Module 2 + Pure-PyTorch `LoRALinear`）
  - `rl_prober.py`（Module 3）
  - `data_bridge.py`（安全讀取既有資料切分、disjointness 斷言與統計檢定包裝）
- 新增實驗腳本：`scripts/dl_experiments/`
  - `train_vset_encoder.py`
  - `train_residual_distilled.py`
  - `train_rl_prober.py`
  - `evaluate_all_dl.py`
  - `plot_dl_figures.py`
- 新增模型權重與快取：`artifacts/dl_extensions/`
- 新增表格、報告與海報圖片：`reports/dl_extensions/`

### 2.4 簡潔驗證與運算原則（遵循 `AGENTS.md`）
- 禁止寫多餘的 SHA256/checksum 驗證程式或灌水式 smoke-test 測試檔。
- 使用針對性的核心斷言（資料零重疊檢查、梯度回傳檢查、Permutation Invariance 檢查），把主要時間留給真實訓練、超參驗證與統計評估。

---

## 3. 資料切分與零洩漏評估協議（已驗證的檔案與欄位）

### 3.1 核心資料載入方式（直接重用現有 Helper）
- 主資料與名單：`evaluate_capability_router.py` 的 `input_context(ROOT / "artifacts/main_v2")` 與 `test_rosters(d, split, prepared, family)`。
- 題目文字：`panel_capabilities.py` 的 `panel_text(prompt_ids, ROOT / "data/raw")`。
- 統計檢定：`evaluate_capability_router.py` 的 `metrics`、`paired_gain`，以及 `replicate_release_panels.py` 的 `two_way_interval`（用於 15 份題單同時對題目與題單抽樣之 95% 信賴區間）。

### 3.2 四大評測戰場與嚴格資料邊界

#### (A) 五任務確認基準：`audited_13`（13 模型）與 `expanded_37`（37 模型）
1. **3-Seed 開發與確認切分**（`artifacts/capability_routing/confirmation/questions.npz` 與 `artifacts/main_v2/split.json`）：
   - 訓練模型：`62` 個 `train_models`（主線）；若有需要對比 75 模型參考版，須明確標記並分開建表，**主實驗嚴格固定 62 模型（或驗證集內做 62 模型訓練）**。
   - 驗證模型與題組（**唯一允許選模型、選超參、選 $\beta$、選 Gate、選 RL 停考閾值的地方**）：`13` 個 `val_models` × `development` (`(3372,)`)。
   - 訓練題組：`training` (`(10748,)`)，其中包含探題種子 `balanced_11`, `balanced_23`, `balanced_37`（各 `(200,)`）。
   - 測試題組（訓練與選參期間**嚴禁讀取任何標籤**）：`confirmation` (`(4985,)`) 與 `previous_test` (`(3370,)`)。
2. **15-Panel 獨立抽樣重複確認基準**（`artifacts/capability_routing/confirmation/nominal-replication/study.npz`）：
   - 訓練題：`train` (`(6387,)`)；探題題單：`panels` (`(15, 200)`，對應 `seeds` `9200..9214`)。
   - 測試題：`confirmation` (`(4985,)`), `novel` (`(419,)`), `active` (`(1600,)`), `coverage` (`(532,)`)。
   - **關鍵**：在跑 15-panel 確認基準時，Module 1 / Module 2 必須只用 `study.npz` 的 `train` (`6387` 題) 訓練模型（另存獨立 checkpoint，例如 `artifacts/dl_extensions/vset_study6387/`），確保與 `study.npz` 的所有測試集與 15 份題單完全無題幹重疊！

#### (B) 預先算好的重裝備教師訊號（直接讀現成檔案，**絕對不要重跑 6–8 顆 LLM**）
- 檔案位置：`artifacts/capability_routing/confirmation/evidence_{proxy}_development.npz`（已驗證內含 `14,120` 題 = `10,748` training + `3,372` development）。
- 建議取用代理：`("qwen", "math", "yi", "phi", "moe-gated", "bagel-gated")`（與 `confirmation/selection.json` 一致）。
- 讀取方式：直接呼叫 `train_conditional_router.py` 的 `proxy_data(ROOT / "artifacts/capability_routing/confirmation", ids, proxies, "development")` 並搭配 `conditional_text.py` 的 `consensus_features(...)`。
- **禁止事項**：訓練與驗證階段**絕不可讀取** `evidence_*_evaluation.npz`（那是測試題的輔助模型輸出）；且學生端（Module 2）在推論時**只吃純文字題目**，完全不呼叫輔助模型！
- 若同時蒸餾 `NominalResponse` 教師軟標籤：讀取 `artifacts/capability_routing/confirmation/nominal-large/dev.npz`（`history`: `(62, 41)`, `means`: `(5, 62)`）或 `artifacts/capability_routing/confirmation/nominal-replication/ensemble_nets.joblib`，只針對 `training` (`10,748`) 或 `study['train']` (`6,387`) 題目產生教師 logits。

#### (C) 官方 112 模型乾淨 15 題單基準（`release_112`）
- 題單與測試集：`artifacts/capability_routing/release_confirmation/coverage/` 底下的 `panels.npz`（`control` `(15, 200)`、`coverage` `(15, 200)`）、`reserve.npz`（`prompt_ids` `(1503,)`、`groups` `(1500,)`）、以及 `artifacts/capability_routing/release112/original.npz`（`prompt_ids` `(3000,)` 官方測試題與原版 EmbedLLM 結果）。
- 既有 CPU Baseline 選擇紀錄：`routes.npz`（`prompts`: `(4503,)`, `fresh_count=1503`, `control`/`coverage`: `(15, 4503)`）。
- **兩種嚴格合規的評測方式（報告中清楚區分）**：
  1. **嚴格面板內（Strict Panel-Only, Zero Extra History）**：只使用該次 200 題 × 112 模型的答題矩陣，搭配我們在**不與 `reserve.npz` / `release112/original.npz` / 15 份 `panels` 任何題組重疊**的訓練題（如 `cover_release_panels.py` 定義之 `available` 池）上訓練好的「通用文字特徵器（LoRA-MPNet）」或 VSet Encoder，與 `panel_text_kernel`（15 份平均 61.90% / 67.27%）進行公平對比，檢驗是否能縮小與 full-data deterministic EmbedLLM（66.33% / 73.16%）的 ~4.4 pp 落差。
  2. **混合殘差版（Text-Kernel + Frozen Neural Semantic Features）**：將學到的語意特徵或神經對比殘差併入 CPU text-kernel 的 3-fold 面板內交叉驗證，看是否帶來穩定增益。

#### (D) 外部零樣本遷移基準（Zero-Shot External Transfer）
- `LLMRouterBench`（20 模型、1,330 測試題）：呼叫 `confirm_external_panels.py` 的 `llmrouterbench()`，並利用 `artifacts/external_routing/features.npz` 與 3 組 `orders`（200 題）。
- `xRouteBench`（15 模型、1,141 測試題）：呼叫 `confirm_external_panels.py` 的 `xroutebench()`，並利用 `artifacts/xroute_onboarding/features.npz` 與 3 組 `orders`（200 題）。
- **重要規定**：外部資料集的模型與題目**完全不參與任何 Module 1/2/3 的微調**，純粹以凍結模型直接上線測試「少題冷啟動適應」與「未知任務/未知模型池的泛化力」。

### 3.3 必報統一指標
每個方法與每組消融都須輸出：
- `macro` Accuracy（各 benchmark 等權平均）與 `micro` Accuracy（全題平均）
- `top_share`（最高單一模型流量占比，用來檢查是否退化成「全部無腦選冠軍模型」）
- `mean_models_used`（實際派到幾個不同模型）
- `paired_gain` + `95% Bootstrap CI`（對比 `CPU 18D`、`EmbedLLM-200`、`EmbedLLM-known`）與 `wins / 15`
- `rescues`（救回題數）vs `harms`（換錯題數）
- 實測效率：`train_seconds`、`onboard_ms_per_model`、`infer_ms_per_query`、`peak_vram_mib`

---

## 4. 三大模組詳細架構與實作規格

---

### Module 1（必做核心 A）：`VSetOnboardingEncoder` — Variational Set Transformer 冷啟動編碼器

#### 4.1 設計核心
以單次神經網路前向傳播（Amortized Variational Inference），將任意長度 $k \in [10, 200]$ 的無序小考答題紀錄集合 $\mathcal{S}_m = \{(x_i, d_i, y_{m,i})\}_{i=1}^k$，直接編碼成模型潛在能力的高斯後驗分布 $\mathcal{N}(\mu_m, \operatorname{diag}(\sigma_m^2))$ 與領域基礎能力向量 $a_m$。

#### 4.2 網路架構（`src/coldstart/dl_router/set_encoder.py`）
1. **`ProbeTokenizer`（題目-作答融合層）**：
   - 輸入對每個小考題 $i$：
     - `q_feat`: 標準化後的題目表徵（$D_q=768$ MPNet 向量；或於聯合版接 Module 2 輸出的 $D_q$ 向量）
     - `dom_onehot`: $B$ 維題庫 one-hot（訓練時以 **30% 機率將整組 `dom_onehot` 設為全 0**，強迫模型在沒有人工 benchmark 標籤時也能僅靠語意運作，以利外部資料集如 `LLMRouterBench`/`xRouteBench` 直接零樣本遷移！）
     - `hist_stats`: 嚴格只用訓練模型算出的該題統計 $[\bar{y}^{\text{hist}}_i,\ \text{std}^{\text{hist}}_i,\ \text{logit}(\text{clip}(\bar{y}^{\text{hist}}_i, 0.02, 0.98))]$（3 維；若遇到外部未見題，預設使用單題難度估計器或中性值 $[0.5, 0.25, 0.0]$）
     - `outcome`: $[y_{m,i},\ 2 y_{m,i} - 1,\ y_{m,i} - \bar{y}^{\text{hist}}_i]$（3 維，同時保留絕對對錯與相對歷史平均的殘差）
   - 經兩層投影 MLP (`Linear -> LayerNorm -> GELU -> Linear`) 轉為 $d_{\text{model}} = 192$ 維 Token 向量（**不加 Positional Encoding**，保證對題目順序完全 Permutation-Invariant）。
2. **`SetTransformerEncoder` + `PMA`（Pooling by Multihead Attention）**：
   - 2 層 Pre-Norm `nn.TransformerEncoderLayer(d_model=192, nhead=4, dim_feedforward=384, dropout=0.15, activation="gelu", batch_first=True, norm_first=True)`。
   - **PMA 池化層**：學習 $L=4$ 個 Seed 向量 $S \in \mathbb{R}^{4 \times 192}$，透過 Multi-Head Cross-Attention（`Query=S, Key=Value=H_enc, key_padding_mask=pad_mask`）把不定長度的題目集合壓縮成 $4 \times 192$，展平後經兩層殘差 MLP 輸出：
     - $\mu_m \in \mathbb{R}^{r}$（能力後驗均值，預設 $r=32$）
     - $\log \sigma_m^2 \in \mathbb{R}^{r}$（對數變異數，`.clamp(-6.0, 2.0)`，對應 $\sigma_m \in [e^{-3}, e^{1}]$）
     - $a_m \in \mathbb{R}^{B_{\text{anchor}}}$（可選之顯式領域錨點殘差；若在 `domain-blind` 模式下設為透過 `dom_prob` 軟加權）
   - 另有對照組 **`DeepSetsPooling`**（將 PMA 替換為 Masked Mean + Max Pooling），直接於 `ablation_table.csv` 比較。
3. **`QuestionHead` 與不確定度感知評分（Uncertainty-Aware Scoring）**：
   - 給定新題 $x_q$（與預測或真實之領域機率 $\hat{p}_{\text{dom}}(x_q) \in \mathbb{R}^B$）：
     - 預測題目能力需求向量 $q(x_q) \in \mathbb{R}^r$（經 `tanh(·) / sqrt(r)` 約束尺度避免與 $\mu_m$ 共線發散）與題目共同難度 $b(x_q) \in \mathbb{R}$。
   - **訓練階段（Reparameterization Trick）**：
     $$\tilde{z}_m = \mu_m + \sigma_m \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$
     $$\text{logit}_{m,q} = b(x_q) + a_m^\top \hat{p}_{\text{dom}}(x_q) + \tilde{z}_m^\top q(x_q)$$
   - **推論階段（解析高斯積分＋保守下界 LCB，無需抽樣、單次前向傳播完成）**：
     $$\hat{m}_{m,q} = a_m^\top \hat{p}_{\text{dom}}(x_q) + \mu_m^\top q(x_q), \qquad \hat{s}_{m,q} = \sqrt{\sum_{j=1}^{r} \sigma_{m,j}^2 q_j(x_q)^2 + 10^{-6}}$$
     $$\text{RouteScore}_{m,q}(\beta) = \hat{m}_{m,q} - \beta \cdot \hat{s}_{m,q}$$
     其中保守係數 $\beta \in \{0.0, 0.1, 0.25, 0.5, 0.75, 1.0\}$ **嚴格只在驗證集（13 `val_models` × `development` 3,372 題）上挑選**。注意題目共用難度 $b(x_q)$ 在同一題內對所有候選模型相同，因此比較分數時自動消去，不干擾同題排序。

#### 4.3 Episodic Meta-Training 流程（`scripts/dl_experiments/train_vset_encoder.py`）
- **資料**：`train_models`（62 個模型）與 `training`（10,748 題；15-panel 版用 `study["train"]` 6,387 題）。
- **每個 Episode Step**：
  1. 從 62 個訓練模型中抽出 $M_{\text{ep}} = 16$ 個模型（偶數步均勻抽樣，奇數步向強模型加權，模擬競爭型模型池，參考 `train_episodic_capabilities.py`）；其餘 $62 - 16 = 46$ 個模型用來即時計算該步的 `hist_stats`（避免目標模型自己的標籤洩漏進輸入統計！）。
  2. 隨機抽取本步小考預算 $k \sim \{15, 25, 40, 60, 100, 150, 200\}$，從訓練題池抽 $k$ 題作為 Support Set $\mathcal{S}$、另抽不相交的 $Q = 256$ 題作為 Query Set $\mathcal{Q}$（皆按 benchmark 分層或隨機混合，確保不同預算與比例都看過）。
  3. 前向傳播 $\mathcal{S}$ 得各模型 $(\mu_m, \sigma_m, a_m)$，再與 $\mathcal{Q}$ 計算預測 logits。
- **Loss 函數**：
  $$\mathcal{L} = \mathcal{L}_{\text{BCE}}(\text{logit}_{m,q}, y_{m,q}) + \lambda_{\text{rank}} \mathcal{L}_{\text{PairRank}}(\hat{r}_{:,q}, y_{:,q}) + \lambda_{\text{KL}}(t) \cdot \frac{1}{M_{\text{ep}}} \sum_m D_{\text{KL}}\big(\mathcal{N}(\mu_m, \sigma_m^2) \,\|\, \mathcal{N}(0, I)\big) + 0.1\,\mathcal{L}_{\text{dom\_CE}}$$
  - $\mathcal{L}_{\text{PairRank}}$：對每個 query 題目，只針對「模型 $m_1$ 答對、模型 $m_2$ 答錯」的配對 $(y_{m_1,q}=1, y_{m_2,q}=0)$ 計算加權 $\text{softplus}(-(\text{logit}_{m_1,q} - \text{logit}_{m_2,q}))$，並給予「高整體能力模型之間（top-tier peers）」較高權重，避免路由器只學會分辨強弱懸殊模型而不會在頂尖模型間細分專長。
  - $\lambda_{\text{rank}} = 0.8$（消融組測試 $0.0$ 即 BCE-only）。
  - $\lambda_{\text{KL}}(t)$：線性 Warmup 從 $0 \to 10^{-3}$（前 30% steps 爬升）。
  - Optimizer：`AdamW(lr=5e-4, weight_decay=1e-2)` + CosineAnnealingLR，總步數 `4,000 steps`，每 `250 steps` 在 `val_models × development`（固定 $k \in \{50, 100, 200\}$）上評估驗證路由準確率並存最佳 checkpoint（3 個種子 `11, 23, 37`）。

---

### Module 2（必做核心 B）：`DistilledResidualRouter` — Pure-PyTorch LoRA 多教師知識蒸餾與信心閘門殘差融合

#### 4.4 設計核心
一方面提供「純深度學習、零輔助 LLM 延遲」的語意題目編碼器（可接 Module 1 做全神經端到端路由），另一方面與強大的 CPU 18D Baseline 透過「信心閘門（Confidence Gate）」互補融合，檢驗神經語意是否能突破 TF-IDF 的理解天花板。

#### 4.5 架構設計（`src/coldstart/dl_router/distilled_residual.py`）
1. **Pure-PyTorch `LoRALinear`（無需 `peft`）**：
   - 包裝既有 `nn.Linear(in_features, out_features)`，凍結原始 `weight`/`bias`，新增低秩旁路 $W_A \in \mathbb{R}^{r \times d_{\text{in}}}$（Kaiming uniform 初始化）與 $W_B \in \mathbb{R}^{d_{\text{out}} \times r}$（**零初始化**，保證訓練起點與預訓練模型等價），計算 $y = W_0 x + \frac{\alpha}{r} B(A(\text{Dropout}(x)))$。
   - 套用於 `sentence-transformers/all-mpnet-base-v2`（revision `e8c3b32edf5434bc2275fc9bab85f82640a19130`）最頂端 4 層 Transformer block（第 8–11 層）的所有 attention `query`, `key`, `value`, `dense` 投影層（$r=8, \alpha=16.0, \text{dropout}=0.1$）。
   - 文字截斷規則沿用 `src/coldstart/distilled_text.py`（`max_len=256`，保留前 40% 題幹與後 60% 選項/提問尾端），並使用 `torch.amp.autocast("cuda", dtype=torch.bfloat16)` 加速訓練。
2. **Attention Pooling 與多任務讀出頭（Multi-Head Student）**：
   - Pooling：用一層輕量 Attention Pooling（或 Mean + CLS 串接）從 `last_hidden_state` 取得題目向量 $h(x) \in \mathbb{R}^{768}$，經投射層 `768 -> 256`（LayerNorm + GELU + Dropout 0.15）得到共用表徵 $u(x)$，再接 4 個輸出頭：
     1. **`skill_head`**：輸出 $q_{\text{lora}}(x) \in \mathbb{R}^{32}$，與訓練模型隱向量矩陣 $Z_{\text{hist}} \in \mathbb{R}^{62 \times 32}$ 內積得到歷史模型相對優勢 logits，且可直接送入 Module 1！
     2. **`difficulty_head`**：輸出單題難度 $b(x) \in \mathbb{R}$。
     3. **`aux_teacher_head`**：預測壓縮後的重裝備輔助模型共識特徵 $\hat{t}_{\text{aux}}(x) \in \mathbb{R}^{24}$（從預先算好之 6 代理模型 `consensus_features` 在訓練集上做 SVD 取前 24 主軸作為監督目標）。
     4. **`domain_head`**：預測題目所屬 benchmark 分類 logits $\hat{p}_{\text{dom}}(x) \in \mathbb{R}^B$。

#### 4.6 多教師蒸餾訓練目標（`scripts/dl_experiments/train_residual_distilled.py`）
僅在訓練集（`training` 10,748 題 或 `study["train"]` 6,387 題）上訓練，教師訊號**全部來自已存在的離線快取**：
1. **真實對錯二元損失（$\mathcal{L}_{\text{BCE}}$）＋ 模型對比排序損失（$\mathcal{L}_{\text{PairRank}}$）**：直接監督 62 個訓練模型的答對/答錯紀錄與題內模型優劣差異（參考 `distilled_text.py` 做法，並扣除各 benchmark 基礎勝率使模型專注學「誰在這題特別強」）。
2. **教師軟分佈蒸餾（$\mathcal{L}_{\text{KL\_teacher}}$）**：從預先算好的 `NominalResponse` + `proxy_data(..., "development")` 計算訓練題上的 62 模型軟勝率分佈 $P_{\text{teacher}}(\cdot \mid x_i)$（使用溫度 $T=2.0$ 的 softmax over models），用 KL Divergence 引導學生學出跨模型排序關係與不確定度平滑。
3. **輔助特徵回歸蒸餾（$\mathcal{L}_{\text{aux}}$）＋ 領域分類（$\mathcal{L}_{\text{dom}}$）**：`SmoothL1Loss` 對齊 24 維代理模型共識/選項不穩定度向量 + `CrossEntropyLoss` 對齊 benchmark。
$$\mathcal{L}_{\text{M2}} = \mathcal{L}_{\text{BCE}} + 0.9\,\mathcal{L}_{\text{PairRank}} + 0.5\,T^2 \mathcal{L}_{\text{KL\_teacher}} + 0.35\,\mathcal{L}_{\text{aux}} + 0.15\,\mathcal{L}_{\text{dom}}$$
- Optimizer：`AdamW` 分層學習率（LoRA + Pooler: `1.5e-4`, Heads/Latents: `8e-4`, `weight_decay=0.02`），Cosine 退火 + 10% linear warmup，batch size `64`，約 `10 epochs`（在 RTX 5070 Ti 上約 6–10 分鐘即可完成）。
- 訓練完畢後，匯出所有題目的 `q_lora(x)`（$N \times 768$ 與 $N \times 32$）存檔，並接著在上面訓練一組 `VSetOnboardingEncoder (Joint)`（或進行 500 步端到端微調），形成完全體 **Standalone Neural Router (`VSet + LoRA-Distilled`)**。

#### 4.7 兩種評估模式與「信心閘門殘差融合」（必同時報告）
1. **模式 A — 純深度學習路由器（`Standalone DL: VSet + LoRA-Distilled`）**：
   - 完全不用 TF-IDF / SVD / Kernel Ridge，證明純 PyTorch 神經網路本身即具備極強競爭力。
2. **模式 B — 信心閘門殘差融合（`CPU-18D + DL Residual Gate`）**：
   - 對每道測試題 $x_q$，將 CPU 18D 路由器（如 `roster-200` / `panel_text_kernel`）與純神經路由器的候選分數分別做題內 z-score 標準化（減題內均值、除題內標準差）：$\tilde{S}_{\text{CPU}}(x_q), \tilde{S}_{\text{DL}}(x_q) \in \mathbb{R}^M$。
   - 兩種融合策略（均嚴格只在驗證集訓練/選定參數）：
     - **固定殘差權重**：$S_{\text{res}}(x_q) = \tilde{S}_{\text{CPU}}(x_q) + \alpha \cdot \tilde{S}_{\text{DL}}(x_q)$，$\alpha \in \{0.1, 0.25, 0.5, 0.75, 1.0\}$。
     - **神經信心閘門（`ConfidenceGateMLP`）**：一個 2 層小型 MLP $g_\phi(c_q) \in (0, 1.5)$，輸入題目不確定特徵 $c_q = [\text{margin}_{\text{CPU}}, \text{entropy}_{\text{CPU}}, \overline{\sigma}_{\text{VSet}}, \text{max\_std}_{\text{VSet}}, \text{agreement}_{\text{top1}}, \hat{p}_{\text{dom}}]$（直覺：當 CPU 版前兩名分差很小、或語意複雜時，自動調高 DL 殘差比重！），嚴格在 `val_models × development`（或訓練集內 Leave-One-Fold-Out 模擬池）用 Listwise/Pairwise Routing Loss 訓練 300 步。
3. **官方 112 模型驗證路徑**：
   - 用與 `release_confirmation/coverage` 完全不重疊的剩餘訓練題，預先學好通用的語意難度/特徵頭（或凍結 5-task LoRA-MPNet 提取語意表徵 `768 -> 16D SVD` 併入 `panel_text_kernel` 與 `VSet` 面板評估），實測在 15 份 200 題面板上，與 `panel_text_kernel`（61.90% / 67.27%）和 full-data deterministic EmbedLLM（66.33% / 73.16%）的差距能縮小多少。

---

### Module 3（進階亮點 — Deep RL）：`DQNProbingAgent` — Dueling Double DQN 智慧考官

#### 4.8 設計核心（解決連續動作空間太大與 EVPI 無效的問題）
不讓 RL 直接從上萬題挑選單題，而是設計成**「分層題桶（Bucketed）序貫出題與停考 MDP」**，並直接接上 Module 1 (`VSetOnboardingEncoder`) 即時算出的模型均值與不確定度 $(\mu_t, \sigma_t)$ 當作 State：

1. **離散題桶設計（$K = 15$ 個題桶）**：
   - 僅使用 62 個訓練模型的歷史平均答對率（對驗證與測試模型完全不可見），將每個 benchmark（5 個）的可用候補題池依難度三等分為 **Easy / Medium / Hard**（共 $5 \times 3 = 15$ 桶）。
2. **MDP 定義（`src/coldstart/dl_router/rl_prober.py`）**：
   - **初始暖機（Warm-up）**：先固定均衡抽出 10 題（每個 benchmark 2 題），計算初始後驗 $(\mu_0, \sigma_0)$。
   - **Action Space（16 個離散動作）**：
     - $a \in \{0, \dots, 14\}$：從第 $a$ 個「benchmark × 難度」題桶抽出下一小批 $b = 5$ 道未考過的題目（若某桶題目不足 $b$ 題則將該動作 Mask 為 $-\infty$）；
     - $a = 15$：**`STOP`（停止出題）**，直接以當下模型後驗進場路由（最大步數 $T_{\max} = 38$ 步，即上限 $10 + 38 \times 5 = 200$ 題）。
   - **State Space（固定維度 $s_t \in \mathbb{R}^{41}$）**：
     - 候選模型池當下的後驗不確定度摘要：各模型 $\sigma_m$ 的平均、最大值、75 分位數、前兩名強者之平均不確定度（4 維）；
     - 在一組固定的「訓練集內不相交 160 題參考題庫（32 題/benchmark）」上，使用 Module 1 即時預測的路由決策信心特徵：平均 top1-top2 分差 margin、高風險不確定題比例（$\hat{s}_{1,q} + \hat{s}_{2,q} > \text{margin}$ 的占比）、預測勝率分布熵、近兩步前兩名模型切換率（6 維）；
     - 各題桶已使用題數比例（15 維）與目前觀測答對率（15 維，未考桶補 0.5）；
     - 已用總題數比例 $t / 200$（1 維）。
     - *註*：同時支援 **Pool 模式**（13 模型一起冷啟動，每批對池中尚不確定的模型或全池問同批 5 題）與 **Add-One 模式**（最強訓練模型 Incumbent ID 50 對上單一 Newcomer，直接對齊 `pilot_competitive_onboarding.py`）。
   - **Reward Function**：
     - 每執行一次出題動作 ($a < 15$)：給予即時懲罰 $-c_{\text{probe}}$（出題成本），加上潛在能力塑造獎勵（Potential-based Shaping）$\gamma_{\text{shape}} \cdot (\text{RefAcc}_t - \text{RefAcc}_{t-1})$（僅使用純訓練集參考題庫的代理準確率變化）。
     - 當選擇 `STOP` 或達到 200 題上限時：給予終端獎勵 $(\text{EpisodeQueryAcc}_{\text{final}} - \text{EpisodeQueryAcc}_{\text{warmup}})$。
     - 掃描三組成本係數 $c_{\text{probe}} \in \{0.0005,\ 0.0015,\ 0.003\}$，訓練三個不同省題傾向的 Agent，畫出完整的 **Probe Count vs. Accuracy 帕累托曲線**！
3. **網路與演算法（`DuelingDoubleDQN`）**：
   - Backbone：`Linear(41, 128) -> LayerNorm -> GELU -> Linear(128, 128) -> LayerNorm -> GELU`
   - Dueling Heads：Value stream `Linear(128, 64) -> GELU -> Linear(64, 1)` + Advantage stream `Linear(128, 64) -> GELU -> Linear(64, 16)`，合併公式 $Q(s, a) = V(s) + A(s, a) - \text{mean}_{a' \in \text{valid}}(A(s, a'))$（僅對合法未滿的動作取平均！）。
   - Double DQN Target：$y = r + \gamma \cdot Q_{\text{target}}(s', \arg\max_{a' \in \text{valid}} Q_{\text{online}}(s', a'))$（$\gamma = 0.99$）。
   - ReplayBuffer 容量 `50,000`，Batch Size `128`，Smooth L1 (Huber) Loss，Target 軟更新 $\tau = 0.005$，梯度裁切 `5.0`。
   - **模擬訓練環境**：僅使用 62 個訓練模型抽成多個 13-模型模擬池或 Add-One 配對，跑 `1,500 episodes`（因直接吃凍結的 Module 1 向量快取與 batch GPU forward，全程僅約 5–8 分鐘）。
   - **評測對照**：在完全未見的 `audited_13` 與 `expanded_37` 測試集（3 seeds）上，與 **Balanced Random (同題數)**、**EVPI Stopping**、**Fixed-200** 公平比較（同探題預算下 Macro/Micro 準確率與省題百分比）。

---

## 5. 實驗矩陣、執行順序與預期產出檔案

### 5.1 腳本執行順序（全部使用 `.\tmp\routing-text-env\Scripts\python.exe`）
1. `python scripts/dl_experiments/train_vset_encoder.py --seeds 11 23 37 --device cuda`
   - 訓練主基準（`questions.npz` 10,748 題）與 15-panel 乾淨切分（`study.npz` 6,387 題）之 `VSetOnboardingEncoder`，並自動完成 DeepSets / BCE-only / $\beta$-selection 消融。
2. `python scripts/dl_experiments/train_residual_distilled.py --seeds 11 23 37 --device cuda`
   - 訓練 Pure-PyTorch LoRA + 多教師蒸餾編碼器（分別產出 3-seed 與 `study.npz` 15-panel 版本 + 用於 `release_112` 不重疊題組的通用語意表徵），訓練聯合版 `VSet+LoRA` 與驗證集上的 `ConfidenceGateMLP`。
3. `python scripts/dl_experiments/train_rl_prober.py --seeds 11 23 37 --costs 0.0005 0.0015 0.003 --device cuda`
   - 訓練 Pool 模式與 Add-One 模式之 `DuelingDoubleDQN` 主動選題/停考模型。
4. `python scripts/dl_experiments/evaluate_all_dl.py --device cuda`
   - 執行全戰場（`audited_13`, `expanded_37`, `15-panel nominal replication`, `release_112`, `LLMRouterBench`, `xRouteBench`, `budget sweep k=20..200`, `RL probing`, `latency & VRAM profiling`）完整評測與統計檢定（含 `two_way_interval` 與 `paired_gain`），寫出所有 CSV 與總報告。
5. `python scripts/dl_experiments/plot_dl_figures.py`
   - 生成 4 張高解析度（300 DPI）海報級圖表。

### 5.2 `reports/dl_extensions/` 必產出檔案清單
- **數據表（CSV）**：
  1. `summary_table.csv`：各基準（`audited_13`, `expanded_37`, `release_112`, `LLMRouterBench`, `xRouteBench`）下，各方法（`CPU-18D`, `EmbedLLM-200`, `EmbedLLM-known`, `VSet-MPNet (Core A)`, `VSet+LoRA-Distilled (Standalone DL)`, `CPU-18D + DL Residual Gate (Hybrid)`）的 `macro`, `micro`, `top_share`, `mean_models_used`。
  2. `paired_comparisons.csv`：配對差異 `gain`、`95% Bootstrap CI`、`wins`、`rescues`、`harms`。
  3. `budget_curve.csv`：$k \in \{20, 40, 60, 100, 120, 200\}$ 各探題預算下，`CPU-18D`、`VSet`、`VSet+LoRA`、`Hybrid`、`EmbedLLM-k` 的準確率曲線（觀察低預算優勢）。
  4. `ablation_table.csv`：消融對照（Mean-Pool DeepSets vs Set Transformer PMA、$\beta=0$ vs 驗證選定 $\beta$、BCE-only vs BCE+PairRank、LoRA 微調 vs 凍結 MPNet、固定 $\alpha$ vs `ConfidenceGateMLP`）。
  5. `latency_vram.csv`：實測訓練時間、新模型冷啟動耗時（ms/model）、單題推論延遲（ms/query，batch=16 及全批）與 RTX 5070 Ti 峰值 VRAM（MiB），對比 `6-proxy Nominal`（96–132s / 48 題）與 `CPU-18D`。
  6. `rl_probing_summary.csv`：3 種 cost 下 `DQNProbingAgent` 的平均停考題數、節省探題比例、準確率與對比 `Balanced Random (同題數)` / `EVPI` 的配對增益。
- **分析報告（Markdown）**：
  - `DL_EXTENSIONS_REPORT.md`：忠實彙整所有真實實驗數據、顯著性區間、失效/平手案例診斷（如實呈現哪裡贏、哪裡只是打平或為什麼某些情況下傳統 ML 仍具優勢），供撰寫期末報告與海報直接引用。
- **海報圖表（300 DPI PNG，清楚中文或英文標註、Error bars / 95% CI）**：
  1. `fig1_budget_curve.png`：探題預算 $k \in [20, 200]$ 學習曲線（`audited_13` 與 `expanded_37` 雙子圖）。
  2. `fig2_accuracy_latency_pareto.png`：推論延遲（log-scale ms/query）vs. 準確率 Pareto 前緣圖（標註 CPU-18D、Heavy 6-Proxy Nominal、Standalone DL、Hybrid Residual）。
  3. `fig3_uncertainty_and_ablation.png`：模組消融長條圖＋不確定度 $\beta$ 與極少題數 $\sigma$ 校準分析圖。
  4. `fig4_rl_probing_efficiency.png`：RL 智慧考官停考題數分布與「平均題數 vs. 路由準確率」曲線（對比 Random / EVPI / Fixed-200）。

---

## 6. 防踩雷檢查清單（Codex 實作前自檢）

1. **絕對零洩漏斷言**：每個腳本開頭必須檢查 `set(train_models).isdisjoint(set(val_models))`、`set(train_models).isdisjoint(set(test_models))`、`set(train_groups).isdisjoint(set(test_groups))`，且 `evidence_*_evaluation.npz` **嚴禁**出現在任何訓練或驗證程式碼路徑中。
2. **歷史統計防洩漏**：計算單題平均答對率 $\bar{y}^{\text{hist}}_i$ 與難度分桶（Module 3）時，只可使用當前訓練模型池；在 Meta-training step 中，更須從 `46` 個非當前 Episode 目標模型的子集計算，避免目標模型偷看自己的成績。
3. **112 模型與外部資料集的正確維度適配**：Module 1 若用到 `dom_onehot`，必須把「題庫語意向量 / 領域數無關架構」（或 `domain-dropout` + Zero-Domain 推論模式）實作乾淨，否則跨到 10 個 benchmark（`release_112`）或 3 個 benchmark（`LLMRouterBench`）時會維度爆掉。設計上建議 `VSetOnboardingEncoder` 在跨領域遷移或固定推論時統一支援 `domain_ids=None`（自動補全 0 領域遮罩向量）。
4. **控制總訓練與執行時間**：三個模組加上完整評測，在 RTX 5070 Ti 上總執行時間應控制在 **25–45 分鐘內**。若單一實驗腳本超過預計時間，優先檢查是否忘記 `torch.amp.autocast("cuda", dtype=torch.bfloat16)` 或將所有文字 token 事先快取。
5. **誠實報告結果**：不得為了刷好看的數字而調測試集超參或修改評估腳本；若某個子模組只在低探題數 ($k \le 60$) 或特定外部資料集勝出、或在 `k=200` 與 CPU-18D 打平，必須在 `DL_EXTENSIONS_REPORT.md` 如實分析原因。
