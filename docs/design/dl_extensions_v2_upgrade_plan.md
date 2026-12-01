# Deep Learning Extensions v2 Upgrade Specification (`dl_extensions_v2`)

**課程**：NYCU 2026 Fall Deep Learning Practice 期末專題  
**執行環境**：Windows PowerShell / `.\tmp\routing-text-env\Scripts\python.exe` / RTX 5070 Ti (16 GB VRAM, CUDA 12.8, PyTorch 2.10)  
**前版基準**：完全保留 `artifacts/dl_extensions/` 與 `reports/dl_extensions/`（v1 成果），所有 v2 升級均寫入獨立目錄，以嚴格對照呈現「問題診斷 → 定向修復 → 實驗驗證」的完整研究故事。

---

## 1. v1 實驗診斷總結與 v2 升級目標

### 1.1 v1 已證實的強項（v2 必須保留並放大）
1. **極低探題預算（$k=20..120$）大勝傳統 ML 與同預算 EmbedLLM**：
   - `audited_13`：`VSet-MPNet` 在 $k=40, 60, 100, 120$ 分別贏過 `CPU-18D` **+11.32, +8.28, +8.59, +7.49 pp**（$k=60$ 即達 64.15%，接近 200 題水準，且贏同預算 EmbedLLM +9.82 pp）。
   - `expanded_37`：`VSet+LoRA-Distilled` 在 $k=20, 40, 60$ 贏過 `CPU-18D` **+1.66, +6.59, +3.16 pp**。
2. **2,000–5,000× 推論加速與低顯存**：`VSet+LoRA-Distilled` 單題推論 **0.515–1.248 ms**、峰值 **~1.1 GB VRAM**（舊重裝備 6-Proxy Nominal Ensemble 要 2,010–2,764 ms、14.2 GB）。
3. **外部零樣本遷移與輕量聚合架構驗證**：
   - `xRouteBench`（零微調）：`VSet+LoRA-Distilled` 達 **94.07%**，顯著贏過 `CPU-18D` 的 93.05%（**+1.02 pp，95% CI [+0.26, +1.75]**）。
   - 消融證實較輕量的 `DeepSets` 在 `audited_13`（65.50% vs 64.60%）與 `expanded_37`（67.46% vs 66.77%）均顯著贏過 2 層 `Set Transformer (PMA)`，並在 `audited_13` $k=200$ 單獨贏過 `CPU-18D`（+0.46 pp，95% CI > 0）。
   - `CPU-18D + fixed alpha` 在 `release_112` 四個切分上均小幅贏過 `CPU-18D`（如 `coverage_official` macro +0.72 pp，micro 62.14% vs 61.90%；`coverage_reserve` 67.59% vs 67.27%）。
4. **RL 主動選題（`expanded_37`）展現正效益**：在 `expanded_37` Pool 模式（`c=0.003`），`DQN` 省下 10% 探題（180 題）拿到 **68.83%**，顯著贏過同題數 `Balanced Random` **+1.99 pp（95% CI [+1.54, +2.47]）**。

### 1.2 從 v1 程式碼抓出的 4 個確切病因與 v2 定向修復

| 優先序 | v1 觀察到的缺陷 | 程式碼確切病因（已定位） | v2 定向修復方案 |
| :--- | :--- | :--- | :--- |
| **P0（必做）** | **`fig1` 紅線（Hybrid Gate）在 $k=20..120$ 沒吃到 DL 的 +8%～+11% 紅利** | `scripts/dl_experiments/train_residual_distilled.py` 的 `fit_gate` **只用 $k=200$ 訓練**，且 `ConfidenceGateMLP` 輸入**沒有 $k$ 與池大小 $M$**。因 200 題時 CPU 佔優，Gate 學會永遠壓低 DL 權重。 | **`BudgetAwareGateMLP`**：以 `log(k/200)`, `k/200`, `log(M/20)`, 雙邊 margin/entropy/std 作為領域數無關輸入，在 **$k \in \{20, 40, 60, 100, 120, 200\}$ 全預算**與多規模驗證子池訓練凸組合權重 $w \in [0, 1]$。 |
| **P0（必做）** | **`fig3` 右圖不確定度 $\sigma$ 竟為反指標（高 $\sigma$ 失誤率更低 65%→49%），中圖 $\beta$ 水平無效** | `src/coldstart/dl_router/set_encoder.py` 的 `QuestionHead` 未做 L2 歸一化，`std` 受題目向量長度 $\|q(x)\|$ 混雜；單樣本抽樣缺多樣本 NLL 校準，且 $\sigma$ 尺度過小導致 $\beta \in [0, 1]$ 無感。 | **L2 單位歸一化 `skill(x)` + `log(k/200)` 條件化 + MC-8 Variational Predictive NLL 訓練**，並改用 **Bayesian Routing Risk**（Probit Top1-Top2 翻轉機率 $u_{\text{flip}}$ 與 MacKay 預測熵）驗證校準與選擇性路由準確率。 |
| **P1（核心衝分）** | **37/112 模型池在 $k=200$ 時純 DL 落後 CPU ~5–11 pp，且 94–96% 集中派給單一模型** | (1) 每個模型**閉門單獨編碼**，無跨模型比較，且在 `study`/`release_112`/`external` 塞常數假統計 `[0.5, 0.25, 0]`；(2) `VSet+LoRA` 只傳 **32 維 `skills`** 造成嚴重資訊瓶頸；(3) `Set Transformer` 在 62 模型上過擬合。 | **`PoolAwareVSet`**：(1) 以當前候選池 $M \times k$ 做**留一法池內相對統計**與雙重中心化專長殘差；(2) **Gated Attention DeepSets + 1 層 Cross-Model Self-Attention** 顯式學模型間相對強項；(3) 吃滿 **800 維** `concat(pooled_768, skills_32)` LoRA 表徵。 |
| **P2（進階亮點）** | **`fig4` RL `add_one` 模式 450 次有 393 次考滿 200 題（幾乎不提早停考）** | `train_rl_prober.py` 成本 `0.0005..0.003` 相對於每步 argmax shaping `0.99*(next_ref - ref_acc)` 的波動太小，Agent 傾向拖到滿預算。 | **`DQNProbingAgent v2`**：接上新版 `PoolAwareVSet`，改用平滑期望準確率 shaping（降噪並降權至 `0.25`），掃描更大成本尺度 `c ∈ {0.001, 0.004, 0.012, 0.03}`，並於 `add_one` 同時測試強守門員 (`q100` ID 50) 與競爭型守門員 (`q90` ID 83)。 |

---

## 2. 非破壞性隔離、環境與快取重用規則

### 2.1 環境與目錄隔離
- **Python 執行檔**：`.\tmp\routing-text-env\Scripts\python.exe`（RTX 5070 Ti CUDA；**禁止執行 `pip install`**；`peft` 與 `datasets` 未安裝）。
- **嚴禁改動 v1 與既有檔案**：`artifacts/dl_extensions/`、`reports/dl_extensions/`、`artifacts/main_v2/`、`artifacts/capability_routing/`、`reports/routing/` 全部維持原封不動。
- **v2 專用目錄結構**：
  - 函式庫：`src/coldstart/dl_router/` 新增
    - `v2_encoder.py`
    - `v2_gate.py`
    - `v2_rl_prober.py`
  - 訓練與評估腳本：`scripts/dl_experiments_v2/`
    - `train_v2_encoder.py`
    - `train_v2_gate.py`
    - `train_v2_rl.py`
    - `evaluate_v2.py`
    - `plot_v2_figures.py`
  - 權重與快取：`artifacts/dl_extensions_v2/`
  - 表格、報告與海報圖：`reports/dl_extensions_v2/`

### 2.2 重用 v1 已算好之 LoRA 特徵快取（節省 ~25 分鐘重訓時間）
直接重用 `artifacts/dl_extensions/` 裡已完成驗證與儲存的 v1 LoRA-MPNet 權重與特徵檔（讀檔時須 `assert np.array_equal` 驗證 `prompt_ids` / `positions`）：
- **LoRA 特徵 (`pooled` 768 維 + `skills` 32 維 = `800 維`)**：
  - `main` 軌道：`artifacts/dl_extensions/student_main/joint_{11,23,37}_five_tasks.npz`（`prompt_ids: (22475,)`, `pooled: (22475, 768)`, `skills: (22475, 32)`）
  - `study` 軌道（僅在 4,376 乾淨題訓練）：`artifacts/dl_extensions/student_study/joint_{11,23,37}_five_tasks.npz`
  - `release` 軌道（排除所有 `release_held` 題組訓練）：`artifacts/dl_extensions/student_release/joint_{11,23,37}_features.npz` 與 `joint_{11,23,37}_release112.npz`
  - 外部資料集（使用 `main` 凍結 LoRA 萃取）：`artifacts/dl_extensions/student_main/joint_{11,23,37}_LLMRouterBench.npz` 與 `joint_{11,23,37}_xRouteBench.npz`
- 若需將 v1 與 v2 做同場對照（生成 `v1_vs_v2_comparison.csv`），直接讀取 `reports/dl_extensions/` 已輸出的 CSV（並可選擇性重用 `artifacts/dl_extensions/evaluation_*.joblib` 中的 `CPU-18D` / `EmbedLLM` 選擇紀錄，但**必須對齊 `prompt_ids`、`model_ids` 與 `panels` 完全一致才可重用**，否則重新計算）。
- 全程遵循 `AGENTS.md` 精簡驗證原則：保留核心資料零洩漏斷言、Permutation Invariance 斷言與梯度非零檢查，不寫多餘 SHA256 或重複煙霧測試。

---

## 3. 升級一（P1 + P0）：`PoolAwareVSet`（`src/coldstart/dl_router/v2_encoder.py`）

### 3.1 面板留一法相對統計（Zero-Leakage Within-Panel Relative Stats）
給定當次任意候選池 $M \ge 2$ 個模型在同組 $k$ 題小考的二元評分矩陣 $Y \in \{0, 1\}^{M \times k}$（允許局部缺漏遮罩 `obs_mask`）：
1. **Leave-One-Model-Out 題目通過率**（排除目標模型自己，避免小模型池 $M=2$ 時自我灌水）：
   $$\bar{y}_{-m, i} = \frac{\sum_{m' \ne m} y_{m', i}}{\max(M - 1, 1)}$$
2. **題目池內鑑別度（標準差）**：$s_{\text{pool}, i} = \operatorname{std}_{m'}(y_{m', i})$
3. **模型中心化表現差異**：$u_{m, i} = y_{m, i} - \bar{y}_{-m, i}$
4. **雙重中心化專長殘差（Double-Centered Specialization Residual）**：
   $$r_{m, i} = u_{m, i} - \frac{1}{k}\sum_{j=1}^k u_{m, j}$$
   - **物理意義**：先扣掉這題相對於同池其他模型有多難（$u_{m,i}$），再扣掉模型 $m$ 自己的平均強弱（$r_{m,i}$），**專門把「誰擅長哪種特定題目」的訊號從「總分強弱」裡乾淨抽離出來**，直接治癒 94% 流量集中到單一冠軍模型的問題！
   - **適用範圍**：完全只使用當次面板 $M \times k$ 的觀察答案，不依賴任何外部歷史模型，因此在 `main`、`study`、`release_112`（112 模型）、`LLMRouterBench`（20 模型）、`xRouteBench`（15 模型）、`Add-One`（$M=2$）皆**零洩漏通用**。

### 3.2 網路架構詳細設計
1. **`ProbeTokenizerV2`**：
   - 輸入特徵對每個 `(m, i)` 串接：
     - `norm(x_i)`：$D_x$ 維（`v2_mpnet` 為 `768` 維；`v2_lora` 為 `800` 維 = `concat(pooled_768, skills_32)`，其中每個 block 各自以訓練集統計標準化後串接）
     - `dom_onehot`：$5$ 維（訓練時以 **35% 機率隨機歸零**整組 `dom_onehot`，在 `release_112` 與外部資料集推論時固定傳入 `domain_ids=None` 即全 0）
     - 面板相對作答特徵（7 維）：`[y_{m,i}, 2*y_{m,i}-1, u_{m,i}, r_{m,i}, bar_y_{-m,i}, s_pool_i, log(k/200)]`
   - 經 `Linear(in_dim, 192) -> LayerNorm(192) -> GELU -> Dropout(0.1) -> Linear(192, 192)`（**無 Positional Encoding**）。
2. **`GatedDeepSetsPooling`（置換不變聚合）**：
   - 取消會過擬合的 2 層探題 Transformer，改用注意力加權池化＋均值/最大池化：
     - 權重門：`attn_w = softmax(Linear(192->64->1)(h_probes), dim=probes)`（支援 `pad_mask`）
     - 聚合：`concat([sum(attn_w * h_probes), mean(h_probes), max(h_probes)])`（$576$ 維）$\to$ `Linear(576, 192) -> LayerNorm -> GELU`。
3. **`CrossModelBlock`（1 層跨模型自注意力，無位置編碼）**：
   - 將該候選池內 $M$ 個模型的表徵向量 $H_{\text{pool}} \in \mathbb{R}^{B_{\text{ep}} \times M \times 192}$ 送入：
     - 1 層 Pre-Norm `nn.TransformerEncoderLayer(d_model=192, nhead=4, dim_feedforward=384, dropout=0.15, activation="gelu", batch_first=True, norm_first=True)`，加殘差連接：`H_ctx = H_pool + cross_block(H_pool)`。
   - **斷言檢查**：`seed=11` 初始化後測試兩項不變性：(a) 探題順序反轉後輸出完全一致（`atol=1e-4`）；(b) 候選模型列順序反轉後輸出隨列同步對調且逐值一致（`atol=1e-4`）。
4. **分解式後驗輸出頭（Decomposed Posterior Head）**：
   - 將 `[H_ctx, log(k/200), smoothed_logit_acc_m]` 送入兩層殘差 MLP（192 維），其中 `smoothed_logit_acc_m = logit((sum_i y_{m,i} + 1.0) / (k + 2.0))`。輸出：
     - **整體實力基底** $g_m = \text{smoothed\_logit\_acc}_m + \Delta g_\theta(H_{\text{ctx}, m}) \in \mathbb{R}$
     - **領域殘差錨點** $a_m \in \mathbb{R}^5$（僅在設定 `use_domain_anchor=True` 即同為 5 任務時加入；跨領域 `release_112` / 外部基準設為 0 避免錯誤偏置）
     - **專長能力後驗均值** $\mu_m \in \mathbb{R}^{32}$，並對當前候選池做**池內中心化**：$\tilde{\mu}_m = \mu_m - \frac{1}{M}\sum_{m'=1}^M \mu_{m'}$（強制 $\tilde{\mu}_m$ 只代表相對專長！）
     - **專長對數變異數** $\log \sigma_m^2 \in \mathbb{R}^{32}$，`.clamp(-5.0, 1.5)`。
5. **單位向量 `QuestionHeadV2`（修正圖三不確定度反指標的關鍵！）**：
   - `raw_q = skill_mlp(norm(x_q))`
   - **強制 L2 單位歸一化**：`q(x) = F.normalize(raw_q, p=2, dim=-1)`，確保 $\|q(x)\|_2 = 1$，徹底消除題目向量長度對 `std` 的干擾！
   - 配備可學習正尺度參數 `s_0 = exp(log_scale)`（初始 `log(3.0)`，允許有效放大專長互動與標準差動態範圍）、題目難度 $b(x)$、領域 logits $\hat{p}_{\text{dom}}(x)$。

### 3.3 解析預測分布、保守分數與校準風險指標
對每個候選模型 $m$ 與新題 $x_q$：
$$\hat{m}_{m,q} = g_m + \mathbb{I}[\text{5-task}] \cdot a_m^\top \operatorname{softmax}(\hat{p}_{\text{dom}}(x_q)) + s_0 \cdot \tilde{\mu}_m^\top q(x_q)$$
$$\hat{s}_{m,q} = s_0 \cdot \sqrt{\sum_{j=1}^{32} \sigma_{m,j}^2 \, q_j(x_q)^2 + 10^{-6}}$$
- **路由打分（LCB）**：$\text{RouteScore}_{m,q}(\beta) = \hat{m}_{m,q} - \beta \cdot \hat{s}_{m,q}$，掃描 $\beta \in \{0.0, 0.25, 0.5, 1.0, 2.0, 4.0\}$（於 `val_models × development` 嚴格挑選）。
- **兩種正規 Bayesian 風險指標**（用於 `fig3` Panel C 與 `BudgetAwareGateMLP`）：
  1. **決策翻轉風險 $u_{\text{flip}}(q)$**：令單題預測前兩名為 $m_1, m_2$（$\hat{m}_{1,q} \ge \hat{m}_{2,q}$），根據高斯後驗差異 $\Delta \sim \mathcal{N}(\hat{m}_{1,q}-\hat{m}_{2,q},\ \hat{s}_{1,q}^2 + \hat{s}_{2,q}^2)$，計算「第一名其實輸給第二名」的後驗機率：
     $$u_{\text{flip}}(q) = \Phi\!\left(-\frac{\hat{m}_{1,q} - \hat{m}_{2,q}}{\sqrt{\hat{s}_{1,q}^2 + \hat{s}_{2,q}^2 + 10^{-6}}}\right) \in (0, 0.5]$$
  2. **MacKay 貝氏預測熵 $H_{\text{bayes}}(q)$**：將難度加回後經 probit 尺度縮減得邊際答對機率 $p_{\text{bayes}}(q) = \sigma\!\left(\frac{\hat{m}_{1,q} + b(x_q)}{\sqrt{1 + \frac{\pi}{8}\hat{s}_{1,q}^2}}\right)$，再算二元熵 $H(p_{\text{bayes}}(q))$。
  - **額外驗證指標（Selective Routing Accuracy）**：在 $k=20$ 與 $k=60$ 時，依 $u_{\text{flip}}(q)$ 由小到大將測試題分成三等份（低風險／中風險／高風險）以及畫出 **Coverage–Accuracy 選擇性路由曲線**，檢驗低風險分位是否單調對應較低的「次優決策遺憾率 / 錯選率」。

### 3.4 MC-8 Variational Predictive NLL 訓練（`scripts/dl_experiments_v2/train_v2_encoder.py`）
- **訓練配置**：
  - 總步數 `4,500 steps`，`AdamW(lr=5e-4, weight_decay=1e-2)` + CosineAnnealingLR。
  - 每步採樣可變候選池大小 $M_{\text{ep}} \sim \{8, 13, 24, 36\}$（50% 均勻、50% 偏向強模型池，確保大小池與競爭池都看過），可變探題數 $k \sim \{15, 20, 40, 60, 100, 120, 200\}$，另取不相交 $Q = 256$ 驗證題（僅取與 $k$ 不重疊且來自訓練題庫）。
- **MC-8 預測分布損失（逼模型校準 $\sigma$）**：
  - 對該步候選池抽樣 $S = 8$ 組潛向量 $z_m^{(s)} = \tilde{\mu}_m + \sigma_m \odot \epsilon^{(s)}$（同時使用局部重參數化技巧直接抽樣 $\hat{m}_{m,q} + \hat{s}_{m,q} \cdot \epsilon^{(s)}$ 可將 $S=8$ 前向計算加速數倍且梯度方差更低！），計算邊際預測機率：
    $$\bar{p}_{m,q} = \frac{1}{8} \sum_{s=1}^{8} \sigma\!\left(\hat{m}_{m,q} + b(x_q) + \hat{s}_{m,q}\cdot \epsilon_{m,q}^{(s)}\right)$$
    $$\mathcal{L}_{\text{MC-NLL}} = \text{BCELoss}(\bar{p}_{m,q},\ y_{m,q})$$
  - **Listwise Softmax Routing Loss**（$\lambda_{\text{list}} = 0.35$）：僅對候選模型間存在勝負分歧的題目計算，目標分布 $t_{m,q} = y_{m,q} / \sum_{m'} y_{m',q}$，計算 $-\sum_m t_{m,q} \log \operatorname{softmax}_m(\hat{m}_{:,q})$（這比無限制強度的 PairRank 更不易過度集中到單一冠軍模型！）。
  - **總損失**：
    $$\mathcal{L}_{\text{V2}} = \mathcal{L}_{\text{MC-NLL}} + 0.35\,\mathcal{L}_{\text{list}} + \lambda_{\text{KL}}(t) D_{\text{KL}}\big(\mathcal{N}(\tilde{\mu}_m, \sigma_m^2)\,\|\,\mathcal{N}(0, I)\big) + 0.1\,\mathcal{L}_{\text{dom\_CE}}$$
    其中 $\lambda_{\text{KL}}(t)$ 前 30% 步線性由 $0 \to 0.002$。
- **訓練版本清單**（Seeds `11, 23, 37`）：
  - `main` 軌道：`v2_mpnet`（768D）、`v2_lora`（800D `pooled+skills`）、`v2_no_cross`（移除 `CrossModelBlock` 作消融對照）、`v2_no_mc`（$S=1$ 單抽樣作消融對照）。
  - `study` 軌道（嚴格僅用 4,376 乾淨題）：`v2_mpnet`、`v2_lora`。
  - `release` 軌道（嚴格排除 `release_held`）：`v2_mpnet`、`v2_lora`。

---

## 4. 升級二（P0）：`BudgetAwareGateMLP` 全預算融合閘門（`src/coldstart/dl_router/v2_gate.py` & `scripts/dl_experiments_v2/train_v2_gate.py`）

### 4.1 設計目標
徹底修復 v1 的 `ConfidenceGateMLP`，讓融合路由器在 **全預算範圍（$k=20..200$）與不同池規模（$M=2..112$）** 都能自動切換策略：少題時高權重信賴 Meta-Trained DL、多題時動態結合 CPU-18D 專長與 DL 語意殘差。

### 4.2 領域無關門控特徵（13 維，適用 5 / 10 / 外部任務）
對候選池大小 $M$、探題數 $k$ 與每題預測分數向量 $S_{\text{CPU}}, S_{\text{DL}} \in \mathbb{R}^M$（分別先做題內 z-score 得 $\tilde{S}_{\text{CPU}}, \tilde{S}_{\text{DL}}$）：
1. 預算特徵：`log(k / 200)`、`k / 200`（2 維）
2. 模型池規模特徵：`log(M / 20)`（1 維）
3. `CPU-18D` 信心特徵：`cpu_margin`（$\tilde{S}_{\text{CPU}}^{(1)} - \tilde{S}_{\text{CPU}}^{(2)}$）、`cpu_entropy`（$\operatorname{softmax}(\tilde{S}_{\text{CPU}})$ 之正規化熵 $\div \log M$）、`log1p(std_raw(S_CPU))`（3 維）
4. `DL` 信心特徵：`dl_margin`、`dl_entropy`（正規化熵 $\div \log M$）、`log1p(std_raw(S_DL))`（3 維）
5. 跨模型不確定度與共識特徵：`vset_top1_std`（DL 第一名之 $\hat{s}_{1,q}$）、`vset_flip_prob`（$u_{\text{flip}}(q)$）、`top1_agree`（$\mathbb{I}[\arg\max S_{\text{CPU}} == \arg\max S_{\text{DL}}]$）、`dom_entropy`（$\hat{p}_{\text{dom}}$ 之正規化熵，僅在 `use_domain_anchor` 否則填 1.0）（4 維）

### 4.3 網路與零洩漏多預算訓練
- **架構**：`Linear(13, 48) -> LayerNorm(48) -> GELU -> Dropout(0.1) -> Linear(48, 24) -> GELU -> Linear(24, 1) -> Sigmoid`，輸出凸組合權重 $w_q \in (0, 1)$：
  $$S_{\text{Hybrid}}(x_q) = (1 - w_q)\,\tilde{S}_{\text{CPU}}(x_q) + w_q\,\tilde{S}_{\text{DL}}(x_q)$$
- **訓練資料來源（絕不碰任何 Test 標籤）**：
  - 在 `k ∈ {20, 40, 60, 100, 120, 200}` 六個預算上，收集：
    1. 13 個 `val_models` 的完整池（$M=13$）及 4 組隨機子池（$M=6$）在 `development`（3,372 題）上的 `CPU-18D` 與 `PoolAwareVSet+LoRA` 預測分數矩陣；
    2. 3 組從 62 個 `train_models` 抽取的較大子池（$M=30$，使用 `training` 內與 `development` 不相交的探題）在 `development` 上的分數矩陣（讓 Gate 看見 $M=30$ 時 `CPU-18D` 隨 $k$ 增加的真實強度變化！）。
  - **早停與挑選準則**：**嚴格只看 13 個 `val_models`（$M=13$）在 6 個預算上平均的 Validation `0.65 * macro + 0.35 * micro`** 來挑選最佳 Gate checkpoint。
  - 另同時保留對照組 **`CPU-18D + per-budget alpha`**（在驗證集上針對每個 $k$ 單獨挑一個最佳固定混合權重 $w_k \in \{0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0\}$），用來驗證學習式 `BudgetAwareGateMLP` 相比固定超參的逐題增益。
  - **損失函數**：Listwise Softmax Routing Cross-Entropy（與 `VSet` 相同之多勝者正規化目標，溫度 $\tau = 0.5$，600 steps，`AdamW(lr=1e-3, weight_decay=1e-2)`）。

---

## 5. 升級三（P2）：`DQNProbingAgent v2`（`src/coldstart/dl_router/v2_rl_prober.py` & `scripts/dl_experiments_v2/train_v2_rl.py`）

### 5.1 修正 v1 `add_one` 停考失靈的兩大關鍵改動
1. **接上校準後的 `PoolAwareVSet v2` 作為觀察環境**：
   - 使用 `v2_mpnet`（保證與 v1 RL 速度與輸入公平可比；同時報告與 `Balanced Random`、`EVPI`、`Fixed-200` 在相同環境下的公平對比）。
   - State 維度擴大為 `43` 維：在原本 41 維基礎上，加入兩個來自 v2 校準風險的關鍵訊號：**`mean(u_flip)` 與 `max(u_flip)`**（參考題庫上目前選中冠軍可能被第二名翻盤的平均與最大機率），讓 DQN 真正看得到「什麼時候夠穩可以按 `STOP`」！
2. **平滑 Shaping 獎勵 ＋ 有效成本尺度**：
   - **平滑參考題庫期望準確率（降噪 3 倍以上）**：
     $$\tilde{A}_t = \frac{1}{|R|}\sum_{q \in R} \sum_{m=1}^{M} \operatorname{softmax}\!\left(\frac{\text{score}_{:,q}}{0.25}\right)_m y_{m,q}$$
   - **每步出題動作 ($a < 15$) 獎勵**：`r_step = -cost + 0.25 * (tilde_A_t - tilde_A_{t-1})`（縮小 shaping 權重並去除 hard argmax 跳動，讓 `-cost` 真正能主導省題權衡）。
   - **停考或滿預算終端獎勵**：`query_acc_final - query_acc_warmup`。
   - **成本掃描檔位**：`costs = [0.001, 0.004, 0.012, 0.03]`（4 個清楚分開的省題檔位，目標在 `add_one` 與 `pool` 都畫出從 ~40 題到 ~185 題的平滑效率曲線，而不是全擠在 200 題！）。

### 5.2 訓練與完整評測設定
- 訓練回合：`2,000 episodes`（`batch=20`, $\epsilon$ 從 `1.0` 線性降至 `0.05` 於 1,600 步）。
- `pool` 模式測試於 `audited_13` 與 `expanded_37`。
- `add_one` 模式測試於**兩個代表性守門員**（對應專案 `FINAL_REPORT.md` 的 `competitive_onboarding` 設定）：
  1. `q100` 強守門員（`Meta-Llama-3-70B-Instruct`, ID 50）；
  2. `q90` 競爭型守門員（`SUSTech-SUS-Chat-34B`, ID 83）。
- 額外記錄 **`rl_bucket_usage_v2.csv`**：統計 DQN 在 15 個「領域 × 難度（Easy/Medium/Hard）」題桶上的實際挑題比例，解析 RL 是否學會先挑高鑑別度的 Medium/Hard 題桶。

---

## 6. 統一腳本執行順序與產出規格

### 6.1 執行順序（全部使用 `.\tmp\routing-text-env\Scripts\python.exe`）
1. `python scripts/dl_experiments_v2/train_v2_encoder.py --seeds 11 23 37 --device cuda`
   - 訓練 `PoolAwareVSet`（`main`：`v2_mpnet`, `v2_lora`, `v2_no_cross`, `v2_no_mc`；`study`：`v2_mpnet`, `v2_lora`；`release`：`v2_mpnet`, `v2_lora`）。
2. `python scripts/dl_experiments_v2/train_v2_gate.py --seeds 11 23 37 --device cuda`
   - 在驗證集跨全預算 $k \in \{20..200\}$ 收集 `CPU-18D` 與 `v2_lora` 分數，訓練 `BudgetAwareGateMLP` 並選出 `per_budget_alpha`。
3. `python scripts/dl_experiments_v2/train_v2_rl.py --seeds 11 23 37 --costs 0.001 0.004 0.012 0.03 --device cuda`
   - 訓練 `pool` 與 `add_one` 兩種模式的 `DQNProbingAgent v2`。
4. `python scripts/dl_experiments_v2/evaluate_v2.py --device cuda`
   - 產出全戰場評估數據、統計區間、v1 vs v2 直接對照表與 `DL_EXTENSIONS_V2_REPORT.md`。
5. `python scripts/dl_experiments_v2/plot_v2_figures.py`
   - 產出 4 張 300 DPI 升級版海報圖表。

### 6.2 `reports/dl_extensions_v2/` 必產出檔案清單
- **CSV 表格**：
  1. `summary_table_v2.csv`（涵蓋 `audited_13`, `expanded_37`, `15-panel study`, `release_112`, `LLMRouterBench`, `xRouteBench`）
  2. `paired_comparisons_v2.csv`（`v2` 對比 `CPU-18D`、`EmbedLLM-k`、`EmbedLLM-known` 與 `v1` 之 95% Bootstrap CI、勝場、救回/換錯）
  3. `budget_curve_v2.csv`（$k \in \{20, 40, 60, 100, 120, 200\}$）
  4. `ablation_table_v2.csv`（`v1 SetTransformer` → `v1 DeepSets` → `v2 no_cross` → `v2_mpnet (PoolAware+CrossModel+MC8)` → `v2_lora (800D)` → `per-budget alpha` → `BudgetAwareGateMLP`）
  5. `uncertainty_calibration_v2.csv`（依 $u_{\text{flip}}$ 與 $H_{\text{bayes}}$ 分 3 等份風險組的實際失誤率 + Wilson 95% CI + 隨 $k$ 變化的後驗 $\bar{\sigma}(k)$ 與 Coverage–Accuracy 選擇性路由曲線）
  6. `gate_weights_by_budget.csv`（記錄 `BudgetAwareGateMLP` 在測試集上對每個 $k \in \{20..200\}$ 輸出的平均閘門權重 $\bar{w}(k)$ 與 25%/75% 分位數）
  7. `rl_probing_summary_v2.csv` & `rl_bucket_usage_v2.csv`（包含 `pool` 及 `add_one` 的 `q100`/`q90` 兩個守門員）
  8. `latency_vram_v2.csv`（`PoolAwareVSet`、800D `v2_lora` 與 `BudgetAwareGate` 實測延遲與峰值 VRAM）
  9. **`v1_vs_v2_comparison.csv`**：逐項並排列出 v1 與 v2 在核心指標上的變化幅度（如：$k=40..120$ Hybrid 增益、`expanded_37` $k=200$ Standalone 準確率與 `top_share`、`release_112` Standalone/Hybrid 增益、不確定度風險單調性、RL `add_one` 提早停考比例）。
- **分析報告**：`DL_EXTENSIONS_V2_REPORT.md`（繁體中文、格式清晰、實事求是彙整 v1→v2 進步與仍存在的極限）。
- **海報圖片（300 DPI PNG）**：
  1. `fig1_budget_curve_v2.png`：`audited_13` 與 `expanded_37` 的學習曲線，加上一個小插圖（inset）顯示學到的閘門權重 $\bar{w}(k)$ 如何隨探題數 $k$ 平滑下降（直觀解釋「少題靠 DL、多題強強聯手」）。
  2. `fig2_accuracy_latency_pareto_v2.png`：Accuracy vs. Log-Latency Pareto 前緣圖（同時標出 `CPU-18D`、v1/v2 `Standalone DL`、`BudgetAware Hybrid` 與 `Heavy Nominal Ensemble`）。
  3. `fig3_uncertainty_and_ablation_v2.png`：三欄組合圖——(A) 從 v1 到 v2 逐項元件的消融增益條形圖；(B) 後驗不確定度 $\bar{\sigma}(k)$ 隨 $k$ 收斂曲線與 $\beta$ 敏感度；(C) 校準後之貝氏翻轉風險分組失誤率（單調上升）與選擇性路由曲線。
  4. `fig4_rl_probing_efficiency_v2.png`：三欄組合圖——(A/B) `audited_13` 與 `expanded_37` 在 4 個成本下的省題–準確率前緣（對比 Random / EVPI / Fixed-200）；(C) `add_one` 停考題數 CDF 分布（展示不同成本下的真實提早停考曲線）。

---

## 7. 防踩雷與誠實檢核守則

1. **防洩漏**：`evaluate_v2.py` 之前任何腳本嚴禁讀入測試題標籤；`BudgetAwareGateMLP` 只能以 13 `val_models × development` 挑 checkpoint；`PoolAwareVSet` 必須在訓練前執行探題置換不變性與候選模型置換不變性斷言。
2. **數值穩定度**：在 `panel_relative_stats` 中，當 $M = 2$（如 `add_one` 模式）時，分母 $M - 1 = 1$ 要正確處理；若某組探題有極端全對或全錯，$s_{\text{pool}, i}$ 可能為 0，不得產生 NaN/Inf。
3. **跨領域嚴格關閉 5-Task Anchor**：`use_domain_anchor` 僅在原生 5 任務評估（`audited_13`、`expanded_37`、`study`）開啟；在 `release_112`（10 任務）、`LLMRouterBench`（3 任務）、`xRouteBench`（外部任務）必須自動設 `domain_ids=None` 且關閉 `anchor @ dom`，避免把 5 任務偏差硬套到 10 任務。
4. **控制總耗時**：重用 v1 已訓練好並快取的 LoRA 特徵，v2 三支訓練＋完整評測＋畫圖合計應在 **20–30 分鐘**內於 RTX 5070 Ti 跑完。
5. **誠實呈現結果**：若某項改動（例如 `release_112` 或 `audited_13` 滿預算）增益幅度有限或與 `CPU-18D` 在區間內打平，必須於 `DL_EXTENSIONS_V2_REPORT.md` 與 `v1_vs_v2_comparison.csv` 如實呈現並剖析原因，不可修飾或挑選測試集超參。
