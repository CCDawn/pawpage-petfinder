# Exp1：真实数据审计与特征工程消融报告

- 日期：2026-12-21；执行机器：msa2 竞赛区（contest-run，lightgbm 4.7.0，8 核 / 8G / 禁 swap）
- 数据：`/srv/contest/arena/petfinder-ai-fur-good/data/petfinder-adoption-prediction/`（train 14,993 行）
- 产物：`work/artifacts/exp1/audit.json`、`work/artifacts/exp1/ablation.json`、
  `work/artifacts/exp1/variants/*.json`、`work/artifacts/exp1/oof/*.npy`、`work/artifacts/exp1/cache/*`
- 代码：`work/ml/exp/{audit.py, extra_features.py, run_exp1.py}`（源自本地 `petfinder/ml/exp/`）

## 0. 结论摘要

1. **修复 `find_train_csv`**：按表头优先选同时含 `AdoptionSpeed` 与 `RescuerID` 的 `train.csv`，
   跳过 `petfinder-pawpularity-score/train.csv`；候选都缺列时给出逐个候选与缺失列的清晰错误。
2. **审计**：元数据 58,311 个 JSON 与 `PhotoAmt` 逐条完全对齐（0 差异）；sentiment 覆盖
   14,442/14,993（缺 551，3.68%）；metadata 覆盖 14,652/14,993（缺 341，全部是 PhotoAmt=0）。
3. **消融（5 折 StratifiedGroupKFold by RescuerID，seed 42，与基线同一折）**：
   - A base22：QWK mean **0.2799 ± 0.0181**（与已有基线逐折完全一致，复现成功）。
   - **D metadata 是最大增益**：0.3170 ± 0.0227（**+0.0370**），阈值 QWK 0.3595（+0.0448）。
   - **H = C+D+E（不含文本）最佳**：0.3300 ± 0.0149（**+0.0501**），阈值 QWK 0.3760，macro F1 0.2950。
   - **B 文本 TF-IDF+SVD 负增益**：B32 0.2602（-0.0197），B64 0.2552（-0.0247）；在组合中同样拖累
     （H 0.3300 vs F32 0.3238 vs F64 0.3165）。
   - C 单独 -0.0105；E 单独 +0.0026（macro F1 +0.0121、logloss -0.0163、std 最小 0.0131）。
   - G 累积二分类 +0.0051 QWK，但 logloss +0.0349、ECE +0.0124，不如 5 类 softmax。
4. **部署推荐**：**A base22**（22 个规范特征，浏览器 `site/js/features.js` 已可计算，零额外载荷）。
   B 文本方案虽可在 JS 实现（词表+idf+SVD 矩阵），但本轮无收益且需多 MB 载荷与契约扩展，不建议；
   C/D/E/H/F 仅作 Notebook 研究上限，不改站点/导出格式。

## 1. 数据审计（`audit.json`）

### 1.1 基础表（14,993 行，5,595 个 RescuerID，PetID 无重复）

- 类别分布（AdoptionSpeed 0–4）：410 / 3,090 / 4,037 / 3,259 / 4,197 =
  2.73% / 20.61% / 26.93% / 21.74% / 27.99%；无非法标签（未丢行）。
- 缺失：`Name` NaN 1,265（8.44%，无空串；`has_name` 91.56%）；`Description` NaN/空 13（0.09%）。
  其余数值列 0 缺失。
- `Description`（trim 后码点数）：mean 339，p25 117，p50 238，p75 431，p90 716，p95 971，
  p99 1,810，max 6,664；词数 p50 44 / max 1,257；含非 ASCII 的行 4.01%；非空描述中重复行占 8.49%
  （唯一非空描述 14,030 条）。`Name` 长度 p50 6 / max 47。
- 数值列要点：`Age=0` 179（1.19%），无 `Age>360`；`PhotoAmt=0` 341（2.27%），总和 58,311；
  `VideoAmt>0` 574（3.83%）；`Fee=0` 12,663（84.46%）；`Quantity>1` 22.86%；`Breed2=0` 10,762；
  `Color2=0` 4,471；`Color3=0` 10,604；`State` 14 个取值；`Breed1` 176 个取值。
- 标签 CSV：`breed_labels.csv` 307 行、`color_labels.csv` 7 行、`state_labels.csv` 15 行；
  训练表中 Breed/Color/State 代码对标签表覆盖率均为 100%。

### 1.2 RescuerID 分布

- 5,595 个救助者；每人挂牌数 mean 2.68 / median 1 / p75 2 / p90 4 / p99 25.06 / max 459。
- 救助者规模桶：1 条 3,783 人；2–4 条 1,305 人；5–9 条 307 人；10–19 条 115 人；20+ 条 85 人。
- 74.77% 的行来自多挂牌救助者，39.83% 的行来自 ≥10 条挂牌的救助者。

### 1.3 Sentiment JSON（`train_sentiment/<PetID>.json`）

- 文件 14,442 个，均匹配训练 PetID；覆盖 14,442/14,993（**缺 551 = 3.68%**），解析错误 0。
- 语言：en 14,309，zh 95，zh-hant 36，de 2。
- `documentSentiment`：score mean 0.281 / p50 0.3；magnitude mean 2.128 / p50 1.6。
- 每 Pet：句数 p50 4 / mean 5.12；实体数 p50 8 / mean 11.19；`categories` 全部为空（非空 0 条）。
- 实体类型总量：OTHER 90,322；PERSON 39,357；LOCATION 20,939；CONSUMER_GOOD 3,797；
  ORGANIZATION 3,523；EVENT 2,110；WORK_OF_ART 1,513。
- 缺失 sentiment 的 551 行中：12 行 Description 为空、539 行描述非空；缺 sentiment 行描述均长 401，
  有 sentiment 行均长 337。

### 1.4 Metadata JSON（`train_metadata/<PetID>-<idx>.json`）与图片

- 文件 58,311 个（图片 58,311 个），均匹配训练 PetID，解析错误 0。
- 覆盖 14,652/14,993（**缺 341 = 2.27%**，341 行全部 `PhotoAmt=0` 且无图片）；
  **每个 Pet 的 metadata 文件数 == PhotoAmt（14,993/14,993，mean abs diff 0）**。
- `labelAnnotations`：58,299/58,311 张图有标签（12 张无）；标签总数 1,290 个；每图 p50 10 个、
  均分 0.782、最高分均值 0.970；每 Pet 标签分配 p50 14 / mean 14.56。
  高频标签（按图片出现数）：carnivoran 30,836、dog like mammal 30,799、dog breed group 30,544、
  dog breed 30,470、dog 29,716、snout 28,375、cat 27,213、small to medium sized cats 27,037、
  cat like mammal 26,892、whiskers 26,729、kitten 20,762、domestic short haired cat 20,109。
- `dominantColors`：每图颜色数 p50 10（几乎恒为 10）；亮度 mean 0.464 / p50 0.467；饱和度
  mean 0.238 / p50 0.204；颜色熵 mean 2.65 bits / p50 2.72。
- `cropHints`：每图恰好 1 个；confidence mean 0.802（p50 0.8，min 0.3，max 1.0，方差很小）；
  importanceFraction 58,297 个有值（mean 1.0）。

## 2. 实验设置

- 折划分与基线 `artifacts/full` 完全一致：`StratifiedGroupKFold(n_splits=5, shuffle=True,
  random_state=42, groups=RescuerID)`；A 复现基线逐折 QWK = [0.2849, 0.2574, 0.3039, 0.2863,
  0.2671]，best_iteration = [115, 66, 99, 102, 91]。
- LightGBM 参数（与基线相同）：multiclass、num_class=5、metric=multi_logloss、lr=0.03、
  num_leaves=31、min_data_in_leaf=40、feature_fraction=0.9、bagging_fraction=0.8/freq=1、
  lambda_l2=1.0、num_threads=8、seed=42、early stopping 100、max 1500 轮。
- 折内拟合：B 的 `TfidfVectorizer(ngram_range=(1,2), min_df=5, max_features=20000,
  sublinear_tf=True, lowercase=True, dtype=float32)` + `TruncatedSVD(randomized, n_iter=7)`
  每折仅在训练折 fit，验证折只 transform；D 的 top-40 标签词表也仅在训练折按 presence 计数
  （min_count=5）选择，列值取该 Pet 所有图片上的最大标签分（缺失为 0）。
- E 的 Rescuer 聚合**只用规范特征列、不用任何标签**，采用留一法（LOO）排除自身。
  注意：折按 RescuerID 分组，验证折的救助者不会出现在训练折，因此 E 只能在全体训练特征上
  做直推式（transductive）聚合，属于研究信号，不代表对新救助者可部署。
  未做任何目标编码（无标签统计）。
- G：每折 4 个二分类（y>0 / y>1 / y>2 / y>3，binary_logloss，其余参数相同），累积概率做
  单调化（running min，0.88% 的行被修正）后差分得 5 类概率。
- 额外 H（非题目要求，用于拆分 F 的增益来源）：C+D+E、不含文本。

## 3. 消融结果

| 变体 | 特征数 | QWK mean ± std | QWK_oof | 阈值 QWK | macro F1 | logloss | ECE | ΔQWK vs A |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A base22 | 22 | 0.2799 ± 0.0181 | 0.2798 | 0.3147 | 0.2736 | 1.3837 | 0.0071 | — |
| B32 +TFIDF+SVD32 | 54 | 0.2602 ± 0.0234 | 0.2602 | 0.3063 | 0.2660 | 1.3943 | 0.0071 | -0.0197 |
| B64 +TFIDF+SVD64 | 86 | 0.2552 ± 0.0248 | 0.2550 | 0.3000 | 0.2654 | 1.3914 | 0.0099 | -0.0247 |
| C +sentiment | 51 | 0.2694 ± 0.0186 | 0.2694 | 0.3144 | 0.2681 | 1.3880 | 0.0080 | -0.0105 |
| D +metadata | 87 | 0.3170 ± 0.0227 | 0.3170 | 0.3595 | 0.2850 | 1.3695 | 0.0148 | +0.0370 |
| E +rescuer LOO | 49 | 0.2825 ± 0.0131 | 0.2826 | 0.3263 | 0.2857 | 1.3674 | 0.0137 | +0.0026 |
| H C+D+E（额外，无文本） | 143 | **0.3300 ± 0.0149** | 0.3298 | **0.3760** | **0.2950** | **1.3498** | 0.0172 | **+0.0501** |
| F32 B32+C+D+E | 175 | 0.3238 ± 0.0188 | 0.3236 | 0.3710 | 0.2931 | 1.3506 | 0.0189 | +0.0439 |
| F64 B64+C+D+E | 207 | 0.3165 ± 0.0231 | 0.3161 | 0.3679 | 0.2931 | 1.3509 | 0.0207 | +0.0366 |
| G 累积二分类（base22） | 22 | 0.2850 ± 0.0164 | 0.2850 | 0.3176 | 0.2752 | 1.4186 | 0.0196 | +0.0051 |

Bootstrap 95% CI（OOF QWK，200 次）：A [0.2655, 0.2925]；B32 [0.2472, 0.2737]；
D [0.3043, 0.3286]；H [0.3156, 0.3423]；F32 [0.3106, 0.3357]。

### 3.1 各类召回（argmax / 阈值优化后）

| 变体 | recall 0–4（argmax） | recall 0–4（阈值后） |
| --- | --- | --- |
| A | 0.000 / 0.244 / 0.418 / 0.124 / 0.681 | 0.012 / 0.449 / 0.191 / 0.341 / 0.486 |
| D | 0.000 / 0.284 / 0.404 / 0.149 / 0.664 | 0.005 / 0.461 / 0.282 / 0.276 / 0.513 |
| E | 0.002 / 0.247 / 0.389 / 0.167 / 0.705 | 0.005 / 0.416 / 0.280 / 0.327 / 0.460 |
| H | 0.000 / 0.301 / 0.393 / 0.165 / 0.693 | 0.024 / 0.339 / 0.402 / 0.330 / 0.455 |
| F32 | 0.000 / 0.302 / 0.377 / 0.168 / 0.694 | 0.002 / 0.456 / 0.320 / 0.295 / 0.447 |
| G | 0.000 / 0.235 / 0.411 / 0.156 / 0.648 | 0.022 / 0.353 / 0.392 / 0.256 / 0.406 |

### 3.2 解读

- **类别 0 仍是硬伤**：argmax 几乎不预测类 0（A/D/H 均 0 召回），阈值优化能把 QWK 抬 0.035–0.046
  （H 0.3760）并改善类 0/类 3 召回，但站点目前服务 argmax，阈值仅作诊断。
- **D（metadata）是主要增益来源（+0.0370）**：标签语义特征（`meta_label_score_mean`、
  `meta_label_top_score_mean`、top-40 标签 multi-hot）与颜色统计（`meta_color_top_score_mean`、
  `meta_saturation_*`）在重要性前列；metadata 缺失的 341 行正好是 PhotoAmt=0 行，模型可用
  `meta_has_files` 学习。D 的折间 std 0.0227 略高于 A，但 bootstrap CI 与 A 不重叠。
- **B（TF-IDF+SVD）在所有比较中都拖后腿**：B32 -0.0197、B64 -0.0247，logloss 也变差；5 折
  vocab 均顶满 max_features=20000。无监督 SVD 在 12k 训练文档上引入的主要是噪声；组合中
  H（无文本）0.3300 高于 F32 0.3238 与 F64 0.3165，说明去掉文本更好。文本长度/词数信息
  已由 base22 的 `desc_len` / `desc_words` 覆盖。
- **C 单独负增益（-0.0105）**：29 个情感特征与描述长度高度相关，`categories` 列全空；单独加入
  会稀释树的分裂选择（logloss 也变差）。在 H 的 top 重要性里仍能看到
  `sent_entity_salience_max`，但无法与 D/E 的贡献干净分离；本轮不主张部署。
- **E 的 QWK 增益小（+0.0026），但一致改善误差与校准之外的指标**：macro F1 +0.0121、
  logloss -0.0163、阈值 QWK +0.0116，折间 std 最小（0.0131），说明"同一救助者挂牌属性"有稳定
  信号。但它是直推式 LOO 聚合，不能用于新救助者，且不能排除同救助者验证折内部自洽带来的
  乐观偏差（未用标签，风险可控）。
- **G（累积二分类）**：QWK +0.0051、阈值 QWK +0.0029，但 logloss +0.0349、ECE +0.0124
  明显变差；0.88% 的行需单调修正。相对 5 类 softmax 没有足够收益，建议保留多分类。
- **校准**：A 的 ECE 0.0071 最好；加特征后 ECE 升到 0.0148–0.0207（仍属良好），
  提示特征增多后概率略欠校准（未做后处理）。
- 折间 std 约 0.013–0.025；ΔQWK < 0.01 的差异（C/E/G 及文本内差异）应视为噪声级；
  D/H/F32 相对 A 的增益 ≥ 0.037，bootstrap CI 与 A 明显分离。

## 4. 部署视角（浏览器可用性）

| 变体 | 可部署 | 说明 |
| --- | --- | --- |
| A base22 | 是 | `site/js/features.js` 已实现 22 个规范特征；零额外载荷，推荐部署 |
| B32/B64 | 条件可（需扩 schema） | 需在 model.json 导出词表 + idf + SVD components；JS 端需与 sklearn 完全一致的分词/1–2 gram/次线性 tf/L2 归一化，再对非零 token 累加 `tfidf_t * components_[:, t]` 得 32/64 维。实测词表顶满 20,000：idf 80 KB + components 32×20k float32 = 2.56 MB（base64 总载荷约 3.7 MB；JSON 十进制约 6.8 MB），64 维约 7.1 MB base64 / 13.2 MB JSON。本轮 QWK 负增益，不建议 |
| C sentiment | 否 | 依赖预计算的 Google NLP 结果；新表单输入无此元数据，重算需付费外部 API |
| D metadata | 否 | 依赖预计算 Google Vision 标签/裁剪/主色；当前表单无图片像素。若未来支持上传图片，颜色/亮度/饱和度/熵可用 Canvas 近似，但标签 multi-hot 不可 |
| E rescuer | 否 | 需要救助者历史挂牌库；且分组折下验证救助者在训练折不可见，本轮为直推式研究特征 |
| H / F32 / F64 | 否（研究上限） | 含 C/D/E 非部署特征；F 还含负增益文本特征，不如 H |
| G | 特征可（模型格式需变） | 仅用 22 规范特征，但需导出 4 个二分类 booster 并改 `pawpage-gbdt-v1` 契约；+0.005 QWK 不值得 |

**推荐部署特征集：A base22**（22 个规范特征）。全量特征（尤其 H / D）作为 Notebook 里的研究上限
与误差分析，不进入站点。若后续要在浏览器增加文本信号，建议优先尝试低维、可解释且能精确镜像的
有监督/词表计数特征（而非无监督 SVD）；本轮数据表明 TF-IDF+SVD 不划算。

## 5. 复现与产物

```bash
# 全量测试（arena venv，62 条）
sudo contest-run -t 900 -d /srv/contest/arena/petfinder-ai-fur-good -- bash -c '
  cd /srv/contest/arena/petfinder-ai-fur-good/work/ml && python -I -B -m unittest discover -s tests -v
'
# 审计
python work/ml/exp/audit.py --data-dir /srv/contest/arena/petfinder-ai-fur-good/data \
  --out work/artifacts/exp1/audit.json
# 消融（可分离运行，结果按变体落盘后自动合并；--assemble-only 只重建 ablation.json）
python work/ml/exp/run_exp1.py --data-dir /srv/contest/arena/petfinder-ai-fur-good/data \
  --out-dir work/artifacts/exp1 --variants A,B32,B64,C,D,E,H,F32,F64,G
```

- 每个变体的完整指标、逐折 best_iteration/logloss、top 重要性在 `ablation.json["variants"]`；
  `incremental_vs_A` 给出各指标相对 A 的差值；`deployability` 给出可部署结论与载荷估算。
- OOF 概率保存为 `oof/<key>.npy`（float32，行序同 train.csv），便于后续误差分析/融合。
- 缓存：`cache/{sentiment.csv, metadata_numeric.csv, metadata_labels.json, rescuer.csv}`，
  可按需删除重建。
- 已知限制：未做 pHash/图片去重；未做目标编码或文本监督特征；D 的 top-40 标签词表逐折变化
  （列名 `meta_lbl_XX` 映射见 `variants/D_metadata.json` 的 `extra_info.metadata_labels`）；
  仅单 seed 的 5 折，折间 std 与 bootstrap CI 已给出；quick/调参未在本轮展开。
