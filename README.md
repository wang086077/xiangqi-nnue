# xiangqi-nnue

中国象棋 NNUE 引擎：C++ 搜索引擎 + HalfKAv2 NNUE 评估，训练数据由引擎自博弈生成，在 Kaggle 上训练。

## 当前冠军：v43

- 架构：XQNNUE04，HalfKAv2 7020 特征 × H512 × 4 桶（`engine/xiangqi_ai_v39.cpp`，零改动复用）
- 数据：Gen-5 自博弈 13,579,990 局面（softNodes=8000，avgDepth≈8.15，v42 权重自博弈）+ Gen-4 1,451,515 局面，共 15,031,505
- 训练：16 epoch，Top-5 SWA，val_mse 0.005303，量化 MAE 8.41cp，TestNNUE 780/780 PASS，4 线程 NPS 3.81M
- 战绩（60 开局 120 局 @ 50ms/步，referee.py 独立复核）：
  - vs v42（同架构，旧数据）：60W-53D-7L，**Elo +164.8 ±45.1**
  - vs v39（H384）：57W-52D-11L，**Elo +140.4 ±45.9**

## 版本演进

| 版本 | 架构 | 数据 | 结果 |
|---|---|---|---|
| v34 | HalfKP 9720×256 | 164 万 | vs HCE +164.8 |
| v35 | H512×B8 | 164 万 | 过拟合，−26.1 vs v34 |
| v35b4 | H256 B4 | 346 万 | +91.8 vs v34 |
| v36 | H384 B4 | 565 万 | +351.7 vs v35b4 |
| v37 | King-Bucket 6480×384 B4 | 565 万 | +82.6 vs v36 |
| v38 | 同 v37 | +Gen-4 145 万 | +46.6 vs v37 |
| v39 | HalfKAv2 7020×384 B4 | 547 万 | +14.5 vs v38 |
| v40 | 深头 512→16→32 | 547 万 | −55.5 vs v39（速度拖累） |
| v41 | Pairwise 深头 | 547 万 | −76.5 vs v39 |
| v42 | 7020×512 B4 | 547 万 | +14.5 vs v39 |
| **v43** | 7020×512 B4 | **Gen-5+Gen-4 1503 万** | **+164.8 vs v42，冠军** |
| v44 | 7020×768 B8 + PSQT | 1503 万 | −43.7 vs v43（NPS 2.95M，慢 23%） |
| v45 | 7020×512 B8 + PSQT | 1503 万 | −17.4 vs v43（CI 含 0，NPS 3.67M） |

结论：50ms 快棋下评估精度增益抵不过速度损失——v44/v45 的 val_mse 不输 v43，但深度少了。数据代际（Gen-5）才是最大的增益来源。

## 目录

- `engine/` — 引擎源码（v39 为冠军 v43 对应引擎，v44/v45 为 PSQT 实验线）
- `notebooks/` — Kaggle 训练与评测 notebook（v43 / v44 v2 / v45）
- `referee.py` — 独立裁判：重放对局记录、核验合法性与 Elo

## 说明

- 权重文件（.nnue）与训练数据（.xqd）为二进制大文件，不在本仓库内。
- 冠军赛命令：`--baseline nnue-fair 60 50 2 <logPath> <nnueA> <nnueB>`（注意 logPath 在两个权重之前）。
- 桶划分：`clamp((totalPieces-2)/4, 0, B-1)`。
