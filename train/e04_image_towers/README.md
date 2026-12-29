# E4 图像塔实例级训练与评测管线

2026-12-29 · 成员甲 · 为 01/25 正式 E4 预先搭好；代码已本地验证，尚未做正式训练。

本目录把 12-29 零样本预筛（[`reports/e4_tower_prescreen_1229.md`](../../reports/e4_tower_prescreen_1229.md)）的候选接入同一套**实例级对比训练 + swap-aware 合成场景评测**流程：图像塔在 SOP 训练集上微调，文本塔始终冻结，每个 epoch 在 `scenes_val_index.json`（96 query / 288 gallery）上按 α 网格融合图像与类名文本嵌入。结果均来自本地合成场景验证集，**不是官方成绩**；设备时延与编译结果由成员乙回填。

## 候选与可训练范围

预训练权重、预处理口径与 `eval/e4_tower_screening.py` 完全一致（内部 224、各塔标准 mean/std；MobileCLIP2-S2/S0 原生 256 但 224 与 256 预筛差 ≤0.7pp，统一 224）。

| `model_key` | open_clip 模型 / tag | D | 视觉参数 | 零样本预筛最佳 mAP（α） | `proj` 可训练 | `last_block` 可训练 |
|---|---|---:|---:|---:|---:|---:|
| `siglip_b16` | `ViT-B-16-SigLIP` / `webli` | 768 | 92.88M | 0.4240（0.9） | 7.09M | 14.18M |
| `mobileclip2_s2` | `MobileCLIP2-S2` / `dfndr2b` | 512 | 35.82M | 0.3255（0.8） | 0.66M | 4.79M |
| `mobileclip2_s0` | `MobileCLIP2-S0` / `dfndr2b` | 512 | 11.41M | 0.3120（0.9） | 0.52M | 3.18M |
| `vit_b16`（参照） | `ViT-B-16` / `openai` | 512 | 86.19M | 0.3038（0.6） | 0.39M | 7.48M |

冻结策略由 `scripts/towers.py:freeze_groups()` 自动识别三类视觉塔结构，**文本塔始终冻结**：

- `proj`：只训练投影/池化头。SigLIP 无独立线性投影，指 `trunk.attn_pool`（13 个参数张量）；MobileCLIP2 指 `trunk.head.fc`（2 个张量）；CLIP ViT 指 `visual.proj`。
- `last_block`（三份配置默认）：`proj` + 最后一个 block。SigLIP 再加 `trunk.blocks.11` + `trunk.norm`；MobileCLIP2 再加 `trunk.stages.3.blocks[-1]`；CLIP ViT 再加 `transformer.resblocks[-1]` + `ln_post`。
- `full`：视觉塔全量解冻，文本塔仍冻结（作消融用）。

## 训练与评测口径

- **数据**：`data/splits/train_index.csv`（59,551 图 / 11,318 实例，`class_id` 作实例标签；已校验与合成场景集的 query/swap 实例零重叠）。图片根目录 `data/raw/Stanford_Online_Products/`。
- **采样**：`PKBatchSampler`，每 batch 抽 16 个实例 × 最多 4 张图（实例不足 4 张时全部取出、不重复同一张图），每 epoch 约 930 步，5 个 epoch 共 4,650 步。
- **增强**：只用轻量几何 + 光照——`RandomResizedCrop(scale 0.6–1.0, ratio 0.9–1.1)`、水平翻转、`ColorJitter(0.15, 0.15, 0.1, 0.02)`；无旋转/模糊/遮挡。评测/推理固定为直接 resize 到内部尺寸（与预筛 `preprocess_image` 数值一致）。
- **损失**：实例级监督对比损失（SupCon，温度 0.07，排除自身）。
- **优化**：AdamW，`lr_head=1e-4`、`lr_last_block=1e-5`、`weight_decay=0.01`、预热 5% 后余弦衰减、梯度裁剪 1.0、BF16 AMP、冻结 BatchNorm 保持 eval。
- **逐 epoch 评测**：`scenes_val_index.json`（必须 `label_mode == "swap_aware"`）上 `q = α·v̂ + (1−α)·t̂`，α∈{0,0.1,…,1}（11 点），余弦排序，指标走 `eval/recall.py`；文本侧为各塔预训练 tokenizer 的 10 个 SOP 类名，文本塔冻结。评测用 FP32 前向，与训练 AMP 解耦。
- **选模与归档**：按场景验证集最佳 mAP 保存 `best_trainable.pt`，同时保存 `last_trainable.pt`。权重只存可训练参数 + 全部 buffer（BN running stats 等；MobileCLIP2 漏存 buffer 会导致复评指标不一致，已验证修复）。`metrics.json` 同时给出 `best`（顶层 flat 字段）与 `final`（最后 epoch），`alpha_0.5` 对应最佳 epoch 快照。

## 运行（01/25 正式 E4，GPU 机器）

依赖：Python 3.12、PyTorch+CUDA（支持 BF16）、torchvision、`open-clip-torch==4.3.0`、`timm==1.0.32`、NumPy、Pillow。首次运行需联网下载 open_clip 预训练权重/Tokenizer（或提前缓存后设 `HF_HUB_OFFLINE=1`）。

```sh
cd train/e04_image_towers
# 离线自检（默认；--open-clip 还会实例化三候选+ViT-B/16 随机结构检查冻结分组与反向）
python scripts/smoke_test.py --open-clip

# 正式训练（默认输出 run_id: e04_<key>_lastblock_s0；5 epoch）
python scripts/train.py --config configs/siglip_b16.json
python scripts/train.py --config configs/mobileclip2_s2.json
python scripts/train.py --config configs/mobileclip2_s0.json

# 复评（默认 cuda 可用则 cuda，可加 --device cpu；--which best|last）
python scripts/evaluate.py --run e04_siglip_b16_lastblock_s0 --which best
python scripts/evaluate.py --run e04_mobileclip2_s2_lastblock_s0 --which best
python scripts/evaluate.py --run e04_mobileclip2_s0_lastblock_s0 --which best
```

脚本路径均按本文件所在目录/仓库根目录解析，从仓库根目录调用也可（`python train/e04_image_towers/scripts/train.py --config train/e04_image_towers/configs/siglip_b16.json`）。常用覆盖参数：`--run`、`--epochs`、`--batches-per-epoch`、`--num-workers`。`--device cpu --allow-cpu` 仅用于极小数据冒烟，正式训练必须 CUDA。

## 输出

`runs/<run_id>/` 五件套（不入库）：

| 文件 | 内容 |
|---|---|
| `config.json` | 配置快照、模型/预处理 spec、可训练参数名、参数量、数据集统计、best/final 摘要 |
| `metrics.json` | 顶层 flat 字段：`recall_at_1/5/10, map, alpha, alpha_0.5, embed_dim, latency_query_ms(null), latency_gallery_ms(null), latency_sum_ms(null), compile_ok(null), fallback_ops([])`（后五项待乙回填）；另含 best/final 明细与逐 α sweep |
| `train_log.jsonl` | 每 epoch loss、耗时、显存、学习率、场景 mAP/R@10 与 α |
| `profile.json` | 占位，待成员乙写入 AI Hub 编译/剖析时延 |
| `conclusion.txt` | 一行结论 |

权重在 `checkpoints/<run_id>/{best,last}_trainable.pt`。`evaluate.py` 写 `runs/<run_id>/eval_<best|last>.json`，并在同设备复评时与训练 `metrics.json` 核对（容差 2e-4，不一致返回非零）。

## 本地验证记录（2026-12-29，云主机 4 vCPU 无 GPU）

1. `python scripts/smoke_test.py`：全 PASS——真实索引 96q/288g swap-aware、train 59,551 图/11,318 实例且与场景集实例无重叠；评测 transform 与 `e4_tower_screening.preprocess_image` 最大差异 `0.00e+00`；PK 采样可复现且不重复取图；`proj/last_block/full` 冻结策略正确、`train_one_epoch` 只更新可训练参数且冻结 BN 统计不漂移；SupCon 有限；checkpoint 往返与策略不匹配校验通过；oracle `sweep_eval` mAP=1.0000。
2. `python scripts/smoke_test.py --open-clip`：SigLIP-B/16、MobileCLIP2-S2、MobileCLIP2-S0、ViT-B/16 随机结构均通过冻结分组检查（可训练参数量见表）与一次前向+反向。
3. `python scripts/smoke_test.py --scene-eval --scene-model mobileclip2_s0`：预训练 MobileCLIP2-S0 完整跑通 `evaluate_scenes`，best mAP **0.3120 @α=0.9**、R@10 **0.3309**、α=0.5 mAP **0.3032**——与 `reports/e4_tower_prescreen_1229.md` 的零样本锚点完全一致。
4. 极小数据 CPU 端到端：8 张图 / 4 实例（`--device cpu --allow-cpu --epochs 1`，MobileCLIP2-S0 预训练）跑通 `train.py` → 五件套 + checkpoint；`evaluate.py --which best/last --device cpu` 复评与训练 `metrics.json` 最大差异 `0.00e+00`（验证过程中发现并修复了只存可训练参数、漏存 BN buffer 造成的复评不一致）。

## 边界与注意事项

- 预筛报告已提示：96q/288g 合成验证集很小，<1pp 差异不要过分解读；每 epoch 用同一验证集选 best epoch 会让 `best` 略偏乐观，因此同时保留 `final`（最后 epoch），E4 选塔时建议两者都看并注明。
- 本管线只做本地精度筛选，不做 AI Hub 编译/设备时延（由乙对 SigLIP-B/16、MobileCLIP2-S2、S0 回填）；E4 最终判据（Recall@10 提升 ≥10pp 且时延 ≤ 官方样例 1.1×）需结合乙的时延结果。
- 独立测试集尚未引入；`val` 集（`val_index.json`）与合成场景集有 5 个实例重叠，本管线只评合成场景集。
- 若改 `freeze_policy`/`internal_size`/`alpha_grid`，直接复制 config 修改并用新 `--run` 名即可，历史 run 不会被覆盖。