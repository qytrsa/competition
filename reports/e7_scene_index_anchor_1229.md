# E7 合成场景索引修正（swap_class_id）与 CLIP 512/224 零样本锚点

2026-12-29 · 成员甲

旧 `scenes_val_index.json` 的 96 条记录都没有 `swap_class_id`，同款替换图里贴入的是哪个实例无从得知，只能整体当负样本（乙 12-16 复核时指出）。本次用修正后的 `data/synth_scenes.py` 从原始 SOP + COCO val2017 重新生成索引，并在新标签上重跑 E3 管线和两条 CLIP 零样本锚点。全部为本地合成集联调，**不是官方成绩**；官方样例截至 12-29 仍无可用链接。

## 1. 索引重生成与核对

命令（与 `data/README.md` 一致）：

~~~sh
python data/synth_scenes.py --n-scenes-per-instance 3 --n-instances-per-super 6 --seed 0
~~~

- 产出 96 条记录、32 个 query 实例、gallery 288 张（96 positive + 96 empty + 96 swap）；`skipped_fg=44`、`skipped_io=0`，与历史生成一致。
- `swap_class_id` 覆盖 96/96；自替换 0；指向本批之外实例 0。
- 与旧索引逐条比对：id 集合一致，**字段差异仅新增 `swap_class_id` 一项**（JSON diff 为 +96 行）；`super_class_id`、`query_class_id`、四张图路径、`object_area_frac`、`source_bg` 全部不变。
- 图像核对：384 张重新生成后 376 张与 HEAD 逐字节一致；8 张只有 JPEG 编码舍入差异（本机 Pillow 9.5.0 vs 原运行 Pillow 13；平均绝对像素差 ≤ 0.64/255、单像素最大 32、尺寸一致），随机流与语义未变。为保持与仓库已提交素材完全一致，这 8 张用 `git checkout` 还原，不进入本次提交。
- 新口径正例数：每 query 最少 3 / 中位 6 / 最多 9，均值 6.00。旧口径每条 query 只有 3 个正例（本实例的 3 张 positive）；新口径把其他记录 swap 图里贴入本实例的图补回正例（同一件 SOP 物体，换了场景）。

## 2. 新标签下的 E3 复核（`eval/recall.py` / `eval/recall_swapaware.py`）

| 集合与模式 | R@1 | R@5 | R@10 | mAP | 说明 |
|---|---:|---:|---:|---:|---|
| 场景 random | 0.0032 | 0.0158 | 0.0338 | 0.0365 | 期望 ≈ 0.0035/0.0174/0.0347，波动正常 |
| 场景 oracle | 0.1766 | 0.8389 | 1.0000 | 1.0000 | 与解析期望 `mean(min(K,\|P_q\|)/\|P_q\|)` 逐项吻合 |
| 场景 pixel | 0.0349 | 0.0595 | 0.0782 | 0.0766 | 8×8 均值 RGB 基线 |

- `recall_swapaware.py --check`：`label_mode=swap_aware`，swap_class_id 覆盖 96/96、自替换 0、非本批实例 0。
- `test_swap_labeling.py` 11/11 PASS；`test_stage0.py` 6 tests OK。
- 与旧口径对比：oracle R@1 由 0.3333 变为 0.1766（旧口径正例只有 3 个，上限 1/3；正确标注后正例中位数为 6，理论上限随之下降）；pixel mAP 0.1028 → 0.0766。旧口径数值仅作历史记录，不再用于选模。

## 3. CLIP 零样本锚点（新标签 × 11 组 α）

口径同赛题页 §4.5：图像外部 512×512 float32 ÷255、不做 mean/std；文本 CLIP tokenizer 补齐 77 int32；类名取 SOP 路径前缀大类名；`q = α·v̂ + (1−α)·t̂`。`--clip-normalize` 关闭。两组均在本地 CPU 同环境运行（Windows，Python 3.12.5，torch 2.4.1+cpu，transformers 4.52.4，Pillow 9.5.0；权重 `openai/clip-vit-base-patch32`，hf-mirror 快照 `3d74acf9…`，因 torch<2.6 需把 `pytorch_model.bin` 转为 safetensors 读取），与 `requirements.lock` 的版本不同，绝对数值可能有轻微浮点差异，但两条锚点同环境可比。

| α | 512 原生 R@1 | R@5 | R@10 | mAP | 内部缩 224 R@1 | R@5 | R@10 | mAP |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.0000 | 0.0199 | 0.0618 | 0.0485 | 0.0171 | 0.0757 | 0.1515 | 0.0995 |
| 0.1 | 0.0089 | 0.0530 | 0.0935 | 0.0711 | 0.0250 | 0.1219 | 0.1767 | 0.1276 |
| 0.2 | 0.0410 | 0.1136 | 0.1456 | 0.1153 | 0.0483 | 0.1474 | 0.2154 | 0.1636 |
| 0.3 | 0.0522 | 0.1294 | 0.1947 | 0.1387 | 0.0730 | 0.1647 | 0.2385 | 0.1846 |
| 0.4 | 0.0770 | 0.1475 | 0.2008 | 0.1650 | 0.0773 | 0.1768 | 0.2457 | 0.1874 |
| 0.5 | 0.0854 | 0.1554 | 0.2132 | 0.1758 | 0.0880 | 0.1824 | 0.2316 | 0.1926 |
| 0.6 | 0.0893 | 0.1685 | 0.2159 | 0.1807 | 0.0998 | 0.1834 | 0.2316 | 0.1967 |
| 0.7 | 0.0877 | 0.1666 | 0.2146 | 0.1807 | 0.1052 | 0.1831 | 0.2323 | 0.1989 |
| 0.8 | 0.0924 | 0.1666 | 0.2123 | 0.1831 | 0.1104 | 0.1874 | 0.2304 | **0.2025** |
| 0.9 | 0.0903 | 0.1656 | 0.2123 | 0.1823 | 0.1125 | 0.1888 | 0.2274 | 0.2022 |
| 1.0 | 0.0905 | 0.1627 | 0.2110 | **0.1833** | 0.1146 | 0.1892 | 0.2238 | 0.2017 |

| 口径 | 最佳 α（按 mAP） | R@1 | R@5 | R@10 | mAP | α=0.5 mAP |
|---|---:|---:|---:|---:|---:|---:|
| 512 原生 | 1.0 | 0.0905 | 0.1627 | 0.2110 | 0.1833 | 0.1758 |
| 内部缩 224 | 0.8 | 0.1104 | 0.1874 | 0.2304 | 0.2025 | 0.1926 |

运行目录：本机 `runs/e01_clip512_synth_1229/`、`runs/e01_clip224_synth_1229/`（`alpha_sweep.json`、`features.npz`，按仓库规范不入库）。

## 4. 结论与对 E4 的输入

1. **零样本 CLIP 在这套同构难负场景集上远低于可用水平**：最佳 mAP 仅 0.1833（512 原生）/ 0.2025（内部 224），只比 pixel 基线 0.0766 高约 1.4–1.6 倍，R@10 约 0.21–0.23。这量化说明只靠零样本语义对齐无法区分同款替换/同场景挖空，E4→E6 的实例级训练是必需的。
2. **内部缩 224 整体优于原生 512**：最佳 mAP +1.9 个百分点（0.2025 vs 0.1833），α=0.5 处 +1.7（0.1926 vs 0.1758）；方向与旧标签上乙的观察一致（旧标签 α=0.5：0.2658 vs 0.2452，+2.1）。一个可能解释是 CLIP 预训练分辨率为 224，图文对齐更匹配——α=0 纯文本对图嵌入的 mAP 为 0.0995（224）vs 0.0485（512）。该差异尚未经官方样例或设备时延确认；内部 224 需要在模型里做 Resize，与 E2 剖析中历史 ONNX 含 Resize、关注回退算子的问题直接相关，E4 编译解析时需同步核对。
3. **最佳 α 偏图像侧（0.8–1.0）**：文本塔只作辅助，E4 筛选应以图像塔为主。
4. **标签修正影响未定**：旧标签上 α=0.5 mAP 为 0.2452（512）/0.2658（224），新标签为 0.1758/0.1926；两套标签正例定义不同，数值不可直接对照。后续 E4/E6 的消融一律以新索引 `swap_aware` 口径为准。

## 5. 复现

~~~sh
# 1) 重生成索引（需先有 data/raw/Stanford_Online_Products 与 data/raw/val2017）
python data/synth_scenes.py --n-scenes-per-instance 3 --n-instances-per-super 6 --seed 0

# 2) 标签与管线校验
python eval/recall_swapaware.py --check
python eval/recall_swapaware.py
python eval/test_swap_labeling.py
python eval/test_stage0.py
python eval/recall.py --set scenes --mode oracle
python eval/recall.py --set scenes --mode pixel

# 3) 两条 CLIP 零样本锚点（需本地 CLIP ViT-B/32 权重，离线可设 HF_HUB_OFFLINE=1）
python eval/clip_zeroshot.py --name e01_clip512_synth_1229
python eval/clip_zeroshot.py --internal-size 224 --name e01_clip224_synth_1229
~~~