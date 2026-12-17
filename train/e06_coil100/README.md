# E6 · COIL-100 视觉微调对照

2026-12-17 · R1 · 单种子探索

这轮实验比较同一个 CLIP 视觉编码器在三种训练范围下的检索表现。解冻最后一个视觉模块后，验证 mAP 比只训练投影层高 **1.50 个百分点**。下一轮优先检查这个差异在未见过的图库和多个训练种子上能否保持。

> **评测限制**　验证和测试各有 240 张图库图片，其中各有 180 张干扰图的路径也出现在训练清单。查询目标身份与训练身份互斥，但图库有重叠，偏差方向未知。结果仅供复核这次练习，不能外推到比赛，也不能用于判断高通设备性能。

## 结果

| 方案 | 更新范围 | 可训练参数 | 最佳轮次 | 验证 mAP | 测试 mAP | 测试 R@5 |
|---|---|---:|---:|---:|---:|---:|
| A | 全部冻结 | 0 | — | 0.8863 | 0.8509 | 0.8633 |
| B | 视觉投影层 | 393,216 | 5 | 0.9543 | 0.9192 | 0.9200 |
| C | B 加最后一个视觉 Transformer 模块 | 7,481,088 | 2 | 0.9693 | 0.9394 | 0.9333 |

![B 和 C 五轮验证 mAP 对比，虚线为 A](results/fig2_val_map.png)

C 第 2 轮达到验证最高分，第 5 轮为 0.9685。单次曲线不足以确定通用早停轮次。[训练损失曲线](results/fig1_loss.png)和[逐轮记录、配置索引、验证及测试指标](results/r1.json)可交叉核对。A 只做推理。B、C 保存可训练部分的最佳权重，冻结参数前后指纹一致。

## 方法与边界

- 使用 [COIL-100](https://www.cs.columbia.edu/CAVE/software/softlib/coil-100.php)。按物体编号打乱后拆分为 60 个训练目标、20 个验证目标和 20 个测试目标，随机种子为 0。训练清单共 4,320 张图。
- 两个评测集各有 100 个查询。每个目标从 5 个视角发起查询，图库包含该目标的另外 3 个视角。再加入训练物体的 180 张干扰图。每条查询有 3 个正例，按[仓库评测代码](../../eval/recall.py)计算的 R@1 上限为 1/3。
- 视觉输入为 RGB 224×224，像素除以 255 后做 CLIP 标准化。仅使用视觉塔及投影层，输出 512 维单位向量。本轮未训练图文融合，也未测双编码器设备时延。
- B、C 各训练 5 轮，每批 16 个物体、每个物体 4 个视角。按实例做监督式对比学习，排除自身，温度 0.07。AdamW，投影层学习率 1e-4，C 末块学习率 1e-5，预热约 10% 后余弦衰减。按验证 mAP 选轮次。已查看测试结果，后续调参仅使用验证数据。

## 复现

从仓库根目录进入本实验目录。下列第一条 Python 命令只依赖标准库，检查划分规则及预期重叠，不读取图片。

~~~sh
cd train/e06_coil100
python scripts/prepare_data.py
~~~

重跑训练需独立 GPU 环境。原环境为 RTX 5060 Ti、Python 3.13.15、PyTorch 2.15.0+cu132、torchvision 0.29.2+cu132、transformers 5.27.1、NumPy 2.5.5、Pillow 13.0.0。请使用支持 CUDA 和 BF16 的训练环境。仓库根目录的 CPU 环境用于部署验证。

1. 自行取得数据，把 7,200 张 PNG 放在本目录的 data/coil100 下，如 obj1__0.png。准备脚本仅重建路径、身份、角度和正样本索引。原实验中未参与损失和打分的人工粗类别已省略。
2. 在 Hugging Face 本地缓存准备好 [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) 的配置及权重。非默认缓存请设置 HF_HOME。脚本离线加载，原始记录没有锁定权重版本。
3. 在本目录按顺序运行。已有索引可跳过 --write，重复训练请用 --run 指定新名称。验证时使用同名 run。

~~~sh
python scripts/prepare_data.py --write
python scripts/train.py --config configs/exp_a_zeroshot.json
python scripts/train.py --config configs/exp_b_frozen_proj.json
python scripts/train.py --config configs/exp_c_unfreeze_last.json
python scripts/evaluate.py --run r1_e06_clipb32_expa_s0 --split val
python scripts/evaluate.py --run r1_e06_clipb32_expb_s0 --split val
python scripts/evaluate.py --run r1_e06_clipb32_expc_s0 --split val
~~~

本地输出位于 runs 和 checkpoints。重载会检查权重与训练范围是否匹配。验证命令会把结果与该次训练记录比较。不同软硬件上的浮点误差可能影响排名。复核已固定方案的测试结果时可使用 --split test。

## E8 结构分析

[视觉塔结构统计](results/vision_structure.json)显示，抽查的单个模块有 7,087,872 个参数，其中 MLP 占 66.63%。可运行下方命令复核。尚未执行结构化剪枝、恢复训练或设备测速，参数占比不能直接当成可节省的时间比例。

~~~sh
python scripts/analyze_vision_tower.py
~~~
