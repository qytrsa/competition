# LPCVC 2027 · Track 1 物体检索

[阶段 0 复核与时延表](reports/stage0.md) · [协作接口](INTERFACE.md) · [赛题页](https://lpcv.ai/2027LPCVC/tracks/track1/)

[G0 双方签字确认与 E1 样例时延状态](reports/g0_signoff.md)

[E6 · COIL-100 微调对照与 E8 结构分析](train/e06_coil100/README.md)（探索实验，含图库重叠说明）

[E7 · 合成场景索引 swap_class_id 修正与 CLIP 512/224 零样本锚点](reports/e7_scene_index_anchor_1229.md)（新标签，2026-12-29）

[E4 预备 · 候选图像塔零样本预筛（SigLIP-B/16、MobileCLIP2 等 6 候选 + 对照）](reports/e4_tower_prescreen_1229.md)（新标签，2026-12-29）

[E4 预备 · 三个入围模型的 VENTUNO Q 实测时延和算子剖析](reports/e4_ventuno/README.md)（预训练权重，2026-12-30）

[E4 图像塔实例级训练与评测管线（SigLIP-B/16、MobileCLIP2-S2/S0，01/25 用）](train/e04_image_towers/README.md)（2026-12-29）

## 本地复现

从仓库根目录运行。评测只需要 NumPy 和 Pillow。完整导出环境的直接依赖见 [requirements.lock](requirements.lock)，实测使用 Windows、Python 3.13.15 和 CPU 版 PyTorch。版本表不包含传递依赖，未验证最低版本。

~~~sh
python -m pip install numpy pillow
python eval/test_swap_labeling.py
python eval/test_stage0.py
python eval/recall_swapaware.py --check
python eval/recall.py --set whitebg --mode oracle
python eval/recall.py --set scenes --mode pixel
~~~

## 双编码器

首次使用 CLIP 需要下载公开权重。默认只在本地执行。每次输出使用新的 run 名，避免覆盖历史记录。

~~~sh
python -m pip install -r requirements.lock
python hub/e0_smoke.py --name e00_local_s0
python hub/e1_clip_encoders.py --name e01_native_s0
python hub/e1_clip_encoders.py --internal-size 224 --name e01_resize_s0
python eval/clip_zeroshot.py --internal-size 224 --name e01_resize_synth_s0
~~~

图像外部输入为 RGB float32 [1,3,512,512]，像素除以 255。文本为 int32 [1,77]。可用 --internal-size 在两路模型内部缩放，--clip-normalize 单独启用 CLIP 标准化。--size 224 只供外部尺寸对照。

只有显式加 --run 才会向 Qualcomm AI Hub 上传并请求编译、剖析，需要本人已配置 SDK。E0 的 --share 会向赛方共享编译任务，日常测试请勿启用。原始模型、特征和 runs 留在本地。已有 profile 可运行以下命令复核。

~~~sh
python hub/report_bottleneck.py "runs/e01_native_s0/exports/*_profile.json" --top 5 --no-write
~~~
