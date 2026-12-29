# E4 预训练候选的复现方法

对应[甲方预筛](../e4_tower_prescreen_1229.md)与[训练接口](../../train/e04_image_towers/README.md)。本轮采用预训练参数。正式训练产生的 `best_trainable.pt` 和 BN 缓冲区需要另行加载、重新导出并测量。不要把本轮时延填到训练 run 上。

## 本地导出与验证

从仓库根执行，使用独立 Python 3.13 环境。本轮使用 CPU 版 PyTorch 2.15.0、torchvision 0.29.2、open_clip 4.3.0、timm 1.0.32。其余直接依赖见 [requirements.lock](../../requirements.lock)。首次运行需要能访问 Hugging Face，公开权重版本和 SHA-256 固定在 [e4_export.py](../../hub/e4_export.py)。下载、导出和推理在本地完成。

~~~sh
python -m pip install -r requirements.lock torchvision==0.29.2 open-clip-torch==4.3.0 timm==1.0.32 ftfy==6.3.1
python hub/e4_export.py --side gallery
python hub/e4_export.py --side query
python hub/e4_validate.py
python hub/e4_validate.py --compare-resize
python hub/test_e4_report.py
~~~

- 默认输出到 `runs/e04_<model_key>_pre224_s0`。同一分支已有导出清单时拒绝覆盖。要换批次，请对各步骤使用相同的新 `--suffix`，以 `pre` 开头，仅含字母、数字。
- `--models` 可指定 `siglip_b16`、`mobileclip2_s2`、`mobileclip2_s0` 中的一项或多项。已有权重也可以放到 `runs/_e4weights/<仓库短名>.safetensors`，按固定 SHA-256 校验。
- 外部图像为 RGB float32 [1,3,512,512]，除以 255。模型内部双线性缩放到 224，align_corners=False。SigLIP 在模型内做 0.5/0.5 标准化，MobileCLIP2 使用 0/1，并对视觉塔进行推理重参数化。每个导出用两组固定随机输入比较未重参数化的 PyTorch 与 ONNX Runtime，最大绝对误差须小于 1e-4。
- 查询端接收固定 CLIP int32 [1,77]，图像和类名嵌入分别做 L2 归一化后线性融合。MobileCLIP2 保留第一个结束符，其后填零。SigLIP 使用[分词适配代码](../../hub/e4_text.py)，每个 CLIP 子词映射到最多 8 个 SigLIP 子词，按顺序拼接，截到 63 个再加结束符。跨子词边界的转换是近似的。
- 精度验证限定于带完整换入实例身份的合成场景索引。先对两个实际导出的 ONNX 做完整排名，再用同一 PyTorch 模型、文本、权重、标签和 α 只改图像缩放路径做对照。使用组长预筛时选定的 α，未重新寻优。

## 设备测量

下面的 `--submit` 会把模型上传到已配置的 AI Hub 工作台并创建任务。去掉该参数只校验本地导出记录。脚本不共享模型，不填比赛表单。

~~~sh
python hub/e4_profile.py --side gallery --submit
python hub/e4_profile.py --side query --submit
python hub/e4_profile.py --side gallery --verify-remote
python hub/e4_profile.py --side query --verify-remote
python hub/e4_report.py
~~~

使用 Arduino VENTUNO Q、batch=1，剖析使用平台生成的输入。SigLIP 两端和 MobileCLIP2 图库端使用默认编译选项。MobileCLIP2 两个查询端在默认编译时均因 int64 中间张量失败。脚本已为这两项指定 `--truncate_64bit_tensors`，外部文本仍为 int32 [1,77]。脚本只在这两个查询端使用该选项。首次复现可直接使用以上命令。

脚本按分支保存源模型、编译和剖析任务 ID。网络中断后以相同参数重跑，复用已保存的任务。若任务已创建但 ID 尚未落盘，先在工作台按运行名核对。`--verify-remote` 仅读取本地记录中已有的任务，核对输入规格、编译产物、设备和完整剖析数据，需要该工作台的访问权。

若仍持有上述两项旧版默认编译失败的记录，核对错误日志后可执行以下命令。它复用已上传的模型，并保留失败记录。

~~~sh
python hub/e4_profile.py --side query --models mobileclip2_s0 mobileclip2_s2 --submit --retry-failed-default
~~~

每个本地 run 下保留 `config.json`、`metrics.json`、`events.jsonl`、`profile.json`、`conclusion.txt` 及原始 `exports/`。无训练，事件日志记录设备任务。汇总脚本要求两路任务成功、模型校验值与评测索引一致，才会写入报告。显式添加 `--stage-report` 会将配置、指标和剖析摘要写入本目录，不会执行 git 提交。原始模型、任务 ID、工作台链接和原始日志留在本地。

## 读数

- `metrics.json` 中 `latency_query_ms`、`latency_gallery_ms` 是两个独立 profile 各自样本的均值。`latency_sum_ms` 为两者之和，不含首次加载、预处理脚本、检索排序或网络耗时。分支中位数和 P90 分开看。
- `profile.json` 的 `samples_us` 保留单次时延，单位微秒，除以 1000 转为毫秒。`unit_counts` 按逐层记录行数统计，非 NPU 条目含耗时为零的行。`by_type` 的占比以逐层明细耗时之和为分母，仅用于定位热点。逐层合计不能作为推理时延。
- 每个模型每个分支只有一次独立剖析。任务内的重复测量无法证明跨任务稳定性。精度来自本地 ONNX，云端剖析不验证编译后特征或检索精度。
- `compile_options` 为空字符串代表未追加编译选项，`prior_failed_compiles` 保留重试前的失败信息。部分任务的 SDK 返回空的 `profile_version`，该字段按原值保留。
