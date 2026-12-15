# data/ 目录说明（原始图像不入 git）

- `raw/`                     原始数据集（SOP zip、COCO val2017 与解压目录），git 忽略
- `splits/`                  自动划分产出：train_index.csv / val_index.json / q2pos.json
                             scenes_val_index.json（合成场景三元组）/ synth_hard_neg.json
- `splits/synth_scenes/`     合成场景图像（query/pos/empty/swap 四联张）
- `collection/`              自采记录表（**已改为可选**：合成流水线替代自采，
                             自采仅在需要真实 query 特写时补充）
- `split_sop.py`             SOP 自动划分脚本（训练索引 + 白底验证集）
- `synth_negatives.py`       白底阈值抠图"挖空"难负 v1（SOP 原生白底图）
- `synth_scenes.py`          合成场景流水线：SOP 前景 + COCO val2017 背景，
                             生成 正样本/同场景挖空/同款替换 + query 特写四联张

## 快速开始

```bash
# 1) SOP 白底验证集（32 query / 451 gallery）
python data/split_sop.py --sop-root data/raw/Stanford_Online_Products --seed 0

# 2) 合成场景验证集（前景来自 SOP 测试划分，背景来自 val2017）
python data/synth_scenes.py --n-scenes-per-instance 3 --n-instances-per-super 6 --seed 0
```

