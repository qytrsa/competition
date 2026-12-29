# 甲 ⇄ 乙 接口约定（阶段 0，2026-12-15）

> 两人团队的一切交接只走仓库文件，不走口头。本文件随阶段推进更新。

## 阶段 0：甲交付给乙

### 1. 评测链路空跑数据包（本周内，最迟 12/20）
乙做 E3（指标复刻）前，官方样例数据还没发布。甲提供自建索引让乙先把
Recall@K / mAP 复算代码跑通：

| 文件 | 用途 |
|---|---|
| `data/splits/q2pos.json` | gallery 列表 + 每条 query 的正样本索引，直接对接附录 B `recall_at_k(q_emb, g_emb, q2pos)` |
| `data/splits/val_index.json` | 同构验证集全量索引（query 裁剪参数、正样本、同款替换难负、干扰图） |

乙的验收动作：用随机嵌入 + q2pos 跑一遍 Recall@1/5/10，确认代码能算、
分母口径（query 数）与附录 B 一致、正样本不计入负样本。官方样例数据发布后，
同一套代码直接换数据即可复用。

### 2. 预处理口径确认（甲负责数据语义，乙负责实现）
- query = 原图**中心方形裁剪** → resize 512×512 → float32 /255 → CHW，**不做 mean/std**
- val_index.json 中每条 query 的 `crop: "center_square"` 即此含义
- 类名 tokenizer：`openai/clip-vit-base-patch32`，补齐 77 token，int32
- 乙在 E1 复现样例时按同一口径，两端不一致先查这里

### 3. 数据再生成方式（乙不得手工改动 splits/ 下任何文件）
```bash
python data/split_sop.py --sop-root data/raw/Stanford_Online_Products \
    --n-super 8 --instances-per-super 4 --hard-neg 5 --distractors 10 --seed 0
```
seed=0 当前版本。乙若需要不同规模（如更大 gallery 压测时延），找甲改参数
重跑，不要手改 JSON。

## 双方共同约定（现在冻结，中途不改）

### run_id 命名
`e{实验号}_{结构}_{变量}_s{种子}`，例：`e06_vitb32_mobileclip_neg8_s0`

### run 目录五件套
配置快照、metrics.json、训练日志、剖析 JSON、结论一行

### metrics.json 字段（乙的评测脚本按此输出，甲的训练脚本按此归档）
```
recall_at_1, recall_at_5, recall_at_10, map,
latency_query_ms, latency_gallery_ms, latency_sum_ms,
embed_dim, compile_ok, fallback_ops
```

## 阶段 0：乙回传给甲

| 项 | 时间 | 用途 |
|---|---|---|
| G0 结果（双编码器编译+剖析是否通过） | 01/03 前 | 甲据此判断 01/25 E4 启动时链路是否可用 |
| E1 样例两段时延实测值 | 01/10 前 | 甲用 0.8×P90 规则预估门槛余量，反向约束 E4 候选规模 |
| 瓶颈表初版（E2） | 01/17 前 | 甲筛选图像塔时优先砍瓶颈类算子 |

## 后续里程碑接口（预告）

- **01/25 起（E4）**：甲每出一个候选权重 → 乙 24h 内完成编译+剖析回填时延 →
  两人共同更新帕累托散点。甲已备好实例级训练与 swap-aware 评测管线
  `train/e04_image_towers/`：run 目录五件套中的 `metrics.json` 先写
  `latency_query_ms/latency_gallery_ms/latency_sum_ms/compile_ok` 为 null、
  `fallback_ops` 为 []，`profile.json` 占位，待乙按 run_id 回填。
- **01/18（E7 里程碑）**：甲交付 v2 验证集 = SOP 白底集（32 query）+
  **合成场景集**（SOP 前景 × COCO 真实场景背景，含精确掩码的同场景挖空与
  同款替换难负，自采拍摄已取消）→ 乙更新评测数据加载
