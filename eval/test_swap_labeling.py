# -*- coding: utf-8 -*-
"""
eval/test_swap_labeling.py — 同款替换（swap）图身份漏标的独立回归测试

构造最小可手算样例：实例 A、B 互为对方的替换位。
  A 的 record：positive = A 的图；swap 图里贴的其实是 B 的物体
  B 的 record：positive = B 的图；swap 图里贴的其实是 A 的物体
于是 6 张 gallery 图的真实身份为：
  a_pos=A  a_empty=无  a_swap=B
  b_pos=B  b_empty=无  b_swap=A
正确标注下 A 的正例 = {a_pos, b_swap}（|P_A|=2），B 同理。

回归项
  1. 旧口径（无 swap_class_id）确实漏标：b_swap 不在 A 的正例里，|P_A|=1
  2. 新口径补齐：b_swap 进 A 的正例，a_swap 进 B 的正例
  3. 挖空图（物体缺席）不进任何正例
  4. 新口径 + oracle 身份映射：mAP=1.0、R@1=0.5、R@5=1.0（|P|=2 的解析值）
  5. 旧口径 + oracle 无法暴露漏标：R@1=1.0，但正例只有一半
     —— 说明"oracle 通过"不能证明标注完整，这正是需要本测试的原因

用法：python eval/test_swap_labeling.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recall as base                     # noqa: E402
import recall_swapaware as sw             # noqa: E402

P = "splits/synth_scenes/"


def fixture(with_swap_id: bool):
    def rec(cid, stem, swap_id):
        d = {
            "id": stem,
            "query_class_id": cid,
            "query": f"{P}{stem}_query.jpg",
            "positive": f"{P}{stem}_pos.jpg",
            "hard_neg_empty_scene": f"{P}{stem}_empty.jpg",
            "hard_neg_same_class_swap": f"{P}{stem}_swap.jpg",
        }
        if with_swap_id:
            d["swap_class_id"] = swap_id
        return d

    return [rec("A", "a", "B"), rec("B", "b", "A")]


def index_of(built, path):
    return built["gallery"].index(path)


COUNT = 0


def check(name, cond, detail=""):
    global COUNT
    COUNT += 1
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    return cond


def main():
    ok = True
    a_pos, a_swap = f"{P}a_pos.jpg", f"{P}a_swap.jpg"
    b_pos, b_swap = f"{P}b_pos.jpg", f"{P}b_swap.jpg"
    empties = {f"{P}a_empty.jpg", f"{P}b_empty.jpg"}

    legacy = sw.build(fixture(False))
    aware = sw.build(fixture(True))

    ok &= check("旧口径被标记为 legacy 且给出警告",
                legacy["label_mode"] == "legacy" and any("swap_class_id" in m
                                                        for m in legacy["issues"]))
    ok &= check("新口径被标记为 swap_aware", aware["label_mode"] == "swap_aware")

    a_legacy = legacy["q2pos"][0]
    ok &= check("旧口径 A 的正例只有 1 个（漏标）", len(a_legacy) == 1,
                f"|P_A|={len(a_legacy)}")
    ok &= check("旧口径里 b_swap 不属于 A 的正例",
                index_of(legacy, b_swap) not in a_legacy,
                "这就是漏标本身")

    a_aware = aware["q2pos"][0]
    b_aware = aware["q2pos"][1]
    ok &= check("新口径 A 的正例含 a_pos 与 b_swap",
                a_aware == sorted([index_of(aware, a_pos), index_of(aware, b_swap)]),
                f"|P_A|={len(a_aware)}")
    ok &= check("新口径 B 的正例含 b_pos 与 a_swap",
                b_aware == sorted([index_of(aware, b_pos), index_of(aware, a_swap)]),
                f"|P_B|={len(b_aware)}")

    bad = [p for p in empties
           if index_of(aware, p) in a_aware or index_of(aware, p) in b_aware]
    ok &= check("挖空图不进任何正例", not bad, str(bad) if bad else "0 例")

    q, g = sw.oracle_embeddings(aware["gal_ident"], aware["query_ident"])
    r_a = base.recall_at_k(q[:1], g, [a_aware])
    m_a = base.map_at_all(q[:1], g, [a_aware])
    ok &= check("新口径 oracle: mAP=1.0", abs(m_a - 1.0) < 1e-9, f"mAP={m_a:.6f}")
    ok &= check("新口径 oracle: R@1=0.5（|P|=2 的解析值）",
                abs(r_a[1] - 0.5) < 1e-9, f"R@1={r_a[1]:.6f}")
    ok &= check("新口径 oracle: R@5=1.0", abs(r_a[5] - 1.0) < 1e-9)

    q2, g2 = sw.oracle_embeddings(legacy["gal_ident"], legacy["query_ident"])
    r_l = base.recall_at_k(q2[:1], g2, [a_legacy])
    m_l = base.map_at_all(q2[:1], g2, [a_legacy])
    ok &= check("旧口径 oracle 通过却不能证明标注完整（R@1=1.0 而正例少一半）",
                abs(r_l[1] - 1.0) < 1e-9 and abs(m_l - 1.0) < 1e-9
                and len(a_legacy) * 2 == len(a_aware))

    print(f"\n{'PASS' if ok else 'FAIL'}: 回归测试 {COUNT} 项")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
