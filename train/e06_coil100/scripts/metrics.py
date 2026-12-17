"""R1 uses the repository's instance retrieval metrics."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "eval"))
from recall import recall_at_k, map_at_all


def retrieval_metrics(q_emb, g_emb, q2pos):
    r = recall_at_k(q_emb, g_emb, q2pos)
    return {"recall_at_1": r[1], "recall_at_5": r[5], "recall_at_10": r[10],
            "map": map_at_all(q_emb, g_emb, q2pos)}
