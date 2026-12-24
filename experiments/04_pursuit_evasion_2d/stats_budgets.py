"""예산 없음과 각 B의 차이를 시드 단위로 검정한다 (표본 = 시드 5개, 양측 순열 검정 252가지 전부).

figures/budget_eval.json을 읽는다. p값은 다중 비교를 보정하지 않은 값이다.
실행: python stats_budgets.py
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def perm_p(a, b):
    pool, n = np.r_[a, b], len(a)
    diffs = []
    for c in combinations(range(len(pool)), n):
        m = np.zeros(len(pool), bool)
        m[list(c)] = True
        diffs.append(abs(pool[m].mean() - pool[~m].mean()))
    return float(np.mean(np.array(diffs) >= abs(a.mean() - b.mean()) - 1e-12))


if __name__ == "__main__":
    res = json.loads((HERE / "figures" / "budget_eval.json").read_text(encoding="utf-8"))
    for k in ("goal", "capture", "collision", "los", "los_first25"):
        x = {b: np.array([r[k] for r in res if r["budget"] == b]) for b in ("없음", "0.8", "0.4", "0.1")}
        print(k)
        for b, v in x.items():
            tail = "" if b == "없음" else f"  차이 {v.mean() - x['없음'].mean():+.4f}  p={perm_p(x['없음'], v):.3f}"
            print(f"   B={b:4s} 평균 {v.mean():.4f}  범위 {v.min():.3f}~{v.max():.3f}{tail}")
