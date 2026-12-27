"""거리 유지의 손해는 추격자가 가까울 때 생기는가, 멀 때 생기는가? (탐색: eval_mechanism.py의 결과를 본 뒤에 정한 분석)

예산 없는 정책에 거리 0.6 강제를 추격자와의 거리가 2.5 안일 때만(near), 또는 밖일 때만(far) 건다.
far는 가까워진 뒤에는 자유롭게 움직이므로, 이미 장애물 가까이 갈 수 있는 상태가 된다.
실행: eval_mechanism.py 다음에 python explore_where.py → figures/where_eval.json
"""
import json
from multiprocessing import Pool

import numpy as np
from analyze_mechanism import ci, g, show
from eval_mechanism import HERE, N, SEED0, SETS, job, rate

if __name__ == "__main__":
    J = [(f"keep_{w}", s, k, 0, SEED0, N, dict(keep=0.6, when=w)) for s, v in SETS.items() for k in range(v[2]) for w in ("near", "far")]
    with Pool(12) as pool:
        E = pool.map(job, J, chunksize=1)
    R = [dict(cond=j[0], set=j[1], seed=j[2], enc=sum(e["enc"] for e in r) / N, esc=sum(e["esc"] for e in r) / max(sum(e["enc"] for e in r), 1),
              **{o: rate(r, o) for o in ("goal", "capture", "collision", "timeout")}) for j, r in zip(J, E)]
    (HERE / "figures" / "where_eval.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    for s in SETS:
        w = lambda c, f="goal": np.array([r[f] for r in R if (r["set"], r["cond"]) == (s, c)])
        n, k = g(s, "none"), g(s, "keep")
        print(f"\n== {s}: none {n.mean():.3f} keep {k.mean():.3f}")
        for c in ("keep_near", "keep_far"):
            print("  ", c, "  ".join(f"{f} {w(c, f).mean():.3f}" for f in ("goal", "capture", "collision", "timeout", "enc", "esc")))
            show(f"{c}: 손해", ci(lambda a, b: a - b, n, w(c)))
            show(f"{c}: 전체 손해 중 몫", ci(lambda a, b, d: (a - d) / (a - b), n, k, w(c)))
        show("near 손해 - far 손해", ci(lambda a, b: b - a, w("keep_near"), w("keep_far")))
