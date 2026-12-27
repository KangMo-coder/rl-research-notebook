"""eval_mechanism.py의 결과를 미리 정한 기준으로 비교한다. 기준은 그 파일의 설명에 있다."""
import json

import numpy as np
from analyze import HERE

D = json.loads((HERE / "figures" / "mechanism_eval.json").read_text(encoding="utf-8"))


def g(s, c, f="goal"):
    return np.array([r[f] for r in sorted(D["rows"], key=lambda r: r["seed"]) if (r["set"], r["cond"]) == (s, c)])


def ci(fn, *v, n=20000):
    """같은 시드끼리 짝지어 다시 뽑은 95% 구간."""
    i = np.random.default_rng(0).integers(0, len(v[0]), (n, len(v[0])))
    return fn(*[x.mean() for x in v]), *np.percentile(fn(*[x[i].mean(1) for x in v]), [2.5, 97.5])


def show(name, r):
    print(f"  {name:34s} {r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]")


if __name__ == "__main__":
    for s in D["cal"]:
        print(f"\n== {s}  x={D['cal'][s]['x']:.3f} m={D['cal'][s]['m']:.3f}")
        for c in dict.fromkeys(r["cond"] for r in D["rows"]):
            print(f"  {c:12s}", "  ".join(f"{f} {g(s, c, f).mean():.3f}" for f in ("goal", "capture", "collision", "timeout", "waste", "enc", "esc", "open", "cost")))
        n, k, f, gn, gk, t, gt, n1, k1 = (g(s, c) for c in ("none", "keep", "keep_fast", "ghost_none", "ghost_keep", "tight", "ghost_tight", "ghost1_none", "ghost1_keep"))
        show("L = none-keep", ci(lambda a, b: a - b, n, k))
        show("L(ghost)", ci(lambda a, b: a - b, gn, gk))
        show("L(원래)-L(ghost)", ci(lambda a, b, c, d: (a - b) - (c - d), n, k, gn, gk))
        show("비율 keep/none: ghost-원래", ci(lambda a, b, c, d: d / c - b / a, n, k, gn, gk))
        show("우회 회복 keep_fast-keep", ci(lambda a, b: b - a, k, f))
        show("우회 몫", ci(lambda a, b, c: (c - b) / (a - b), n, k, f))
        show("(참고) L(원래)-L(ghost1)", ci(lambda a, b, c, d: (a - b) - (c - d), n, k, n1, k1))
        show("(참고) none-tight", ci(lambda a, b: a - b, n, t))
        show("(참고) ghost none-tight", ci(lambda a, b: a - b, gn, gt))
        for m in ("waste", "enc", "esc"):
            show(f"{m}: keep-none", ci(lambda a, b: b - a, g(s, "none", m), g(s, "keep", m)))
            show(f"{m}: tight-none", ci(lambda a, b: b - a, g(s, "none", m), g(s, "tight", m)))
