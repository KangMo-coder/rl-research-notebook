"""예산을 조이면 왜 더 노출되는가. collect_paths.py를 먼저 실행해야 한다. 결과: figures/cause_eval.json

1) 스텝 분해: 노출 = Σ(거리 구간에 있던 비율 x 그 구간의 노출 확률) → 구성 효과 / 구간 안 효과
2) 결과 분해: 잡힌 에피소드가 늘어서인가, 같은 결과 안에서도 노출이 늘었나
3) 정지 기하: 예산 없는 경로를 그대로 두고, 가까운 점만 장애물에서 0.6까지 밀어냈을 때의 시야선
4) 개입: 예산 없는 정책에 거리 유지만 강제하고 실제로 다시 돌린 결과
5) 발각 과정: 처음 보일 때까지의 시간, 숨어 있다 보일 확률, 보이다가 다시 숨을 확률
6) 경로 차이: 같은 맵에서 조건 간 경로 거리 vs 같은 조건의 시드 간 경로 거리
"""
import json
import pickle
from multiprocessing import Pool

import numpy as np
from analyze import HERE
from compare_budgets import RUNS

BINS = [0, 0.3, 0.6, 1.0, 1.5, np.inf]
KEYS = [(b, 0) for b in RUNS] + [("없음", 0.3), ("없음", 0.6), ("0.1", 0.6)]


def clear(p, obs):
    return (np.linalg.norm(p[:, None] - obs[0][None], axis=2) - obs[1][None]).min(axis=1)


def visible(a, b, obs):
    ab = b - a
    t = np.clip(((obs[0][None] - a[:, None]) * ab[:, None]).sum(2) / np.maximum((ab**2).sum(1), 1e-12)[:, None], 0, 1)
    d = np.linalg.norm(obs[0][None] - (a[:, None] + t[..., None] * ab[:, None]), axis=2)
    return (d > obs[1][None]).all(axis=1)


def push(p, obs, d):
    """장애물에서 d보다 가까운 점만 d까지 밀어낸다 (겹친 장애물 때문에 반복)."""
    p = p.copy()
    for _ in range(100):
        v = p[:, None] - obs[0][None]
        n = np.linalg.norm(v, axis=2)
        gap = d - (n - obs[1][None])
        j = gap.argmax(1)
        i = np.nonzero(gap[np.arange(len(p)), j] > 1e-9)[0]
        if not i.size:
            break
        jj = j[i]
        p[i] += v[i, jj] / n[i, jj][:, None] * gap[i, jj][:, None]
    return p


def load(key, k):
    b, keep = key
    return pickle.loads((HERE / "runs" / "cause" / f"{RUNS[b]}_s{k}_keep{keep}.pkl").read_bytes())


def job(a):
    key, k = a
    T = load(key, k)
    n = len(T)
    C = [clear(t["e"], t["obs"]) for t in T]
    L = [t["los"].astype(float) for t in T]
    c, l = np.concatenate([x[1:] for x in C]), np.concatenate([x[1:] for x in L])
    w = np.digitize(np.maximum(c, 0), BINS) - 1
    P = np.array([(w == i).mean() for i in range(5)])
    Q = np.array([l[w == i].mean() if (w == i).any() else np.nan for i in range(5)])
    r = dict(budget=key[0], keep=key[1], seed=k, los=float(np.mean([t["los_frac"] for t in T])), los_step=float(l.mean()),
             los25=float(np.mean([x[1:26].mean() for x in L])), cost=float(np.mean([t["cost"] for t in T])),
             near=float((c < 0.6).mean()), P=P.tolist(), Q=Q.tolist())
    for o in ("goal", "capture", "collision", "timeout"):
        s = [t["los_frac"] for t in T if t["outcome"] == o]
        r[o], r["los_" + o] = len(s) / n, float(np.mean(s)) if s else None
    # 5) 발각 과정. 스텝 t의 상태에서 t+1로 넘어가는 비율
    hid = np.concatenate([x[:-1] == 0 for x in L]); nxt = np.concatenate([x[1:] == 1 for x in L])
    c0 = np.concatenate([x[:-1] for x in C])
    r["h_seen"], r["h_hide"] = float(nxt[hid].mean()), float((~nxt[~hid]).mean())
    r["h_seen_near"], r["h_seen_far"] = (float(nxt[hid & m].mean()) if (hid & m).any() else None for m in (c0 < 0.6, c0 >= 0.6))
    r["first_seen"] = float(np.median([np.argmax(x) if x.any() else 10**6 for x in L]))
    r["never_seen"] = float(np.mean([not x.any() for x in L]))
    if key == ("없음", 0):
        # 3) 정지 기하
        geo, chk, left, near0, near1 = [], 0, 0, [], []
        for t, x, cc in zip(T, L, C):
            chk += int((visible(t["p"], t["e"], t["obs"]) != (x == 1)).sum())
            q = push(t["e"], t["obs"], 0.6)
            left += int((clear(q, t["obs"]) < 0.6 - 1e-6).sum())
            y = visible(t["p"], q, t["obs"]).astype(float)
            geo.append(y[1:].mean())
            near0.append(x[1:][cc[1:] < 0.6]); near1.append(y[1:][cc[1:] < 0.6])
        r.update(geo_los=float(np.mean(geo)), geo_mismatch=chk, geo_unresolved=left,
                 geo_near=[float(np.concatenate(near0).mean()), float(np.concatenate(near1).mean())])
    r["path"] = [t["e"][:26].tolist() for t in T]
    return r


if __name__ == "__main__":
    with Pool(12) as pool:
        R = pool.map(job, [(key, k) for key in KEYS for k in range(5)], chunksize=1)
    old = json.loads((HERE / "figures" / "budget_eval.json").read_text(encoding="utf-8"))
    for o in old:
        r = next(r for r in R if (r["budget"], r["keep"], r["seed"]) == (o["budget"], 0, o["seed"]))
        assert abs(r["los"] - o["los"]) < 1e-9 and abs(r["cost"] - o["cost"]) < 1e-9, "이전 평가와 다름"
    print("이전 평가 20개와 일치")
    G = {key: [r for r in R if (r["budget"], r["keep"]) == key] for key in KEYS}
    av = lambda key, f: np.array([r[f] if r[f] is not None else np.nan for r in G[key]], float)

    print("\n[조건별] 평균 (시드 최소~최대)")
    for key in KEYS:
        print(f" B={key[0]} 유지거리={key[1]}")
        for f in ("los", "los25", "los_step", "near", "cost", "goal", "capture", "collision", "timeout", "los_goal", "los_capture",
                  "h_seen", "h_seen_near", "h_seen_far", "h_hide", "first_seen", "never_seen"):
            v = av(key, f)
            if not np.isnan(v).all():
                print(f"    {f:12s} {np.nanmean(v):.4f} ({np.nanmin(v):.4f}~{np.nanmax(v):.4f})")
        print("    거리구간 비율", np.mean([r["P"] for r in G[key]], 0).round(3), " 구간별 노출", np.nanmean([r["Q"] for r in G[key]], 0).round(3))

    a, z = ("없음", 0), ("0.1", 0)
    pair = [(i, j) for i in range(5) for j in range(5)]
    # 빈 구간의 노출 확률은 상대 조건 값으로 채운다 (비율이 0이라 영향은 구성 효과에만 있다)
    comp, within = [], []
    for i, j in pair:
        p0, q0, p1, q1 = (np.array(x) for x in (G[a][i]["P"], G[a][i]["Q"], G[z][j]["P"], G[z][j]["Q"]))
        q0, q1 = np.where(np.isnan(q0), q1, q0), np.where(np.isnan(q1), q0, q1)
        comp.append(((p1 - p0) * (q0 + q1) / 2).sum()); within.append(((q1 - q0) * (p0 + p1) / 2).sum())
    print(f"\n[1 스텝 분해] 없음→0.1 차이 {np.mean(comp) + np.mean(within):+.4f} = 거리 구성 {np.mean(comp):+.4f} + 구간 안 {np.mean(within):+.4f}")
    O = ("goal", "capture", "collision", "timeout")
    mix, ins = [], []
    for i, j in pair:
        x, y = G[a][i], G[z][j]
        for o in O:
            u, v = x["los_" + o], y["los_" + o]
            u, v = (v if u is None else u), (u if v is None else v)
            if u is None:
                continue
            mix.append((y[o] - x[o]) * (u + v) / 2 / 25); ins.append((v - u) * (x[o] + y[o]) / 2 / 25)
    print(f"[2 결과 분해] 차이 {sum(mix) + sum(ins):+.4f} = 결과 비율 {sum(mix):+.4f} + 같은 결과 안 {sum(ins):+.4f}")
    g = G[a]
    print(f"[3 정지 기하] 노출 {av(a, 'los').mean():.4f} → {np.mean([r['geo_los'] for r in g]):.4f}, 시드별 차이 {np.round([r['geo_los'] - r['los'] for r in g], 4)}"
          f"  가까운 스텝만 {np.mean([r['geo_near'] for r in g], 0).round(3)}  시야선 불일치 {sum(r['geo_mismatch'] for r in g)}  미해결 점 {sum(r['geo_unresolved'] for r in g)}")
    print("[4 개입] 시드별 노출 차이")
    for keep in (0.3, 0.6):
        for f in ("los", "los25", "los_step", "goal", "capture"):
            d = av(("없음", keep), f) - av(a, f)
            print(f"    유지거리 {keep} {f:8s} {d.mean():+.4f}  {d.round(4)}")
    d = av(("0.1", 0.6), "los") - av(z, "los")
    print(f"    대조(B=0.1에 0.6) los {d.mean():+.4f} {d.round(4)}")

    def gap(x, y):
        return np.mean([np.linalg.norm(np.array(p)[m] - np.array(q)[m], axis=1).mean()
                        for p, q in zip(x["path"], y["path"]) for m in [slice(1, min(len(p), len(q)))]])
    w0 = [gap(G[a][i], G[a][j]) for i in range(5) for j in range(i)]
    w1 = [gap(G[z][i], G[z][j]) for i in range(5) for j in range(i)]
    bt = [gap(G[a][i], G[z][j]) for i, j in pair]
    print(f"[6 경로 거리, 처음 25스텝] 없음끼리 {np.mean(w0):.3f}  0.1끼리 {np.mean(w1):.3f}  없음-0.1 {np.mean(bt):.3f}")
    for r in R:
        del r["path"]
    (HERE / "figures" / "cause_eval.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
