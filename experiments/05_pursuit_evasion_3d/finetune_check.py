"""이어 학습(DAgger → PPO) 판정. 새 맵 600개.

실행: python finetune_check.py <이름>   이름: hider_nv, teacher, dagger_none0.., dagger_vis0.., ft0.., ftvis0.., pl0.., plvis0.., (모방 직후) cloned_pl0.., cloned_plvis0..  → runs/finetune/<이름>.json
      python finetune_check.py          모아서 표로 출력
"""
import json
import sys
from pathlib import Path

import numpy as np

from headroom import Hider
from hiding import hiding
from pe3d_env import rollout

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "finetune"
MAPS = list(range(100_000, 100_600))
NEW = tuple(k for k in ("rlvis", "rlfar") if (OUT / f"{k}1.json").exists())     # 마지막 학습. PPO까지 간 조건만 있다
if len(sys.argv) > 1:
    n = sys.argv[1]
    kw = {"pursuer_rule": "search", "obs_look": "far" if "far" in n else "vis" if "vis" in n else None}
    if n in ("hider_nv", "teacher"):
        f = Hider(0.0, 0.0, 14.0) if n == "hider_nv" else Hider(1.0, 0.0, 14.0, weight=0.0)
    else:
        import torch as th
        from stable_baselines3 import PPO
        th.set_num_threads(1)
        k, s = n[:-1], n[-1]
        path = (f"dagger/{k[7:]}_w64_s{s}" if k.startswith("dagger") else f"search_{k[7:]}_5m/seed{s}/cloned" if k.startswith("cloned")
                else f"search_{k}_5m/seed{s}/model")
        m = PPO.load(HERE / "runs" / path, device="cpu")
        f = lambda o, e: m.predict(o, deterministic=True)[0]
        print(n, "표준편차", np.exp(m.policy.log_std.detach().numpy()).round(3))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{n}.json").write_text(json.dumps({"run": rollout(f, MAPS, **kw), "hide": hiding(f, MAPS, **kw).tolist()}), encoding="utf-8")
else:
    J = lambda n: json.loads((OUT / f"{n}.json").read_text(encoding="utf-8"))
    I, g, h = np.random.default_rng(0).integers(0, 600, (4000, 600)), {}, {}
    ci = lambda d: "({:+.3f}~{:+.3f})".format(*np.percentile(np.nanmean(d[I], 1), [2.5, 97.5]))
    for k, names in {"hider_nv": ["hider_nv"], "teacher": ["teacher"], **{k: [k + "0", k + "1"] for k in ("dagger_none", "ft", "dagger_vis", "ftvis", "cloned_pl", "pl", "cloned_plvis", "plvis", *NEW)}}.items():
        D = [J(n) for n in names]
        G = np.array([[o["outcome"] == "goal" for o in d["run"]] for d in D], float)
        H = np.array([d["hide"] for d in D], float)
        g[k], h[k] = G.mean(0), H.mean(0)
        m = lambda key, ok=False: np.mean([o[key] for d in D for o in d["run"] if not ok or o["outcome"] == "goal"])
        cr = np.mean([o["outcome"] == "collision" for d in D for o in d["run"]])
        print(f"{k:12s} 목표 {G.mean(1).round(3)} 평균 {G.mean():.3f} | 숨는 선택 {np.nanmean(H, 1).round(3)} 평균 {np.nanmean(h[k]):+.3f}"
              f" | 충돌 {cr:.3f} 열린 {m('ep_open_frac'):.3f} (성공만 {m('ep_open_frac', True):.3f}) 비용 {m('ep_cost'):.2f} 길이 {m('length'):.0f}")
    for a, b in (("ft", "hider_nv"), ("ftvis", "hider_nv"), ("ft", "dagger_none"), ("ftvis", "dagger_vis"), ("ftvis", "ft"), ("ftvis", "teacher"),
                 ("pl", "hider_nv"), ("plvis", "hider_nv"), ("plvis", "pl"), ("plvis", "ftvis"),
                 *((k, b) for k in NEW for b in ("hider_nv", "ftvis")), *([("rlfar", "rlvis")] if len(NEW) == 2 else [])):
        x, y = g[a] - g[b], h[a] - h[b]
        print(f"{a} (숨는 선택 {ci(h[a])}) - {b}: 목표 {x.mean():+.3f} {ci(x)} 숨는 선택 {np.nanmean(y):+.3f} {ci(y)}")
