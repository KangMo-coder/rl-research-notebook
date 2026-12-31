"""시야 가림 켜기/끄기로 학습한 정책을 새 맵 600개(100000~)에서 평가한다. 규칙 기반 회피자도 같은 맵에서 잰다.

실행: python eval_occ.py <이름>   (이름: valley, low, high, occ0.., open0..)  → runs/eval/<이름>.json
      search0.. 은 search 추격자로 학습한 정책이며 search 추격자를 상대로 평가한다
        (search_cur: 단계적 학습, search_obs: 정보 추가, search_both: 둘 다, search_rew: 보상 수정, search_bc: 모방 학습, search_rewbc: 둘 다,
         search_ft: DAgger 정책에서 이어 학습, search_ftvis: 노출 관측도 추가,
         search_pl / search_plvis: 경로 탐색을 모방한 뒤 PPO, 잡음 0.2)
      python eval_occ.py          모아서 표로 출력하고 figures/occ_eval.json에 저장
"""
import json
import sys
from pathlib import Path

import numpy as np

from baselines import POLICIES, Valley, summary
from pe3d_env import rollout

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "eval"
MAPS = list(range(100_000, 100_600))

if len(sys.argv) > 1:
    name = sys.argv[1]
    model = None
    if name[-1].isdigit():
        import torch as th
        from stable_baselines3 import PPO
        th.set_num_threads(1)
        model = PPO.load(HERE / "runs" / f"{name[:-1]}_5m" / f"seed{name[-1]}" / "model", device="cpu")
    res = {}
    for occ in (True, False):       # 두 환경 모두에서 평가한다
        f = (lambda o, e: model.predict(o, deterministic=True)[0]) if model else Valley() if name == "valley" else POLICIES[name]
        res["가림" if occ else "항상 보임"] = rollout(f, MAPS, occlusion=occ, pursuer_rule="search" if name.startswith("search") else "chase",
                                                     obs_extra="obs" in name or "both" in name,
                                                     obs_look="vis" if "vis" in name else None)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res), encoding="utf-8")
else:
    table = {}
    for name in ["straight", "low", "low+avoid", "valley", "occ0", "occ1", "occ2", "open0", "open1", "open2"]:
        for env, R in json.loads((OUT / f"{name}.json").read_text(encoding="utf-8")).items():
            s = summary(R)
            G = [o for o in R if o["outcome"] == "goal"]
            s["goal_unseen_share"] = float(np.mean([o["unseen"] for o in G])) if G else 0.0   # 성공 중 한 번도 안 들킨 비율
            S = [o for o in R if not o["unseen"]]
            s["goal_if_seen"] = float(np.mean([o["outcome"] == "goal" for o in S])) if S else float("nan")
            s["goal_wall"] = float(np.mean([o["wall_frac"] for o in G])) if G else 0.0
            table[f"{name}|{env}"] = s
            print(f"{name:9s} {env:5s} 목표 {s['goal']:.3f} 포획 {s['capture']:.3f} 충돌 {s['collision']:.3f} 초과 {s['timeout']:.3f} | 열린 {s['ep_open_frac']:.2f}"
                  f" 비용 {s['ep_cost']:.2f} 지면위 {s['ep_agl_mean']:.0f} | 안들킴 {s['unseen']:.2f} 성공중 안들킴 {s['goal_unseen_share']:.2f} 들켰을 때 성공 {s['goal_if_seen']:.2f} 성공 때 벽 {s['goal_wall']:.2f}")
    (HERE / "figures" / "occ_eval.json").write_text(json.dumps(table, indent=1, ensure_ascii=False), encoding="utf-8")
