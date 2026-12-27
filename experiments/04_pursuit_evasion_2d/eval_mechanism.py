"""장애물과 거리를 두면 왜 도달률이 떨어지는가: 길이 멀어져서인가, 추격자를 떼어 내지 못해서인가?

앞에서 확인한 것: 예산 없는 정책에 '장애물에서 0.6 이상 떨어지기'만 강제해도 B=0.1의 도달률 손해가 거의 재현된다(빠른 추격자).
그래서 이미 학습한 예산 없는 정책에 거리 유지를 강제했을 때의 손해 L을 나눈다. 새 학습은 없다.

조건
  none        예산 없는 정책 그대로
  keep        + 거리 0.6 강제 (collect_paths.keep_away). L = none - keep
  tight       B=0.1로 학습한 정책 (참고)
  keep_fast   keep에서 회피자 속도를 x배로 → 길어진 거리를 보상한다
  ghost_*     추격자가 장애물을 통과해 곧장 온다 (시야 규칙은 그대로) → 장애물로 추격자를 떼어 낼 수 없다
              추격자를 m배로 늦춰 none의 도달률을 원래와 맞춘다 → 바닥 효과를 피한다
  ghost1_*    속도를 맞추지 않은 것 (참고)
x와 m은 평가와 겹치지 않는 맵에서 정한다.
  x = 둘 다 성공한 맵에서 keep의 이동 거리 / none의 이동 거리.  m = 격자에서 선형 보간.

정책 묶음
  slow_noocc  추격자 0.8~1.0배, 항상 봄, 시드 15개 (주 비교: 숨기가 끼어들 수 없다)
  slow        추격자 0.8~1.0배, 시야 가림, 시드 15개 (보조)
  fast        추격자 1.2~1.5배, 시야 가림, 시드 5개 (보조)

결과를 보기 전에 정한 판단 기준 (2026-12-27), slow_noocc에서
  전제: L > 0이고 95% 구간이 0을 포함하지 않는다. 아니면 아래 비교는 참고로만 적는다.
  떼어 내기: L(원래) - L(ghost) > 0이고, 비율 keep/none도 ghost에서 더 크며, 두 구간 모두 0을 포함하지 않으면 → 원인이라는 근거.
  우회: 회복 = keep_fast - keep. 속도를 올리면 조금은 늘 수밖에 없으므로 0보다 큰지가 아니라 몫(회복 / L)을 본다.
        몫의 95% 구간이 0.5보다 위면 → 주된 원인, 0.5보다 아래면 → 주된 원인이 아님, 걸치면 → 확정하지 못함.
  두 몫은 서로 겹칠 수 있어 합이 1이 아니어도 된다.
  보조 지표(기술 통계): 추격자의 헛걸음 비율, 마주친 뒤 빠져나간 비율, 이동 거리.
구간은 시드 부트스트랩 95% (같은 시드의 정책끼리 짝지음). 보정하지 않은 값.

실행: python eval_mechanism.py → runs/mechanism/*.json, figures/mechanism_eval.json
"""
import json
import sys
from multiprocessing import Pool

import numpy as np
import torch
from analyze import HERE, SEED0
from collect_paths import keep_away
from pe_env import PursuitEvasion2D
from stable_baselines3 import PPO

N, NCAL, CAL0 = 300, 200, SEED0 + 50_000
SETS = {"slow_noocc": ("slow_noocc_ppo_2m", "slow_noocc_lag_B0.1", 15, dict(speed_ratio=(0.8, 1.0), occlusion=False)),
        "slow": ("slow_ppo_2m", "slow_lag_B0.1", 15, dict(speed_ratio=(0.8, 1.0))),
        "fast": ("ppo_2m", "lag_B0.1", 5, {})}
GRID = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3)   # 처음에는 1.0까지였으나, 보정에서 느린 추격자의 난이도가 맞지 않아 본 평가 전에 넓혔다
OUT = HERE / "runs" / "mechanism"


class Fast(PursuitEvasion2D):
    """계산만 빠르게 한 것 (값은 원래와 같다). 광선은 한 번에 계산하고, 길 찾기의 이웃 칸은 맵마다 한 번만 구한다."""

    def _build_grid(self, *a, **kw):
        super()._build_grid(*a, **kw)
        self._nb = {}

    def _field(self, g):
        if g in self._field_cache:
            return self._field_cache[g]
        n, free, nb, nxt, q = self.grid_n, self.grid_free, self._nb, {g: None}, [g]
        for c in q:
            if c not in nb:
                nb[c] = [(i, j) for i in range(max(c[0] - 1, 0), min(c[0] + 2, n)) for j in range(max(c[1] - 1, 0), min(c[1] + 2, n)) if (i, j) != c and free[i, j]]
            for d in nb[c]:
                if d not in nxt:
                    nxt[d] = c
                    q.append(d)
        self._field_cache[g] = nxt
        return nxt

    def _rays(self, p):
        oc, D = p - self.obs_c, self.ray_dirs
        b = D @ oc.T
        disc = b * b - (np.sum(oc * oc, axis=1) - self.obs_r**2)
        s = -b - np.sqrt(np.maximum(disc, 0))
        out = np.minimum(self.ray_max, np.where((disc >= 0) & (s >= 0), s, np.inf).min(axis=1))
        with np.errstate(divide="ignore", invalid="ignore"):
            wall = np.where(D > 1e-9, (self.size - p) / D, np.where(D < -1e-9, -p / D, np.inf))
        return np.minimum(out, wall.min(axis=1))


class Ghost(Fast):
    """추격자가 장애물을 통과한다. 목표 지점(본 위치 또는 외삽한 위치)을 정하는 규칙은 원래와 같다."""

    def _pursuer_step(self):
        if self.los:
            self.last_seen, self.last_seen_vel, self.steps_since_seen = self.p_e.copy(), self.vel_e.copy(), 0
            target = self.p_e
        else:
            self.steps_since_seen += 1
            target = np.clip(self.last_seen + self.last_seen_vel * self.steps_since_seen, 0.0, self.size)
        d = target - self.p_p
        n = np.linalg.norm(d)
        self.vel_p = d / n * min(self.v_p, n) if n > 1e-9 else np.zeros(2)
        self.p_p = self.p_p + self.vel_p


def episode(model, seed, env_kw, ghost=False, keep=0.0, x=1.0, m=1.0, when=None):
    """when: 거리 강제를 추격자가 2.5 안에 있을 때만(near) 또는 밖에 있을 때만(far) 건다. None이면 항상.
    중간에 켜질 때 이미 keep 안쪽이면 지금보다 가까워지지만 않게 한다 (그러지 않으면 keep_away가 회피자를 멈춰 세운다)."""
    env = (Ghost if ghost else Fast)(**env_kw)
    obs, info = env.reset(seed=seed)
    env.v_p *= m; env.v_e *= x
    path, waste, enc, esc, inside, done = 0.0, [], 0, 0, False, False
    start = float(np.linalg.norm(env.goal - env.p_e))
    while not done:
        a = model.predict(obs, deterministic=True)[0]
        p0 = env.p_p.copy()
        on = keep and (when is None or (np.linalg.norm(p0 - env.p_e) < 2.5) == (when == "near"))
        obs, _, term, trunc, info = env.step(keep_away(env, a, min(keep, env.clearance(env.p_e)) if when else keep) if on else a)
        done = term or trunc
        path += float(np.linalg.norm(env.vel_e))
        g0, g1 = np.linalg.norm(env.p_e - p0), np.linalg.norm(env.p_e - env.p_p)
        waste.append(1 - (g0 - g1) / min(env.v_p, max(g0, 1e-9)))   # 0이면 회피자 쪽으로 곧장, 1이면 거리를 전혀 못 좁힘
        if not inside and g1 < 1.5:                                 # 마주침: 1.5 안으로 들어옴 → 2.5 밖으로 벗어나거나 목표에 닿으면 빠져나감
            inside, enc = True, enc + 1
        elif inside and g1 > 2.5:
            inside, esc = False, esc + 1
    if inside and info["outcome"] == "goal":
        esc += 1
    return dict(o=info["outcome"], path=path, start=start, waste=float(np.mean(waste)), enc=enc, esc=esc, t=env.t, open=info["ep_open_frac"], cost=info["ep_cost"])


def job(a):
    name, s, k, policy, first, n, kw = a
    f = OUT / f"{name}_{s}_s{k}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    torch.set_num_threads(1)
    model = PPO.load(HERE / "runs" / SETS[s][policy] / f"seed{k}" / "model", device="cpu")
    E = [episode(model, first + i, SETS[s][3], **kw) for i in range(n)]
    f.write_text(json.dumps(E), encoding="utf-8")
    return E


def rate(E, o="goal"):
    return sum(e["o"] == o for e in E) / len(E)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(12) as pool:
        # 1) 보정: 시드 5개, 별도 맵
        J = [(f"cal_{c}", s, k, 0, CAL0, NCAL, kw) for s in SETS for k in range(5)
             for c, kw in [("none", {}), ("keep", dict(keep=0.6))] + [(f"g{m}", dict(ghost=True, m=m)) for m in GRID]]
        C = {(j[0][4:], j[1], j[2]): r for j, r in zip(J, pool.map(job, J, chunksize=1))}
        cal = {}
        for s in SETS:
            both = [(a["path"], b["path"]) for k in range(5) for a, b in zip(C["none", s, k], C["keep", s, k]) if a["o"] == b["o"] == "goal"]
            x = float(np.sum([b for _, b in both]) / np.sum([a for a, _ in both]))
            target = np.mean([rate(C["none", s, k]) for k in range(5)])
            g = [np.mean([rate(C[f"g{m}", s, k]) for k in range(5)]) for m in GRID]
            m = float(np.interp(-target, [-v for v in g], GRID))    # 추격자가 빠를수록 도달률이 낮다
            cal[s] = dict(x=x, m=m, target=float(target), grid=[float(v) for v in g], both=len(both))
            print(s, cal[s], flush=True)
        if "--cal" in sys.argv:
            sys.exit()
        # 2) 본 평가
        J = []
        for s, (_, _, seeds, _) in SETS.items():
            x, m = cal[s]["x"], cal[s]["m"]
            for name, pol, kw in (("none", 0, {}), ("keep", 0, dict(keep=0.6)), ("tight", 1, {}), ("keep_fast", 0, dict(keep=0.6, x=x)),
                                  ("ghost_none", 0, dict(ghost=True, m=m)), ("ghost_keep", 0, dict(ghost=True, m=m, keep=0.6)), ("ghost_tight", 1, dict(ghost=True, m=m)),
                                  ("ghost1_none", 0, dict(ghost=True)), ("ghost1_keep", 0, dict(ghost=True, keep=0.6))):
                J += [(name, s, k, pol, SEED0, N, kw) for k in range(seeds)]
        J.sort(key=lambda j: list(SETS).index(j[1]))
        rows = []
        for j, E in zip(J, pool.imap(job, J, chunksize=1)):
            enc = sum(e["enc"] for e in E)
            rows.append(dict(cond=j[0], set=j[1], seed=j[2], **{o: rate(E, o) for o in ("goal", "capture", "collision", "timeout")},
                             waste=float(np.mean([e["waste"] for e in E])), open=float(np.mean([e["open"] for e in E])), cost=float(np.mean([e["cost"] for e in E])),
                             enc=enc / len(E), esc=sum(e["esc"] for e in E) / max(enc, 1)))
    (HERE / "figures" / "mechanism_eval.json").write_text(json.dumps(dict(cal=cal, rows=rows), ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장", len(rows))
