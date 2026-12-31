"""3D 환경 검증. 실행: python test_env.py"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04_pursuit_evasion_2d"))  # lag_ppo 재사용
from pe3d_env import PursuitEvasion3D, rollout
from terrain import Terrain, make_hills
from vehicle import Multirotor

rng = np.random.default_rng(0)

# 1) 시야선: 능선 너머는 가려지고, 능선 위로 올라가면 보인다
T = Terrain(1)
xs = np.linspace(0, 200, 101)
T.H[0] = (40 * np.exp(-((xs - 100) ** 2) / (2 * 15**2)))[:, None]
P = lambda *p: np.array([p], float)
assert not T.line_of_sight(P(40, 100, 10), P(160, 100, 10))[0]
assert T.line_of_sight(P(40, 100, 10), P(40, 180, 10))[0]          # 같은 쪽
assert T.line_of_sight(P(40, 100, 60), P(160, 100, 60))[0]         # 능선 위
assert not T.line_of_sight(P(40, 100, 60), P(130, 100, 14))[0]     # 한쪽만 높아도 능선 바로 뒤는 가려진다
print("1) 시야선 기본 통과")

# 2) 무작위 맵: 표본 64개 시야선과 2,000개 시야선 비교, 지형 거리와 촘촘한 전수 계산 비교
N = 400
T, F = Terrain(N), Terrain(N, n_ray=2000)
for i in range(N):
    T.H[i] = F.H[i] = make_hills(rng, 200, 101)
assert T.H.max() <= 60 + 1e-9 and T.H.min() >= 0
a, b = (np.c_[rng.uniform(5, 195, (N, 2)), rng.uniform(5, 30, N)] for _ in range(2))
for p in (a, b):
    p[:, 2] += T.height(p[:, None, :2])[:, 0]
l1, l2 = T.line_of_sight(a, b), F.line_of_sight(a, b)
print(f"2) 시야선 일치 {np.mean(l1 == l2):.3%} (열림 비율 {l2.mean():.2f})", end=", ")
assert np.mean(l1 == l2) > 0.98
g = np.arange(-16, 16.01, 0.25)
off = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
p = np.c_[rng.uniform(20, 180, (N, 2)), rng.uniform(0.5, 14, N)]
p[:, 2] += T.height(p[:, None, :2])[:, 0]
ref = np.sqrt((off**2).sum(1) + (p[:, 2:] - T.height(p[:, None, :2] + off)) ** 2).min(1)
err = T.clearance(p) - ref
print(f"지형 거리 오차 평균 {err.mean():.3f} m, 최대 {np.abs(err).max():.3f} m")
assert np.abs(err).max() < 0.5

# 3) 기체: 속도·가속도 한계
m, v = Multirotor(), np.zeros((1, 3))
c = m.command(np.array([[1.0, 1.0, 1.0]]))
assert np.isclose(np.linalg.norm(c[0, :2]), 10) and c[0, 2] == 4
for _ in range(60):
    w = m.step(v, c, 0.1)
    assert np.linalg.norm(w - v) <= 0.6 + 1e-9
    v = w
assert np.allclose(v, c, atol=1e-2)
print("3) 기체 속도·가속도 한계 통과")

# 4) 재현성: 같은 맵 시드는 묶음 크기와 자리에 상관없이 같은 결과
def wander(obs, env):
    return np.c_[np.full((len(obs), 1), 0.8), 0.5 * np.sin(20 * obs[:, 12:13]), 0.2 - obs[:, 16:17]]
A = rollout(wander, list(range(20)))
B = rollout(wander, list(range(12, 5, -1)))
assert all(A[s] == B[k] for k, s in enumerate(range(12, 5, -1)))
print("4) 재현성 통과")

# 5) 추격자: 시야 가림이 꺼져 있으면 제자리에 있는 회피자를 모든 맵에서 잡는다 (언덕에 걸리지 않는다)
still = lambda obs, env: np.zeros((len(obs), 3))
R = rollout(still, list(range(300)), occlusion=False)
assert all(o["outcome"] == "capture" for o in R)
assert all(o["ep_los_frac"] == 1.0 for o in R) and any(o["ep_open_frac"] < 1 for o in R)
print(f"5) 추격자 300/300 포획, 가장 오래 걸린 맵 {max(o['length'] for o in R)}스텝")

for rule in ("lead", "match", "search"):
    R = rollout(still, list(range(300)), occlusion=False, pursuer_rule=rule)
    assert all(o["outcome"] == "capture" for o in R)
# 평지에서 회피자가 옆으로 달릴 때: match는 만나는 지점으로 가므로 chase보다 먼저 잡는다
def flat(rule):
    e = PursuitEvasion3D(1, occlusion=False, pursuer_rule=rule); e.reset([0])
    e.terrain.H[:] = 0; e.goal[:] = [190, 190, 20]; e.ratio[:] = 1.3
    e.p_e[:] = [60, 10, 20]; e.p_p[:] = [140, 60, 20]; e.v_e[:] = 0; e._update_los()
    for t in range(200):
        i = e.step(np.array([[0.0, 1.0, 0.0]]))[3][0]
        if i["outcome"]:
            return i["outcome"], t
a, b = flat("chase"), flat("match")
assert a[0] == b[0] == "capture" and b[1] < a[1], (a, b)
# search: 한 번도 못 봐도 출발 위치에 머물지 않고 목표까지 갔다가 되돌아온다
e = PursuitEvasion3D(1, pursuer_rule="search"); e.reset([0])
S = np.array([e._search_target(np.array([t]))[0] for t in np.arange(0, 60, 0.3)])
assert np.allclose(S[0], e.p_e[0]) and np.linalg.norm(S - e.goal[0], axis=1).min() < 3
assert np.linalg.norm(np.diff(S, axis=0), axis=1).max() <= 3 + 1e-6
print("   새 추격자 규칙 통과 (chase", a[1], "스텝, match", b[1], "스텝)")

# 추가 관측: 앞의 42개는 그대로이고, 뒤 4개는 놓친 시간과 마지막으로 보인 위치다
E = [PursuitEvasion3D(8, pursuer_rule="search", obs_extra=x) for x in (False, True)]
O = [e.reset(list(range(8))) for e in E]
for _ in range(30):
    act = rng.uniform(-1, 1, (8, 3))
    O = [e.step(act)[0] for e in E]
    e = E[1]
    assert np.array_equal(O[0], O[1][:, :42]) and O[1].shape == (8, 46)
    assert np.all(O[1][e.los, 42:] == 0)
    h = ~e.los
    assert np.allclose(O[1][h, 43:] * 100, (e.seen - e.p_e)[h], atol=1e-3) and np.allclose(O[1][h, 42], np.minimum(e.since[h] * 0.03, 3))
print("   추가 관측 통과")

# 방향별 노출 관측: 앞의 42개는 그대로이고, 뒤는 그 자리에 직접 그은 시야선과 같다
E = [PursuitEvasion3D(8, pursuer_rule="search", obs_look=x) for x in (None, "vis", "all")]
O = [e.reset(list(range(8))) for e in E]
n_vis = 0
for _ in range(20):
    act = rng.uniform(-1, 1, (8, 3))
    O = [e.step(act)[0] for e in E]
    e = E[1]
    assert O[1].shape == (8, 74) and O[2].shape == (8, 106)
    assert np.array_equal(O[0], O[1][:, :42]) and np.array_equal(O[1], O[2][:, :74])
    z, vis, pos = e.look_ahead()
    for d, h in ((0, 0), (5, 1), (11, 0)):
        a = np.pi / 8 * d
        xy = np.clip(e.p_e[:, :2] + 14 * np.array([np.cos(a), np.sin(a)]), 0, 200)
        assert np.allclose(pos[:, d, h, :2], xy)
        want = (e.terrain.line_of_sight(e.p_p, pos[:, d, h]) * 1.0 + e.terrain.line_of_sight(e.p_p + 1.4 * e.v_p, pos[:, d, h])) / 2
        assert np.allclose(O[1][:, 42 + 2 * d + h], want)
        n_vis += want.sum()
assert n_vis > 0
print("   방향별 노출 관측 통과")

# 먼 지형 관측: 앞의 74개는 vis와 같고, 뒤 48개는 75/110/150 m 떨어진 곳의 땅 높이다
E = [PursuitEvasion3D(8, pursuer_rule="search", obs_look=x) for x in ("vis", "far")]
O = [e.reset(list(range(8))) for e in E]
for _ in range(20):
    act = rng.uniform(-1, 1, (8, 3))
    O = [e.step(act)[0] for e in E]
    e = E[1]
    assert O[1].shape == (8, 122) and np.array_equal(O[0], O[1][:, :74])
    for k, (r, d) in enumerate((r, d) for r in (75, 110, 150) for d in range(16)):
        xy = np.clip(e.p_e[:, :2] + r * np.array([np.cos(np.pi / 8 * d), np.sin(np.pi / 8 * d)]), 0, 200)
        assert np.allclose(O[1][:, 74 + k], (e.terrain.height(xy[:, None])[:, 0] - e.p_e[:, 2]) / 50, atol=1e-5)
print("   먼 지형 관측 통과")

# 6) 종료 처리: 끝난 자리만 새로 시작하고, 마지막 관측과 시간초과 표시가 맞다
env = PursuitEvasion3D(16, seed=3, max_steps=25)
env.reset()
n_done = n_to = 0
for _ in range(120):
    before, t = env.goal.copy(), env.t.copy()
    obs, r, done, info = env.step(np.random.default_rng(1).uniform(-1, 1, (16, 3)))
    assert np.isfinite(obs).all() and np.isfinite(r).all()
    assert (env.terrain.height(env.p_p[:, None, :2])[:, 0] < env.p_p[:, 2]).all()
    for i in range(16):
        if done[i]:
            n_done += 1
            to = info[i]["TimeLimit.truncated"]
            n_to += to
            assert to == (info[i]["outcome"] == "timeout") and env.t[i] == 0
            assert not np.array_equal(info[i]["terminal_observation"], obs[i])
        else:
            assert env.t[i] == t[i] + 1 and np.array_equal(before[i], env.goal[i])
assert n_done and n_to
print(f"6) 종료 처리 통과 (종료 {n_done}회, 시간초과 {n_to}회)")

# 7) 안전 비용 식: 능선 옆에서 직접 계산한 값과 같다
env = PursuitEvasion3D(1); env.reset([0])
env.terrain.H[:] = 0; env.p_e[:] = [50, 50, 6]; env.v_e[:] = 0; env.p_p[:] = [150, 150, 40]
_, _, _, info = env.step(np.zeros((1, 3)))
assert np.isclose(info[0]["cost"], (6 / 20) ** 2)
print("7) 안전 비용 통과")

# 8) Lagrangian PPO 연결: 예산이 없으면 원래 PPO와 같고, B=0이면 λ가 커진다
import torch as th
from stable_baselines3 import PPO
from lag_ppo import LagrangianPPO
th.set_num_threads(2)
kw = dict(seed=0, n_steps=64, batch_size=256, device="cpu")
mk = lambda: PursuitEvasion3D(32, seed=0, max_steps=40)
M = []
for cls, extra in ((PPO, {}), (LagrangianPPO, {}), (LagrangianPPO, {"budget": 0.0})):
    M.append(cls("MlpPolicy", mk(), **kw, **extra).learn(64 * 32 * 3))  # 난수가 섞이지 않게 만들자마자 학습한다
W = [list(m.policy.state_dict().values()) for m in M]
assert all(th.equal(x, y) for x, y in zip(W[0], W[1])) and M[2].lam > 0
print(f"8) Lagrangian PPO 연결 통과 (B=0에서 λ={M[2].lam:.3f})")

for n in (32, 128):
    env = PursuitEvasion3D(n); env.reset(); act = rng.uniform(-1, 1, (n, 3)); t0 = time.time(); k = 0
    while time.time() - t0 < 3:
        env.step(act); k += n
    print(f"속도 (환경만, {n}개): {k / 3:,.0f} 스텝/초")
