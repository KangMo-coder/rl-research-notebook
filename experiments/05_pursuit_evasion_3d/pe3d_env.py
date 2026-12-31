"""3D 추격-회피 환경 (멀티콥터, 높이맵 지형). 실험 04의 2D 환경을 3D로 옮긴 것.

2D와 맞춘 것: 2D의 길이 1 = 20 m (UNIT). 맵 크기, 한 스텝 이동 거리, 포획·목표 반경, d_min, 보상과 비용의
크기가 같은 비율이다. 다만 지형·높이·관성이 새로 들어가므로 수치를 2D와 직접 비교하지는 않는다.

3D에서 새로 생긴 선택
    높이 난다  → 지형에서 멀어 안전하지만, 추격자에게 잘 보인다
    낮게 난다  → 언덕이 시야를 가려 주지만, 지형에 가까워 안전 비용이 든다
천장(80 m)이 가장 높은 언덕(60 m)보다 높아 어느 맵이든 넘어갈 수 있다 (통과 불가능한 맵이 없다).

추격자 (규칙 기반): 보이면 회피자 위치로, 안 보이면 마지막 위치 + 마지막 속도로 외삽한 곳으로 간다.
    이것이 "chase"다. 아래 규칙은 하나씩 더한 것이다 (pursuer_rule).
    lead    보이면 회피자의 현재 속도를 보고 만나는 지점으로 간다
    match   lead + 가까워지면 상대 속도를 줄여, 회피자가 옆으로 비켜도 지나치지 않는다
    search  match + 놓치면 search_delay초 동안 외삽한 뒤, 그 지점과 목표를 잇는 길을 search_pace m/s로 오가며 찾는다
            (추격자가 목표 위치를 안다고 가정)
    모든 규칙은 앞쪽 지형을 보고 필요한 만큼 고도를 올리며, 제때 못 올라가면 수평 속도를 줄인다.
종료: goal +10 / capture(보임 + 10 m 이내) -10 / collision -10 / timeout
보상에는 안전 항이 없다. 안전은 info["cost"]로만 내보낸다.

여러 맵을 한꺼번에 계산하는 SB3 VecEnv다. 같은 맵 시드는 묶음 크기나 자리와 상관없이 같은 에피소드를 만든다.
"""

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from terrain import Terrain, make_hills
from vehicle import Multirotor

UNIT = 20.0                      # 2D 환경의 길이 1에 해당하는 거리 (m)
PURSUERS = ("chase", "lead", "match", "search")
OUTCOMES = np.array([None, "goal", "capture", "collision", "timeout"], dtype=object)

_a = np.arange(8) * (np.pi / 4)
_dirs = np.stack([np.cos(_a), np.sin(_a)], 1)
_b = np.arange(16) * (np.pi / 8)
LOOK = np.stack([np.cos(_b), np.sin(_b)], 1)                    # look_ahead가 살펴보는 방향 16개
SCAN = np.concatenate([r * _dirs for r in (10.0, 25.0, 50.0)])   # 관측: 주변 지형 높이를 보는 24곳

FAR = np.concatenate([r * LOOK for r in (75.0, 110.0, 150.0)])   # obs_look="far": 먼 지형 높이를 보는 48곳


class PursuitEvasion3D(VecEnv):
    render_mode = None

    def __init__(self, n_envs=1, seed=0, speed_ratio=(1.2, 1.5), occlusion=True, vehicle=None,
                 size=200.0, ceiling=80.0, r_cap=10.0, r_goal=10.0, d_min=12.0, dt=0.3, substeps=3,
                 max_steps=300, terrain_kw=None, start_hidden=True, pursuer_rule="chase",
                 search_delay=10.0, search_pace=10.0, obs_extra=False, w_prog=1.0, obs_look=None):
        assert pursuer_rule in PURSUERS
        self.pursuer_rule, self.search_delay, self.search_pace = pursuer_rule, search_delay, search_pace
        self.vehicle = vehicle or Multirotor()
        self.w_prog = w_prog            # 목표로 20 m 다가갈 때의 보상
        self.obs_extra = obs_extra      # 놓친 뒤 지난 시간과 마지막으로 보인 위치를 관측에 더한다
        assert obs_look in (None, "vis", "all", "far")
        self.obs_look = obs_look        # vis: 방향 16개 × 높이 2개로 가면 추격자에게 보이는가, all: 거기에 필요한 상승 높이까지, far: vis에 먼 지형 높이까지
        obs_dim = 3 * 5 + 3 + len(SCAN) + 4 * obs_extra + {None: 0, "vis": 32, "all": 64, "far": 32 + len(FAR)}[obs_look]
        super().__init__(n_envs, spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32),
                         spaces.Box(-1.0, 1.0, (self.vehicle.action_dim,), np.float32))
        self.speed_ratio, self.occlusion = speed_ratio, occlusion
        self.size, self.ceiling, self.r_cap, self.r_goal, self.d_min = size, ceiling, r_cap, r_goal, d_min
        self.dt, self.substeps, self.max_steps = dt, substeps, max_steps
        self.terrain_kw, self.start_hidden = terrain_kw or {}, start_hidden
        self.pursuer = Multirotor()          # 회피자 기체를 바꿔도 추격자는 그대로 둔다
        self.terrain = Terrain(n_envs, size)
        self.rngs = [np.random.default_rng([seed, i]) for i in range(n_envs)]
        z3, z1 = (lambda: np.zeros((n_envs, 3))), (lambda: np.zeros(n_envs))
        self.p_e, self.v_e, self.p_p, self.v_p, self.goal, self.seen, self.seen_v = (z3() for _ in range(7))
        self.ratio, self.since, self.prev_d, self.ep_cost, self.ep_los, self.ep_open, self.ep_agl, self.ep_ret = (
            z1() for _ in range(8))
        self.t = np.zeros(n_envs, dtype=np.int64)
        self.open = np.zeros(n_envs, dtype=bool)
        self.los = np.zeros(n_envs, dtype=bool)
        self._act = None

    # ------------------------------------------------------------------ 생성
    def _place(self, rng, i, x, margin, tries=64):
        """맵 i에서 x 범위 안, 지면 위 18~30 m, 지형까지 margin보다 먼 곳을 뽑는다."""
        for _ in range(20):
            p = np.stack([rng.uniform(*x, tries), rng.uniform(20, self.size - 20, tries), rng.uniform(18, 30, tries)], 1)
            idx = np.full(tries, i)
            p[:, 2] += self.terrain.height(p[:, None, :2], idx)[:, 0]
            ok = (self.terrain.clearance(p, idx) > margin) & (p[:, 2] < self.ceiling)
            if ok.any():
                return p[np.argmax(ok)]
        raise RuntimeError("출발 위치를 찾지 못했다")

    def _reset_one(self, i):
        rng = self.rngs[i]
        # 회피자는 왼쪽, 목표는 오른쪽, 추격자는 목표 쪽에서 출발해 막으러 온다 (2D와 같은 배치)
        # 추격자와 회피자는 서로 안 보이는 상태에서 출발한다. 처음부터 들키면 숨을지 말지 고를 기회가 없다
        while True:
            self.terrain.H[i] = make_hills(rng, self.size, self.terrain.grid, **self.terrain_kw)
            self.p_e[i] = self._place(rng, i, (10, 30), 16.0)
            self.goal[i] = self._place(rng, i, (170, 190), 16.0)
            self.p_p[i] = self._place(rng, i, (130, 170), 6.0)
            if not (self.start_hidden and self.terrain.line_of_sight(self.p_p[[i]], self.p_e[[i]], np.array([i]))[0]):
                break
        self.ratio[i] = rng.uniform(*self.speed_ratio)
        self.v_e[i] = self.v_p[i] = self.seen_v[i] = 0.0
        self.seen[i] = self.p_e[i]           # 추격자는 회피자의 출발 위치를 안다
        for x in (self.since, self.ep_cost, self.ep_los, self.ep_open, self.ep_agl, self.ep_ret, self.t):
            x[i] = 0
        self.prev_d[i] = np.linalg.norm(self.goal[i] - self.p_e[i])

    def reset(self, map_seeds=None):
        """map_seeds (n_envs개)를 주면 그 맵으로 시작한다 (평가용)."""
        if map_seeds is not None:
            assert len(map_seeds) == self.num_envs
            self.rngs = [np.random.default_rng([int(s), 777]) for s in map_seeds]
        for i in range(self.num_envs):
            self._reset_one(i)
        self._update_los()
        return self._obs()

    # ------------------------------------------------------------------ 한 스텝
    def _update_los(self):
        self.open = self.terrain.line_of_sight(self.p_p, self.p_e)   # 직선이 지형에 막히지 않았는가
        self.los = self.open | (not self.occlusion)                  # 추격자가 회피자를 보는가

    def look_ahead(self, look=14.0, agls=(10.0, 18.0), rows=None):
        """방향 16개로 look m 갔을 때 → (필요한 고도, 보이는 정도 0/0.5/1, 그때의 위치). 모양은 (맵, 16, 높이 수, ...). rows: 계산할 맵 번호."""
        rows = np.arange(self.num_envs) if rows is None else rows
        T, N, A, pe, pp, vp = self.terrain, len(rows), np.array(agls), self.p_e[rows], self.p_p[rows], self.v_p[rows]
        q = np.clip(pe[:, None, :2] + LOOK * look, 0, self.size)                     # (N, 16, 2)
        s = np.linspace(0, 25, 9)[None, :, None]
        ahead = (pe[:, None, None, :2] + s * LOOK[:, None]).reshape(N, -1, 2)         # 앞쪽 25 m에서 가장 높은 땅
        z = T.height(ahead, rows).reshape(N, 16, 9).max(2)[..., None] + A
        reach = pe[:, 2, None, None] + np.clip(z - pe[:, 2, None, None], -4.8, 4.8)
        reach = np.maximum(reach, T.height(q, rows)[..., None] + 5)
        pos = np.concatenate([np.broadcast_to(q[:, :, None], (N, 16, len(A), 2)), reach[..., None]], -1)
        flat, idx = pos.reshape(-1, 3), np.repeat(np.arange(N), 16 * len(A))      # 선마다 몇 번째 행인가
        p_next = pp + vp * (look / 10.0)                                       # 그때쯤 추격자가 있을 위치
        vis = sum(T.line_of_sight_many(p[idx], flat, rows[idx]).astype(float) for p in (p_next, pp)) / 2
        return z, vis.reshape(N, 16, -1), pos

    def _search_target(self, lost_t):
        """놓친 뒤 회피자가 있을 만한 곳: search_delay초 외삽한 지점과 목표 사이를 search_pace로 오간다."""
        a = self.seen + self.seen_v * np.minimum(lost_t, self.search_delay)[:, None]
        a = np.clip(a, 0, [self.size, self.size, self.ceiling])
        L = np.maximum(np.linalg.norm(self.goal - a, axis=1), 1e-9)
        s = np.maximum(lost_t - self.search_delay, 0) * self.search_pace / L
        return a + (self.goal - a) * (1 - np.abs(1 - s % 2.0))[:, None]

    def _pursuer_cmd(self):
        T = self.terrain
        see = self.los
        self.seen[see], self.seen_v[see] = self.p_e[see], self.v_e[see]
        self.since = np.where(see, 0.0, self.since + 1)
        lost_t = self.since * self.dt
        if self.pursuer_rule == "search":
            target = self._search_target(lost_t)
        else:
            target = self.seen + self.seen_v * lost_t[:, None]
        target[:, :2] = np.clip(target[:, :2], 0, self.size)
        target[:, 2] = np.clip(target[:, 2], 0, self.ceiling)

        d = target[:, :2] - self.p_p[:, :2]
        dist = np.linalg.norm(d, axis=1)
        u = d / np.maximum(dist, 1e-9)[:, None]
        v_xy, v_z = self.pursuer.v_xy * self.ratio, self.pursuer.v_z * self.ratio
        speed = np.minimum(v_xy, dist / self.dt)
        if self.pursuer_rule != "chase":
            # 보이면: 회피자 속도 + 회피자 쪽으로 다가가는 속도. 합이 최고 속도면 만나는 지점으로 가는 방향이 된다
            ve = self.v_e[:, :2]
            b = (ve * u).sum(1)
            close = np.maximum(-b + np.sqrt(np.maximum(b**2 + v_xy**2 - (ve**2).sum(1), 0)), 0)
            if self.pursuer_rule != "lead":
                close = np.minimum(close, np.sqrt(2 * 0.5 * self.pursuer.a_max * dist))   # 가속도 한계의 절반으로 멈출 수 있는 속도
            v = ve + close[:, None] * u
            n = np.linalg.norm(v, axis=1)
            u = np.where(see[:, None], v / np.maximum(n, 1e-9)[:, None], u)
            speed = np.where(see, np.minimum(n, v_xy), speed)
        # 앞쪽 40 m(목표까지가 더 가까우면 거기까지)의 지형보다 5 m 위로 지나가야 한다
        s = np.linspace(0, 1, 13)[None] * np.minimum(dist, 40.0)[:, None]
        need = T.height(self.p_p[:, None, :2] + s[..., None] * u[:, None]) + 5.0
        climb = need - self.p_p[:, 2:]
        with np.errstate(divide="ignore", invalid="ignore"):
            limit = np.where(climb > 0, np.maximum(s, 0.5) * v_z[:, None] / climb, np.inf).min(1)
        speed = np.minimum(speed, limit)
        z_des = np.maximum(target[:, 2], need.max(1))
        vz = np.clip((z_des - self.p_p[:, 2]) / self.dt, -v_z, v_z)
        return np.concatenate([u * speed[:, None], vz[:, None]], 1)

    def _bound(self, p, v):
        """맵 옆면과 천장에서 멈춘다."""
        hi = np.array([self.size, self.size, self.ceiling])
        q = np.clip(p, [0, 0, -np.inf], hi)
        v[q != p] = 0.0
        return q, v

    def step_async(self, actions):
        self._act = np.asarray(actions, dtype=np.float64)

    def _move(self):
        """두 기체를 한 스텝 움직인다. 지형에 부딪혔는지를 돌려준다."""
        T, h = self.terrain, self.dt / self.substeps
        cmd_e, cmd_p = self.vehicle.command(self._act), self._pursuer_cmd()
        crash = np.zeros(self.num_envs, dtype=bool)
        for _ in range(self.substeps):
            self.v_e = self.vehicle.step(self.v_e, cmd_e, h)
            self.p_e, self.v_e = self._bound(self.p_e + self.v_e * h, self.v_e)
            crash |= self.p_e[:, 2] <= T.height(self.p_e[:, None, :2])[:, 0]
            self.v_p = self.pursuer.step(self.v_p, cmd_p, h)
            self.p_p, self.v_p = self._bound(self.p_p + self.v_p * h, self.v_p)
            floor = T.height(self.p_p[:, None, :2])[:, 0] + 2.0     # 추격자는 지형에 부딪히지 않는다 (위로 밀어낸다)
            self.p_p[:, 2] = np.maximum(self.p_p[:, 2], floor)
        return crash

    def step_wait(self):
        T = self.terrain
        crash = self._move()
        self.t += 1
        self._update_los()

        clear = T.clearance(self.p_e)
        cost = (np.maximum(0.0, self.d_min - np.maximum(clear, 0.0)) / UNIT) ** 2
        d_goal = np.linalg.norm(self.goal - self.p_e, axis=1)
        reward = self.w_prog * (self.prev_d - d_goal) / UNIT - 0.01
        self.prev_d = d_goal
        caught = self.los & (np.linalg.norm(self.p_p - self.p_e, axis=1) < self.r_cap)
        code = np.select([crash, caught, d_goal < self.r_goal, self.t >= self.max_steps], [3, 2, 1, 4], 0)
        reward = reward + np.select([code == 1, (code == 2) | (code == 3)], [10.0, -10.0], 0.0)
        self.ep_cost += cost
        self.ep_los += self.los
        self.ep_open += self.open
        self.ep_agl += self.p_e[:, 2] - T.height(self.p_e[:, None, :2])[:, 0]
        self.ep_ret += reward

        obs, done = self._obs(), code > 0
        infos = [{"cost": c, "ep_cost": e, "outcome": None} for c, e in zip(cost.tolist(), self.ep_cost.tolist())]
        for i in np.nonzero(done)[0]:
            t = int(self.t[i])
            infos[i].update({
                "outcome": OUTCOMES[code[i]], "terminal_observation": obs[i].copy(), "TimeLimit.truncated": bool(code[i] == 4),
                "ep_los_frac": self.ep_los[i] / t, "ep_open_frac": self.ep_open[i] / t, "ep_agl_mean": self.ep_agl[i] / t,
                "episode": {"r": float(self.ep_ret[i]), "l": t, "t": 0.0}})
            self._reset_one(i)
        if done.any():
            self._update_los()
            obs[done] = self._obs(np.nonzero(done)[0])[done]
        return obs, reward.astype(np.float32), done, infos

    def _obs(self, rows=None):
        """rows를 주면 오래 걸리는 look_ahead 부분은 그 맵만 채운다 (나머지 맵의 그 칸은 0)."""
        T, L = self.terrain, 100.0
        ground = T.height(self.p_e[:, None, :2] + SCAN) - self.p_e[:, 2:]     # 주변 지면이 나보다 얼마나 높은가
        agl = self.p_e[:, 2] - T.height(self.p_e[:, None, :2])[:, 0]
        parts = [
            (self.goal - self.p_e) / L, (self.p_p - self.p_e) / L,            # 목표·추격자 상대 위치
            self.v_p / 10.0, self.v_e / 10.0, self.p_e / L,                   # 추격자·내 속도, 내 위치
            np.stack([self.los, agl / 50.0, T.clearance(self.p_e) / 20.0], 1),  # 보이는가, 지면 위 높이, 지형까지 거리
            ground / 50.0,                                                    # 주변 24곳의 지형
        ]
        if self.obs_extra:      # 추격자가 나를 마지막으로 본 곳 (처음에는 추격자가 아는 출발 위치)
            lost_t = np.where(self.los, 0.0, self.since * self.dt)
            parts += [np.minimum(lost_t / 10.0, 3.0)[:, None], np.where(self.los[:, None], 0.0, self.seen - self.p_e) / L]
        if self.obs_look:
            rows = np.arange(self.num_envs) if rows is None else rows
            z, vis, _ = self.look_ahead(rows=rows)
            x = np.zeros((self.num_envs, 64 if self.obs_look == "all" else 32))
            x[rows, :32] = vis.reshape(len(rows), -1)
            if self.obs_look == "all":
                x[rows, 32:] = (z - self.p_e[rows, 2, None, None]).reshape(len(rows), -1) / 20.0
            parts.append(x)
            if self.obs_look == "far":
                parts.append((T.height(self.p_e[:, None, :2] + FAR) - self.p_e[:, 2:]) / 50.0)
        return np.concatenate(parts, axis=1).astype(np.float32)

    # ------------------------------------------------------------------ VecEnv 필수 함수
    def close(self): pass
    def get_attr(self, name, indices=None): return [getattr(self, name)] * len(list(self._get_indices(indices)))
    def set_attr(self, name, value, indices=None): setattr(self, name, value)
    def env_method(self, name, *a, indices=None, **k): raise NotImplementedError
    def env_is_wrapped(self, cls, indices=None): return [False] * len(list(self._get_indices(indices)))


def rollout(policy, map_seeds, record=False, **env_kw):
    """맵마다 한 에피소드씩 돌린다. policy(obs, env) → 행동. 결과 dict의 목록 (맵 순서)."""
    env = PursuitEvasion3D(len(map_seeds), **env_kw)
    obs = env.reset(map_seeds)
    out, path = [None] * len(map_seeds), []
    H, goal = env.terrain.H.copy(), env.goal.copy()
    wall, found = np.zeros(len(map_seeds)), np.zeros(len(map_seeds), dtype=bool)   # 벽 5 m 안에 있던 스텝, 들킨 적이 있는가
    while any(o is None for o in out):
        if record:
            path.append((env.p_e.copy(), env.p_p.copy(), env.open.copy()))
        wall += (np.minimum(env.p_e[:, :2], env.size - env.p_e[:, :2]).min(1) < 5.0)
        found |= env.los
        obs, _, done, infos = env.step(policy(obs, env))
        for i in np.nonzero(done)[0]:
            if out[i] is None:
                f = infos[i]
                out[i] = {k: f[k] for k in ("outcome", "ep_cost", "ep_los_frac", "ep_open_frac", "ep_agl_mean")}
                out[i]["length"] = f["episode"]["l"]
                # 마지막 스텝에 처음 들킨 경우는 포획일 때뿐이다 (포획은 보여야 성립한다)
                out[i]["unseen"] = bool(not found[i] and f["outcome"] != "capture")
                out[i]["wall_frac"] = float(wall[i] / out[i]["length"])
    if record:
        for i, o in enumerate(out):
            n = o["length"]
            o.update(H=H[i], goal=goal[i], e=np.array([x[0][i] for x in path[:n]]),
                     p=np.array([x[1][i] for x in path[:n]]), open=np.array([x[2][i] for x in path[:n]]))
    return out
