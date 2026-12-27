"""2D 추격-회피 환경 (연구 주제의 축소판)

연구 질문(RQ1)의 2D 버전:
    안전 예산 B를 바꾸면, 회피자가 장애물 뒤에 숨는(시야선을 끊는) 정도가 달라지는가?

정의서(Safety-Budgeted Terrain-Aware Evasion)와의 대응
    3D 지형(height map)      → 2D 원형 장애물
    지형이 시야선을 가림      → 장애물이 시야선을 가림 (선분-원 교차)
    지형 여유 d_t            → 가장 가까운 장애물까지의 거리(clearance)
    안전 비용 c_t            → [max(0, d_min - d_t)]^2  (정의서 7.1과 같은 식)

세계
    - 10 x 10 정사각형. 원형 장애물 몇 개를 무작위로 배치한다.
    - 회피자(학습 대상): 시작점 → 목표점. 매 스텝 속도 명령 (2D 연속 행동).
    - 추격자(규칙 기반, 학습 안 함):
        시야선이 열려 있으면  → 회피자 위치로 곧장 간다 (pure pursuit)
        시야선이 막혀 있으면  → 마지막으로 본 위치 + 마지막 속도로 외삽한 위치로 간다
                                x̂(t+k) = x(t) + v(t)·k   (정의서 7.1, 멈추지 않는다)
      추격자 속도는 회피자의 1.2~1.5배에서 에피소드마다 무작위 (정의서: 컨트롤러 허점 익스플로잇 방지)
    - 관측 비대칭: 회피자는 추격자 상태를 항상 안다. 추격자만 시야선 제약을 받는다 (정의서 Q4).

종료
    goal      목표점 반경 안에 도착          보상 +10
    capture   시야선이 열려 있고 거리 < r_cap  보상 -10   (둘 다 만족해야 포획, 정의서 7.1)
    collision 회피자가 장애물 안으로 들어감   보상 -10
    timeout   max_steps 초과 (truncated)

보상에는 안전 항을 넣지 않는다. 안전은 info["cost"]로만 내보내고,
나중에 제약(CMDP)으로만 다룬다. (QuasiNav처럼 보상과 제약에 두 번 넣지 않기 위해)
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class PursuitEvasion2D(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        size: float = 10.0,
        n_obstacles: tuple[int, int] = (5, 8),
        obstacle_radius: tuple[float, float] = (0.6, 1.4),
        evader_speed: float = 0.15,          # 한 스텝에 이동하는 최대 거리
        speed_ratio: tuple[float, float] = (1.2, 1.5),
        capture_radius: float = 0.5,
        goal_radius: float = 0.5,
        d_min: float = 0.6,                  # 이 거리보다 장애물에 가까우면 안전 비용 발생
        n_rays: int = 16,
        ray_max: float = 3.0,
        max_steps: int = 300,
        wind: float | tuple[float, float] = 0.0,  # 회피자를 미는 외란의 세기 (축별 표준편차, evader_speed 대비 비율).
                                             # (lo, hi)를 주면 에피소드마다 그 범위에서 무작위로 뽑는다
        wind_corr: float = 0.9,              # 외란의 스텝 간 상관 (0이면 매 스텝 독립)
        occlusion: bool = True,              # False면 장애물이 추격자의 시야를 가리지 않는다 (정의서 Phase 3).
                                             # 장애물에 부딪히는 것과 추격자의 우회는 그대로다
    ):
        super().__init__()
        self.size = size
        self.n_obstacles = n_obstacles
        self.obstacle_radius = obstacle_radius
        self.v_e = evader_speed
        self.speed_ratio = speed_ratio
        self.r_cap = capture_radius
        self.r_goal = goal_radius
        self.d_min = d_min
        self.n_rays = n_rays
        self.ray_max = ray_max
        self.max_steps = max_steps
        self.wind_range = tuple(wind) if np.ndim(wind) else None
        self.wind = self.wind_range[1] if self.wind_range else wind
        self.wind_corr = wind_corr
        self.wind_rng = None
        self.occlusion = occlusion

        angles = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
        self.ray_dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)

        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        # 관측 구성은 _obs() 참고
        obs_dim = 2 + 2 + 2 + 2 + 2 + 1 + n_rays
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

    # ------------------------------------------------------------------ 기하
    def clearance(self, p: np.ndarray) -> float:
        """p에서 가장 가까운 장애물 표면까지의 거리. 음수면 장애물 안."""
        d = np.linalg.norm(self.obs_c - p, axis=1) - self.obs_r
        return float(d.min())

    def line_of_sight(self, a: np.ndarray, b: np.ndarray) -> bool:
        """선분 a-b가 어떤 원과도 닿지 않으면 True (서로 보인다)."""
        ab = b - a
        L2 = float(ab @ ab)
        if L2 < 1e-12:
            return True
        t = np.clip(((self.obs_c - a) @ ab) / L2, 0.0, 1.0)      # 각 원 중심에서 선분 위 가장 가까운 점
        closest = a + t[:, None] * ab
        dist = np.linalg.norm(self.obs_c - closest, axis=1)
        return bool(np.all(dist > self.obs_r))

    def _rays(self, p: np.ndarray) -> np.ndarray:
        """p에서 n_rays 방향으로 쏜 광선이 장애물이나 벽에 닿는 거리 (ray_max로 자름)."""
        out = np.full(self.n_rays, self.ray_max)
        for i, d in enumerate(self.ray_dirs):
            # 원과의 교차: |p + s d - c| = r 의 가장 작은 양수 s
            oc = p - self.obs_c
            b = oc @ d
            c = np.sum(oc * oc, axis=1) - self.obs_r**2
            disc = b * b - c
            ok = disc >= 0
            if np.any(ok):
                s = -b[ok] - np.sqrt(disc[ok])
                s = s[s >= 0]
                if s.size:
                    out[i] = min(out[i], s.min())
            # 벽과의 교차
            for k in range(2):
                if d[k] > 1e-9:
                    out[i] = min(out[i], (self.size - p[k]) / d[k])
                elif d[k] < -1e-9:
                    out[i] = min(out[i], -p[k] / d[k])
        return out

    def _build_grid(self, res: float = 0.25, margin: float = 0.15):
        """추격자 경로 탐색용 점유 격자. 장애물을 margin만큼 부풀린다."""
        n = int(round(self.size / res))
        xs = (np.arange(n) + 0.5) * res
        gx, gy = np.meshgrid(xs, xs, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
        d = np.linalg.norm(pts[:, None, :] - self.obs_c[None], axis=2) - self.obs_r[None]
        self.grid_free = (d.min(axis=1) > margin).reshape(n, n)
        self.grid_res, self.grid_n = res, n
        self._field_cache = {}

    def _cell(self, p):
        i = np.clip((p / self.grid_res).astype(int), 0, self.grid_n - 1)
        return int(i[0]), int(i[1])

    def _field(self, g: tuple[int, int]) -> dict:
        """목표 칸 g에서 거꾸로 BFS(8방향). 각 칸에서 g로 가는 다음 칸을 기록한다.
        같은 목표 칸은 에피소드 안에서 여러 번 나오므로 캐시한다."""
        if g in self._field_cache:
            return self._field_cache[g]
        from collections import deque
        n, free = self.grid_n, self.grid_free
        nxt = {g: None}
        q = deque([g])
        while q:
            c = q.popleft()
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    nb = (c[0] + di, c[1] + dj)
                    if (di or dj) and 0 <= nb[0] < n and 0 <= nb[1] < n and free[nb] and nb not in nxt:
                        nxt[nb] = c
                        q.append(nb)
        self._field_cache[g] = nxt
        return nxt

    def _plan(self, start: np.ndarray, goal: np.ndarray) -> np.ndarray | None:
        """격자 경로로 start→goal을 찾아, 다음에 향할 웨이포인트를 돌려준다. 길이 없으면 None."""
        free = self.grid_free
        s, g = self._cell(start), self._cell(goal)
        if not free[g]:                      # 목표 칸이 막혀 있으면 가장 가까운 빈 칸으로
            fi, fj = np.nonzero(free)
            k = np.argmin((fi - g[0]) ** 2 + (fj - g[1]) ** 2)
            g = (int(fi[k]), int(fj[k]))
        nxt = self._field(g)
        if s not in nxt:
            return None
        path = [s]
        while nxt[path[-1]] is not None and len(path) < 16:
            path.append(nxt[path[-1]])
        # 지금 위치에서 직선으로 보이는 가장 먼 경로점을 고른다 (경로를 매끄럽게)
        pts = (np.array(path) + 0.5) * self.grid_res
        for k in range(len(pts) - 1, 0, -1):
            if self.line_of_sight(start, pts[k]):
                return pts[k]
        return pts[min(1, len(pts) - 1)]

    def _push_out(self, p: np.ndarray) -> np.ndarray:
        """추격자용: 장애물 안으로 들어가면 표면 밖으로 밀어낸다 (벽을 따라 미끄러지는 효과)."""
        for c, r in zip(self.obs_c, self.obs_r):
            v = p - c
            n = np.linalg.norm(v)
            if n < r + 1e-3:
                p = c + v / max(n, 1e-6) * (r + 1e-3)
        return np.clip(p, 0.0, self.size)

    # ------------------------------------------------------------------ 생성
    def _sample_world(self):
        rng = self.np_random
        for _ in range(1000):
            n = rng.integers(self.n_obstacles[0], self.n_obstacles[1] + 1)
            c = rng.uniform(1.5, self.size - 1.5, size=(n, 2))
            r = rng.uniform(*self.obstacle_radius, size=n)
            # 시작은 왼쪽 띠, 목표는 오른쪽 띠 → 반드시 맵을 가로질러야 한다
            start = np.array([rng.uniform(0.5, 1.5), rng.uniform(1.0, self.size - 1.0)])
            goal = np.array([rng.uniform(self.size - 1.5, self.size - 0.5), rng.uniform(1.0, self.size - 1.0)])
            # 추격자는 목표 쪽(오른쪽)에서 출발해 회피자를 막으러 온다
            pursuer = np.array([rng.uniform(6.5, 8.5), rng.uniform(1.0, self.size - 1.0)])
            self.obs_c, self.obs_r = c, r
            if (
                self.clearance(start) > 0.8
                and self.clearance(goal) > 0.8
                and self.clearance(pursuer) > 0.3
                and np.linalg.norm(pursuer - start) > 5.0
            ):
                self._build_grid()
                # 시작에서 목표까지 실제로 갈 수 있는 맵만 쓴다 (풀 수 없는 에피소드 배제, 정의서 7.4)
                if self._plan(start, goal) is not None and self._plan(pursuer, start) is not None:
                    return start, goal, pursuer
        raise RuntimeError("맵 생성 실패")

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.p_e, self.goal, self.p_p = self._sample_world()
        self.vel_e = np.zeros(2)
        self.vel_p = np.zeros(2)
        if self.wind_range or self.wind > 0:
            # 맵 난수와 분리한다 → 같은 시드면 정책과 세기가 달라도 같은 맵, 같은 모양의 바람
            # 시드 없이 reset하면(학습 중) 난수를 이어서 쓴다 → 첫 reset의 시드만으로 학습 전체가 재현된다
            if seed is not None or self.wind_rng is None:
                self.wind_rng = np.random.default_rng(None if seed is None else [seed, 1])
            self.w = self.wind_rng.standard_normal(2)
            if self.wind_range:
                self.wind = self.wind_rng.uniform(*self.wind_range)
        self.v_p = self.v_e * self.np_random.uniform(*self.speed_ratio)
        # 처음에는 추격자가 회피자 시작 위치를 안다고 둔다
        self.last_seen = self.p_e.copy()
        self.last_seen_vel = np.zeros(2)
        self.steps_since_seen = 0
        self.t = 0
        self.ep_cost = 0.0        # 에피소드 누적 안전 비용 (CMDP 제약의 대상)
        self.ep_los = 0           # 시야선이 열려 있던 스텝 수 (노출 시간)
        self.ep_open = 0          # 추격자와의 직선이 장애물에 막히지 않은 스텝 수 (occlusion=True면 ep_los와 같다)
        self._update_los()
        self.prev_goal_dist = float(np.linalg.norm(self.goal - self.p_e))
        return self._obs(), self._info(cost=0.0, outcome=None)

    def _update_los(self):
        self.open = self.line_of_sight(self.p_p, self.p_e)   # 직선이 장애물에 막히지 않았는가 (기하)
        self.los = self.open or not self.occlusion           # 추격자가 회피자를 보는가

    def _pursuer_step(self):
        if self.los:
            self.last_seen = self.p_e.copy()
            self.last_seen_vel = self.vel_e.copy()
            self.steps_since_seen = 0
            target = self.p_e
        else:
            self.steps_since_seen += 1
            target = self.last_seen + self.last_seen_vel * self.steps_since_seen
            target = np.clip(target, 0.0, self.size)
        # 목표까지 직선이 장애물에 막히면 격자 경로를 따라간다 (장애물에 걸려 멈추지 않도록)
        if not self.line_of_sight(self.p_p, target):
            wp = self._plan(self.p_p, target)
            if wp is not None:
                target = wp
        d = target - self.p_p
        n = np.linalg.norm(d)
        step = d / n * min(self.v_p, n) if n > 1e-9 else np.zeros(2)
        new_p = self._push_out(self.p_p + step)
        self.vel_p = new_p - self.p_p
        self.p_p = new_p

    def step(self, action):
        a = np.asarray(action, dtype=np.float64)
        n = np.linalg.norm(a)
        if n > 1.0:
            a = a / n
        move = a * self.v_e
        if self.wind > 0:
            move = move + self.wind * self.v_e * self.w
            self.w = self.wind_corr * self.w + np.sqrt(1 - self.wind_corr**2) * self.wind_rng.standard_normal(2)
        new_p = np.clip(self.p_e + move, 0.0, self.size)
        self.vel_e = new_p - self.p_e
        self.p_e = new_p

        self._pursuer_step()
        self.t += 1
        self._update_los()

        clear = self.clearance(self.p_e)
        cost = max(0.0, self.d_min - clear) ** 2
        self.ep_cost += cost
        self.ep_los += int(self.los)
        self.ep_open += int(self.open)
        goal_dist = float(np.linalg.norm(self.goal - self.p_e))
        reward = (self.prev_goal_dist - goal_dist) - 0.01   # 목표에 가까워진 만큼 + 시간 벌점
        self.prev_goal_dist = goal_dist

        outcome = None
        if clear < 0:
            outcome, reward = "collision", reward - 10.0
        elif self.los and np.linalg.norm(self.p_p - self.p_e) < self.r_cap:
            outcome, reward = "capture", reward - 10.0
        elif goal_dist < self.r_goal:
            outcome, reward = "goal", reward + 10.0
        terminated = outcome is not None
        truncated = (not terminated) and self.t >= self.max_steps
        if truncated:
            outcome = "timeout"
        return self._obs(), float(reward), terminated, truncated, self._info(cost, outcome, clear)

    def _obs(self) -> np.ndarray:
        L = self.size
        return np.concatenate([
            (self.goal - self.p_e) / L,          # 목표까지 (2)
            (self.p_p - self.p_e) / L,           # 추격자 상대 위치 (2)
            self.vel_p / self.v_e,               # 추격자 속도 (2)
            self.vel_e / self.v_e,               # 내 속도 (2)
            self.p_e / L,                        # 내 절대 위치, 벽 인식용 (2)
            [1.0 if self.los else 0.0],          # 지금 추격자에게 보이는가 (1)
            self._rays(self.p_e) / self.ray_max, # 주변 장애물 거리 (n_rays)
        ]).astype(np.float32)

    def _info(self, cost, outcome, clear=None):
        return {
            "cost": cost,
            "los": self.los,
            "clearance": self.clearance(self.p_e) if clear is None else clear,
            "outcome": outcome,
            "ep_cost": self.ep_cost,
            "ep_los_frac": self.ep_los / max(self.t, 1),
            "ep_open_frac": self.ep_open / max(self.t, 1),
        }
