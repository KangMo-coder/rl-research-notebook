"""기체 모델. 환경에서 분리해 두어, 다른 기체로 바꿀 때 이 파일만 고치면 된다.

기체가 지켜야 할 약속은 step() 하나다: (현재 속도, 행동) → 다음 속도. 위치 적분은 환경이 한다.
질점 고정익도 속도 벡터에서 속력·상승각·진행 방향을 구할 수 있으므로 같은 약속으로 넣을 수 있다.
"""

import numpy as np


class Multirotor:
    """속도 명령을 따라가는 멀티콥터 (모터·자세는 하위 제어기가 맡는다고 본다).

    행동 (3): 수평 속도 명령 2개 + 수직 속도 명령 1개, 각각 [-1, 1]
    수평 명령은 크기가 1을 넘지 않게 줄인다. 가속도에 한계가 있어 방향을 즉시 바꾸지 못한다.
    """

    action_dim = 3

    def __init__(self, v_xy=10.0, v_z=4.0, tau=0.3, a_max=6.0):
        self.v_xy, self.v_z = v_xy, v_z    # 최대 수평·수직 속도 (m/s)
        self.tau = tau                     # 속도 응답 시간 (s)
        self.a_max = a_max                 # 최대 가속도 (m/s^2). 약 30도 기울임에 해당

    def command(self, action, scale=1.0):
        """행동 [-1,1] → 속도 명령 (m/s). scale은 기체별 속도 배율 (N,)."""
        a = np.clip(action, -1.0, 1.0)
        n = np.linalg.norm(a[:, :2], axis=1, keepdims=True)
        xy = a[:, :2] / np.maximum(n, 1.0) * self.v_xy
        return np.concatenate([xy, a[:, 2:] * self.v_z], axis=1) * np.reshape(scale, (-1, 1))

    def step(self, vel, v_cmd, dt):
        dv = (v_cmd - vel) * (1.0 - np.exp(-dt / self.tau))
        n = np.linalg.norm(dv, axis=1, keepdims=True)
        return vel + dv * np.minimum(1.0, self.a_max * dt / np.maximum(n, 1e-9))
