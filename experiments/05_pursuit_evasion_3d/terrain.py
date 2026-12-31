"""높이맵 지형: 생성, 높이 보간, 시야선, 지형까지의 거리. 여러 맵을 한꺼번에 계산한다.

높이맵 H의 모양은 (맵 수, G, G). 실제 지형 자료(DEM)도 같은 격자로 넣을 수 있다.
"""

import numpy as np

# 지형까지의 거리를 잴 때 살펴보는 주변 점: 바로 아래 + 동심원 (m)
_ang = np.arange(16) * (2 * np.pi / 16)
CLEAR_OFFSETS = np.concatenate(
    [np.zeros((1, 2))] + [r * np.stack([np.cos(_ang), np.sin(_ang)], 1) for r in (1, 2, 3, 4.5, 6, 8, 10, 12)])


def make_hills(rng, size, grid, n_hills=(10, 16), height=(35.0, 60.0), sigma=(12.0, 25.0)):
    """둥근 언덕 여러 개 중 가장 높은 값을 취한 지형. 더하지 않으므로 언덕 사이 골짜기가 메워지지 않는다."""
    n = rng.integers(n_hills[0], n_hills[1] + 1)
    c, a, s = rng.uniform(0, size, (n, 2)), rng.uniform(*height, n), rng.uniform(*sigma, n)
    xs = np.linspace(0, size, grid)
    gx = np.exp(-((xs - c[:, :1]) ** 2) / (2 * s[:, None] ** 2)) * a[:, None]
    gy = np.exp(-((xs - c[:, 1:]) ** 2) / (2 * s[:, None] ** 2))
    return (gx[:, :, None] * gy[:, None, :]).max(0)


class Terrain:
    def __init__(self, n, size=200.0, grid=101, n_ray=64):
        self.n, self.size, self.grid = n, size, grid
        self.H = np.zeros((n, grid, grid))
        self.t = (np.arange(1, n_ray + 1) / (n_ray + 1))[None, :, None]   # 시야선 위 표본 위치

    def height(self, xy, idx=None):
        """xy (M, K, 2) 위치의 지면 높이 (M, K). idx는 각 행이 쓰는 맵 번호 (기본: 0..n-1)."""
        idx = np.arange(self.n) if idx is None else idx
        q = np.clip(xy / self.size, 0, 1) * (self.grid - 1)
        i = np.minimum(q.astype(np.int64), self.grid - 2)
        f = q - i
        flat = (idx[:, None] * self.grid + i[..., 0]) * self.grid + i[..., 1]
        H, G = self.H.reshape(-1), self.grid
        fx, fy = f[..., 0], f[..., 1]
        return ((H[flat] * (1 - fy) + H[flat + 1] * fy) * (1 - fx)
                + (H[flat + G] * (1 - fy) + H[flat + G + 1] * fy) * fx)

    def line_of_sight(self, a, b, idx=None):
        """선분 a-b (M, 3)가 지면 위로만 지나가면 True."""
        p = a[:, None] + self.t * (b - a)[:, None]
        return np.all(p[..., 2] > self.height(p[..., :2], idx), axis=1)

    def line_of_sight_many(self, a, b, idx, chunk=256):
        """line_of_sight와 같은 답을 선이 많을 때 더 빨리 구한다: 조금씩 나누고, 8점만 먼저 봐서 막힌 선은 거른다."""
        out = np.empty(len(a), dtype=bool)
        for i in range(0, len(a), chunk):
            s = slice(i, i + chunk)
            A, D, I, r = a[s], b[s] - a[s], idx[s], np.ones(len(a[s]), dtype=bool)
            for t in (self.t[:, 3::8], self.t):
                k = np.nonzero(r)[0]
                p = A[k][:, None] + t * D[k][:, None]
                r[k] = np.all(p[..., 2] > self.height(p[..., :2], I[k]), axis=1)
            out[s] = r
        return out

    def clearance(self, p, idx=None):
        """지형 표면까지의 3차원 거리 (M,). 주변 12 m 안의 표본점 중 최솟값, 지면 아래면 음수."""
        xy = p[:, None, :2] + CLEAR_OFFSETS
        dz = p[:, 2:] - self.height(xy, idx)
        d = np.sqrt((CLEAR_OFFSETS**2).sum(1) + dz**2).min(1)
        return np.where(dz[:, 0] > 0, d, -d)
