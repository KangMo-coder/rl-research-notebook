"""안전 예산 B 본 학습: 4조건(예산 없음 + B 3개) x 시드 5개 = 20번, 동시에 5개씩.

이미 result.json이 있는 학습은 건너뛰므로, 중간에 끊기면 같은 명령을 다시 실행하면 된다
(돌던 중이던 학습만 처음부터 다시 한다).

실행: python run_sweep.py
"""

import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUDGETS = [None, "0.8", "0.4", "0.1"]  # None = 제약 없는 PPO
SEEDS = [0, 1, 2, 3, 4]
STEPS, LAMBDA_LR, PARALLEL = 2_000_000, 5, 5


def job(cfg):
    seed, b = cfg
    run = "runs/ppo_2m" if b is None else f"runs/lag_B{b}"
    extra = [] if b is None else ["--budget", b, "--lambda-lr", str(LAMBDA_LR)]
    d = HERE / run / f"seed{seed}"
    if (d / "result.json").exists():
        return f"B={b} seed={seed} 건너뜀 (이미 완료)"
    if d.exists():
        shutil.rmtree(d)  # 끊긴 학습의 로그가 새 로그와 섞이지 않게
    d.mkdir(parents=True)
    env = dict(os.environ, OMP_NUM_THREADS="2", PYTHONIOENCODING="utf-8")
    with open(d / "stdout.txt", "w", encoding="utf-8") as f:
        code = subprocess.call(
            [sys.executable, "train.py", "--seed", str(seed), "--timesteps", str(STEPS), "--out", run, *extra],
            cwd=HERE, env=env, stdout=f, stderr=subprocess.STDOUT)
    return f"B={b} seed={seed} 종료 코드 {code}"


if __name__ == "__main__":
    # 시드 0의 네 조건부터 끝나도록 순서를 잡는다
    with ThreadPoolExecutor(PARALLEL) as pool:
        for msg in pool.map(job, [(s, b) for s in SEEDS for b in BUDGETS]):
            print(msg, flush=True)
