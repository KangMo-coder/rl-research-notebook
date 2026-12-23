"""안전 예산 B 본 학습: B 3개 x 시드 3개 = 9번, 동시에 5개씩.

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
BUDGETS = ["0.8", "0.4", "0.1"]
SEEDS = [0, 1, 2]
STEPS, LAMBDA_LR, PARALLEL = 2_000_000, 5, 5


def job(cfg):
    seed, b = cfg
    run = f"runs/lag_B{b}"
    d = HERE / run / f"seed{seed}"
    if (d / "result.json").exists():
        return f"B={b} seed={seed} 건너뜀 (이미 완료)"
    if d.exists():
        shutil.rmtree(d)  # 끊긴 학습의 로그가 새 로그와 섞이지 않게
    d.mkdir(parents=True)
    env = dict(os.environ, OMP_NUM_THREADS="2", PYTHONIOENCODING="utf-8")
    with open(d / "stdout.txt", "w", encoding="utf-8") as f:
        code = subprocess.call(
            [sys.executable, "train.py", "--seed", str(seed), "--timesteps", str(STEPS), "--budget", b,
             "--lambda-lr", str(LAMBDA_LR), "--out", run],
            cwd=HERE, env=env, stdout=f, stderr=subprocess.STDOUT)
    return f"B={b} seed={seed} 종료 코드 {code}"


if __name__ == "__main__":
    # 시드 0의 세 예산부터 끝나도록 순서를 잡는다
    with ThreadPoolExecutor(PARALLEL) as pool:
        for msg in pool.map(job, [(s, b) for s in SEEDS for b in BUDGETS]):
            print(msg, flush=True)
