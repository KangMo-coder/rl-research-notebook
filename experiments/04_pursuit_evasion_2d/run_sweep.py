"""안전 예산 B 본 학습: 4조건(예산 없음 + B 3개) x 시드 5개 = 20번, 동시에 5개씩.

이미 result.json이 있는 학습은 건너뛰므로, 중간에 끊기면 같은 명령을 다시 실행하면 된다
(돌던 중이던 학습만 처음부터 다시 한다).

실행: python run_sweep.py          (바람 없이 학습)
      python run_sweep.py --wind   (에피소드마다 바람 0~50%에서 무작위. runs/wind_* 에 저장)
      python run_sweep.py --finetune   (바람 없이 학습한 예산 없음·0.4 정책을 이어받아 100만 스텝 더.
                                        바람 속에서 → runs/ft_wind_*, 비교군으로 바람 없이 → runs/ft_calm_*)
      python run_sweep.py --no-occlusion   (장애물이 추격자의 시야를 가리지 않는 환경. 예산 없음·0.4·0.1 → runs/noocc_*)
      python run_sweep.py --slow   (느린 추격자 0.8~1.0배, 시야 차단 있음/없음 × 예산 없음·0.1 × 시드 15개
                                    → runs/slow_*, runs/slow_noocc_*. 동시에 8개, 스레드 1개씩)
"""

import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUDGETS = [None, "0.8", "0.4", "0.1"]  # None = 제약 없는 PPO
SEEDS = [0, 1, 2, 3, 4]
STEPS, FT_STEPS, LAMBDA_LR, PARALLEL = 2_000_000, 1_000_000, 5, 5


def job(cfg):
    seed, b, wind, ft, noocc, slow = cfg
    base = run = "runs/ppo_2m" if b is None else f"runs/lag_B{b}"
    if ft:
        run = run.replace("runs/", "runs/ft_wind_" if wind else "runs/ft_calm_")
    elif wind:
        run = run.replace("runs/", "runs/wind_")
    if noocc:
        run = run.replace("runs/", "runs/noocc_")
    if slow:
        run = run.replace("runs/", "runs/slow_")
    extra = [] if b is None else ["--budget", b, "--lambda-lr", str(LAMBDA_LR)]
    if wind:
        extra += ["--wind", "0", "0.5"]
    if noocc:
        extra += ["--no-occlusion"]
    if slow:
        extra += ["--ratio", "0.8", "1.0"]
    if ft:
        extra += ["--init", base]
    d = HERE / run / f"seed{seed}"
    if (d / "result.json").exists():
        return f"{run} seed={seed} 건너뜀 (이미 완료)"
    if d.exists():
        shutil.rmtree(d)  # 끊긴 학습의 로그가 새 로그와 섞이지 않게
    d.mkdir(parents=True)
    env = dict(os.environ, OMP_NUM_THREADS="1" if slow else "2", PYTHONIOENCODING="utf-8")
    with open(d / "stdout.txt", "w", encoding="utf-8") as f:
        code = subprocess.call(
            [sys.executable, "train.py", "--seed", str(seed), "--timesteps", str(FT_STEPS if ft else STEPS), "--out", run, *extra],
            cwd=HERE, env=env, stdout=f, stderr=subprocess.STDOUT)
    return f"{run} seed={seed} 종료 코드 {code}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wind", action="store_true")
    ap.add_argument("--finetune", action="store_true")
    ap.add_argument("--no-occlusion", action="store_true")
    ap.add_argument("--slow", action="store_true")
    args = ap.parse_args()
    if args.slow:
        jobs = [(s, b, False, False, o, True) for s in range(15) for b in (None, "0.1") for o in (False, True)]
    elif args.no_occlusion:
        jobs = [(s, b, False, False, True, False) for s in SEEDS for b in (None, "0.4", "0.1")]
    elif args.finetune:
        jobs = [(s, b, w, True, False, False) for s in SEEDS for b in (None, "0.4") for w in (True, False)]
    else:
        jobs = [(s, b, args.wind, False, False, False) for s in SEEDS for b in BUDGETS]
    # 시드 0의 네 조건부터 끝나도록 순서를 잡는다
    with ThreadPoolExecutor(8 if args.slow else PARALLEL) as pool:
        for msg in pool.map(job, jobs):
            print(msg, flush=True)
