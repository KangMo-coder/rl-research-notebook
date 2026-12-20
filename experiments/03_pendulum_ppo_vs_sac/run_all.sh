#!/bin/bash
# 실습 03 전체 실행: 조건 3개 × 시드 3개 = 9개를 동시에 (프로세스당 1스레드)
# SAC는 50k 스텝(RL Zoo는 20k로 충분하다고 봄), PPO는 100k 스텝
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
for s in 0 1 2; do
  python train.py --algo sac       --seeds "$s" --timesteps 50000  > "log_sac_s${s}.txt" 2>&1 &
  python train.py --algo ppo       --seeds "$s" --timesteps 100000 > "log_ppo_s${s}.txt" 2>&1 &
  python train.py --algo ppo_tuned --seeds "$s" --timesteps 100000 > "log_ppo_tuned_s${s}.txt" 2>&1 &
done
wait
grep -h "평가 보상" log_*.txt
python plot.py 2>&1 | grep -v -E "DEPRECATION|RuntimeWarning|nanmean|nanmin|nanmax|fill_between"
