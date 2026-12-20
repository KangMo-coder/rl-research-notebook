#!/bin/bash
# 실습 02 전체 실행: k=1,2,4 조건을 동시에 학습 (컨테이너 CPU 8코어 -> 조건당 2스레드)
cd "$(dirname "$0")"
for k in 1 2 4; do
  OMP_NUM_THREADS=2 python train_masked.py --stack "$k" > "log_stack${k}.txt" 2>&1 &
done
wait
grep -h -v DEPRECATION log_stack*.txt
python plot_compare.py 2>&1 | grep -v -E "DEPRECATION|RuntimeWarning|nanmean|fill_between"
