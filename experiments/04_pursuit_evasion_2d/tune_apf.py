"""추격자 척력 APF의 세기·작용 거리를 고른다. 평가 맵(seed 100000~)이 아닌 별도 맵(seed 1000~)을 쓴다."""
from itertools import product
from multiprocessing import Pool

from analyze import rollout
from sanity import apf_pursuer


def job(p):
    trs = [rollout(lambda env, obs: apf_pursuer(env, *p), s) for s in range(1000, 1200)]
    return p, {k: sum(t["outcome"] == k for t in trs) / len(trs) for k in ("goal", "capture", "collision", "timeout")}


if __name__ == "__main__":
    with Pool(12) as pool:
        for p, r in sorted(pool.imap_unordered(job, product([0.1, 0.3, 1.0, 3.0], [2.0, 3.0, 5.0])), key=lambda x: -x[1]["goal"]):
            print(p, r)
