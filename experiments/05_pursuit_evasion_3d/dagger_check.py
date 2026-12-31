"""DAgger 정책, 선생님, 노출 항을 뺀 규칙, PPO 정책을 같은 새 맵 600개에서 비교한다. 실행: python dagger_check.py"""
import json, numpy as np
from pathlib import Path
from headroom import Hider
from pe3d_env import rollout
from baselines import summary
J=lambda f: json.loads(Path(f).read_text(encoding="utf-8"))
M=list(range(100000,100600))
R=lambda vis,w: rollout(Hider(vis,0.,14.,weight=w),M,pursuer_rule="search")
N=R(0.,0.)
T=J("runs/dagger/teacher.json"); D=lambda l:[J(f"runs/dagger/{l}_w{w}_s{s}.json")["final"] for w in (64,256) for s in (0,1)]
P=lambda n,k:[J(f"runs/eval/{n}{s}.json")["가림"] for s in range(k)]
sets={"hider":[R(1.,2.)],"노출 뺀 hider":[R(0.,2.)],"노출 뺀 선생님":[N],"선생님":[T],"none":D("none"),"vis":D("vis"),"all":D("all"),"PPO":P("search",3),"BC+PPO":P("search_bc",2)}
g={k:np.mean([[o["outcome"]=="goal" for o in r] for r in v],0) for k,v in sets.items()}
o={k:np.mean([[o["ep_open_frac"] for o in r] for r in v],0) for k,v in sets.items()}
I=np.random.default_rng(0).integers(0,600,(4000,600))
for k in g: print(f"{k:10s} 목표 {g[k].mean():.1%} 열린 {o[k].mean():.3f}")
for a,b in [("hider","노출 뺀 hider"),("선생님","노출 뺀 선생님"),("none","노출 뺀 선생님"),("none","선생님"),("vis","none"),("vis","선생님"),("all","none"),("none","PPO"),("none","BC+PPO"),("vis","BC+PPO")]:
    r=[]
    for x in (g,o):
        d=x[a]-x[b]; r.append((d.mean(),*np.percentile(d[I].mean(1),[2.5,97.5])))
    print(f"{a} - {b}: 목표 {r[0][0]:+.1%} ({r[0][1]:+.1%}~{r[0][2]:+.1%}) 열린 {r[1][0]:+.3f} ({r[1][1]:+.3f}~{r[1][2]:+.3f})")
