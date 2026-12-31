# RL Research Notebook

강화학습을 직접 실험하면서 배운 것을 기록하는 연구 노트입니다.
목표는 **비전 기반 정책 학습(vision-based policy learning)과 드론·로봇 제어**로 연구를 확장하는 것입니다.

> A research log of reinforcement learning experiments — from basics toward vision-based policy learning for drones and robots.
> Every experiment follows: **hypothesis → experiment (multiple seeds) → result → interpretation & limitations.**

## 실험 목록

| # | 주제 | 질문 | 핵심 결과 |
|---|---|---|---|
| [01](experiments/01_ppo_cartpole/README.md) | PPO 기초 (CartPole) | PPO는 어떻게 배우고, clip_range는 학습을 어떻게 바꾸나? | clip 0.05는 느리지만 매끄럽고, 0.5는 초반에 빠르지만 불안정. 0.2가 균형 |
| [01-b](experiments/01_ppo_cartpole/README.md) | 관측 가림 강건성 | 학습된 정책은 어떤 센서가 고장 나면 가장 크게 무너지나? | 카트 위치를 가리면 영향 없음, **막대 각속도를 가리면 500점 → 10점** |
| [02](experiments/02_pomdp_framestack/README.md) | 부분 관측 (POMDP) | 각속도 센서 없이 최근 관측을 쌓아 주면 다시 배울 수 있나? | 쌓지 않으면 365점, **4개 쌓으면 500점** (대신 학습이 4~5배 느림) |
| [03](experiments/03_pendulum_ppo_vs_sac/README.md) | PPO vs SAC (Pendulum, 연속 행동) | off-policy는 정말 적은 스텝으로 배우나? PPO의 실패는 알고리즘 탓인가 설정 탓인가? | SAC는 **5천 스텝**, 튜닝 PPO는 3만 9천 스텝. 기본값 PPO는 실패. 단, 실제 학습 시간은 SAC가 10배 이상 김 |
| [04](experiments/04_pursuit_evasion_2d/README.md) | 2D 추격-회피 + 안전 예산 (Lagrangian PPO) | 안전 예산을 조이면 장애물 뒤에 숨는 행동이 달라지나? | 예산을 조일수록 노출 비율 **0.41 → 0.49**로 증가, 충돌 4.9 → 0.1%, 포획 63.9 → 76.6% (시드 5개) |
| [05](experiments/05_pursuit_evasion_3d/README.md) | 3D 지형 추격-회피 (멀티콥터) | 숨기가 필요한 3D 환경을 만들고, 그 환경에서 정책을 학습시킬 수 있나? | 추격자를 고쳐 **가려져야만 성공하는 환경**을 만들고, 도달률을 **3.3 → 23.1%**로 올림 (규칙 기반 12.8%). 대신 충돌 증가, 예산 비교는 아직 (시드 2~3개) |

<p align="center">
  <img src="experiments/01_ppo_cartpole/robustness_mask_trace.png" width="48%">
  <img src="experiments/02_pomdp_framestack/learning_curves_compare.png" width="48%">
</p>

## 공부 노트

- [강화학습 주요 알고리즘 정리: DQN · PPO · DDPG/TD3 · SAC](study/RL_알고리즘_정리.md)

## 실행 환경

- 학습: GPU 서버의 Docker 컨테이너 (NGC PyTorch 25.03, Python 3.12) / 로컬 Windows (Python 3.10)
- 주요 라이브러리: Stable-Baselines3, Gymnasium, PyTorch
- 결과는 시드 3개 이상을 기본으로 하고, 더 적게 쓴 경우(실험 05의 일부 비교는 2개)에는 그 수를 함께 적습니다.

```bash
pip install -r requirements.txt
cd experiments/01_ppo_cartpole
python train.py --seeds 0 1 2 --timesteps 100000
python plot.py
```

## 다음 계획

- [x] Pendulum에서 PPO vs SAC 비교 (연속 행동, 샘플 효율)
- [ ] 부분 관측: frame stacking vs 순환 정책(LSTM/GRU) 비교
- [ ] 학습 중 센서 dropout으로 고장에 강한 정책 만들기
- [x] 드론 추격-회피 시뮬레이션으로 확장 (실험 04, 05)
