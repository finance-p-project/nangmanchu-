# 종목별 정책망

개별 보상과 공동 보상 모두 PyTorch의 `StockPolicy`를 사용한다. 종목마다 파라미터가 독립적인 MLP가 하나씩 있고, 모든 정책망이 같은 전체 시장 관측값을 받아 담당 종목의 원시 점수 `z`를 계산한다.

## 모델 만들기

`from src.agents import StockPolicy`로 가져온다. 생성자 `StockPolicy(n_assets, observation_dim, hidden_dim, seed=...)`에 종목 수(3 또는 10), 전체 관측 벡터의 길이, 종목별 은닉층 너비를 전달한다. `seed`는 초기화 시드이며 생략할 수 있다. 비교 실험에서는 두 전략에 같은 구성과 시드로 초기화한 별도 모델을 사용한다.

## 임시 입출력 규약

입력은 모델과 같은 장치 및 dtype의 유한한 부동소수점 Tensor다. 모든 정책망이 같은 관측 벡터를 받으며, `policy(observations)`는 원시 점수 Tensor를 반환한다.

| 호출 | 입력 모양 | 출력 모양 |
| --- | --- | --- |
| 단일 관측값 | `(observation_dim,)` | `(n_assets,)` |
| 관측값 배치 | `(batch_size, observation_dim)` | `(batch_size, n_assets)` |

호출자가 순서가 고정된 종목 목록을 관리한다. 목록의 `tickers[i]`는 `policy.agents[i]`에 대응하고, 그 종목의 점수는 단일 출력의 `scores[i]` 또는 배치 출력의 `scores[:, i]`에 놓인다. 예를 들어 목록이 `[A, B, C]`이면 출력의 마지막 축도 `[z_A, z_B, z_C]` 순서다. 환경의 비중과 종목별 보상도 이 순서에 맞춘다. 모델 생성에는 종목 수를 넘기며, 종목 목록은 호출자가 체크포인트와 함께 관리한다.

## 수경님 학습 코드에서 호출하는 예시

아래는 가짜 손실을 사용해 한 번 업데이트하는 예시다. 실제 학습에서는 선택한 알고리즘에 따라 경험과 환경 보상으로 손실을 만든다. 학습에 사용하는 점수 Tensor는 계산 그래프에 연결된 상태로 손실 계산에 넘긴다.

```python
import torch

from src.agents import StockPolicy

policy = StockPolicy(n_assets=3, observation_dim=8, hidden_dim=4, seed=0)
policy.train()
optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)

observations = torch.randn(5, policy.observation_dim)
optimizer.zero_grad(set_to_none=True)
scores = policy(observations)  # (5, 3)
loss = (scores - 0.5).square().mean()  # 자동미분 확인용 가짜 손실
loss.backward()
optimizer.step()
```

보상 선택과 손실 구성, 경험 수집 및 업데이트는 학습 모듈에서 맡는다.

## 저장과 복원

```python
policy.save("policy.pt")
restored = StockPolicy.load("policy.pt", map_location="cpu")
restored.eval()
with torch.no_grad():
    scores = restored(observations)
```

저장 예시는 위 학습 예시에서 만든 모델과 관측값을 이어서 사용한다. 체크포인트는 모델 구성과 `state_dict`를 저장한다. 이전 NumPy NPZ 체크포인트는 별도 변환이 필요하다. 종목 순서, 전처리 설정과 학습 재개용 옵티마이저 상태는 호출자가 관리한다.

## 검증 범위

저장소 루트에서 `python -m pytest -q tests/test_agents_policy.py`를 실행한다. 3종목과 10종목에서 단일·배치 출력 크기와 종목 인덱스 대응, 유한한 점수와 기울기, 가짜 손실의 역전파와 옵티마이저 업데이트, 저장·복원 후 `eval()` 출력 일치를 확인한다. 체크포인트는 테스트 임시 디렉터리에 생성한다. 실제 강화학습 검증에는 거래 환경과 보상에 연결한 별도 실험이 필요하다.

## 팀 합의가 필요한 사항

- 데이터·환경 담당과 관측 지표, 벡터를 펼치는 순서와 정규화 방식, 종목 목록 및 순서를 맞춘다.
- 학습·환경 담당과 행동 샘플링, 로그확률 사용 여부, 개별·공동 보상을 손실에 반영하는 방식, 공통 softmax의 담당 모듈을 정한다.
- 평가 담당과 체크포인트 경로, 파일명, 함께 넘길 종목 목록과 전처리 설정의 형식을 정한다.
