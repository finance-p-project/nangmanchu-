# 종목별 정책망

개별 보상과 공동 보상 모두 PyTorch의 `StockPolicy`를 사용한다. 종목별 독립 MLP가 같은 전체 관측값을 받아 정규분포의 평균 점수를 계산한다. 표준편차는 관측값과 무관한 종목별 학습 파라미터 `log_std[i]`에서 `exp(log_std[i])`로 계산한다. 초기값과 범위는 생성자에서 선택적으로 설정한다. 실험값은 #6에서 합의한다.

## 모델 생성과 입출력

`StockPolicy(n_assets, observation_dim, hidden_dim, seed=...)`에 종목 수, 관측 벡터 길이, 은닉층 너비를 전달한다. #8의 현재 연결 기준은 3종목 123차원, 10종목 410차원이다. 데이터 모듈의 NumPy float64 관측값은 학습·평가 호출부가 모델과 같은 장치와 dtype의 부동소수점 Tensor로 변환한다.

| 입력 | 입력 모양 | `sample(obs)`의 `z`, `log_prob` 각각 | `mean(obs)` |
| --- | --- | --- | --- |
| 단일 관측값 | `(observation_dim,)` | `(n_assets,)` | `(n_assets,)` |
| 관측값 배치 | `(batch_size, observation_dim)` | `(batch_size, n_assets)` | `(batch_size, n_assets)` |

`policy(obs)`와 `mean(obs)`는 같은 평균 점수를 반환한다. 호출자가 관리하는 목록에서 `tickers[i]`는 `policy.agents[i]`, `log_std[i]`, 출력의 마지막 축 인덱스 `i`에 대응한다. 관측값, 환경 비중, 종목별 보상도 이 순서를 따른다.

## 탐색 설정

- `log_std_init`은 전 종목에 적용할 숫자 하나 또는 종목 순서와 같은 길이의 숫자 시퀀스다. 생략하면 모든 종목을 0(표준편차 1)으로 초기화한다.
- `log_std_min`과 `log_std_max`는 각각 로그 표준편차 스케일의 선택적 하한과 상한이다. 생략하거나 `None`이면 해당 방향의 제한이 없다. 두 값을 주면 하한은 상한보다 작아야 하며, 초기값은 지정한 범위 안에 있어야 한다. 유한한 실수와 모델 dtype에서 유한한 양의 분산을 만드는 값만 허용한다.
- `sample()`은 저장된 `log_std`에서 `exp(log_std)`를 바로 계산한다. 호출부가 첫 샘플링 전과 `optimizer.step()` 직후에 `policy.project_log_std_()`를 호출하면 설정한 범위가 적용된다. 투영은 `no_grad` 상태에서 파라미터 값만 제자리 수정하므로 옵티마이저가 같은 파라미터와 상태를 계속 사용한다. 양쪽 제한을 모두 생략하면 아무 작업도 하지 않는다.
- 경계에서도 `log_prob`를 통해 `log_std`로 기울기가 흐른다. 안쪽 방향 신호가 들어오면 범위 내부로 돌아올 수 있으며, Adam은 누적 모멘텀 때문에 복귀에 몇 번의 업데이트가 더 걸릴 수 있다.

수경님 학습 코드에서는 합의한 실험값을 기존 모델 생성 지점에 전달한다. 아래 `exploration`은 호출부가 준비하는 매핑이며, 빈 매핑이면 기존 동작을 사용한다.

```python
from src.agents import StockPolicy


def make_policy(tickers, observation_dim, hidden_dim, seed, exploration):
    return StockPolicy(
        len(tickers), observation_dim, hidden_dim, seed=seed,
        log_std_init=exploration.get("log_std_init", 0.0),
        log_std_min=exploration.get("log_std_min"),
        log_std_max=exploration.get("log_std_max"),
    )
```

이후 `sample()`의 `log_prob`를 학습 손실로 넘기고 평가에는 `mean()`을 사용한다.

## 학습 코드에서 호출하기

`sample(obs)`는 `Normal.sample()`로 뽑은 점수와 그 점수의 종목별 로그확률을 반환한다. 샘플 점수는 미분 경로 밖에 있고, 로그확률의 계산 그래프는 평균 정책망과 `log_std`에 연결된다. 종목 축은 모델에서 합산하지 않으므로 학습 코드에서 종목별 어드밴티지를 적용할 수 있다.

```python
import torch

from src.agents import StockPolicy, scores_to_weights

tickers = ["A", "B", "C"]
policy = StockPolicy(len(tickers), observation_dim=123, hidden_dim=4, seed=0)
optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)

policy.project_log_std_()  # 첫 샘플링 전. 체크포인트에서 재개할 때도 호출
observations = torch.randn(5, policy.observation_dim)
z, log_prob = policy.sample(observations)  # 각각 (5, 3)
weights = scores_to_weights(z)  # 환경에 전달할 종목별 비중

# 가짜 어드밴티지로 REINFORCE 미분 경로만 확인한다.
advantages = torch.ones_like(log_prob)
optimizer.zero_grad(set_to_none=True)
loss = -(log_prob * advantages).mean()
loss.backward()
optimizer.step()
policy.project_log_std_()  # 다음 샘플링이나 저장 전에 범위를 적용
```

실제 환경 보상으로 어드밴티지를 구성하고 업데이트하는 일은 학습 모듈이 맡는다. 정책망의 `sample(obs)`와 `mean(obs)`는 원시 점수를 반환하고, 학습과 평가는 각각 그 점수를 공통 함수 `scores_to_weights(z)`에 한 번 전달한다. 이 함수는 단일 `(n_assets,)` 또는 배치 `(batch_size, n_assets)`의 유한한 부동소수점 Tensor를 받아 마지막 종목 축에 softmax를 적용한다. 반환값은 입력의 형태, 종목 순서, dtype, 장치와 기존 자동미분 연결을 유지한다. NaN이나 무한대가 들어오면 `ValueError`가 발생한다.

## 체크포인트와 평가

첫 저장 시 실제 환경과 같은 순서의 종목 목록을 넘긴다. 체크포인트는 형식 버전, 모델 구성과 탐색 설정, 종목 순서, `log_std`를 포함한 `state_dict`를 저장한다. 이후 저장에는 같은 목록을 재사용할 수 있다. 로드할 때 `expected_tickers`를 넘기면 종목 구성 또는 순서가 다를 때 오류가 발생한다. 환경에 연결할 때는 이 인자를 전달한다.

투영 직후 `sample()`이 사용하는 `log_std`와 체크포인트에 저장되는 `log_std`는 같은 파라미터 값이다.

```python
policy.save("policy.pt", tickers=tickers)
restored = StockPolicy.load("policy.pt", map_location="cpu", expected_tickers=tickers)
restored.eval()
with torch.no_grad():
    scores = restored.mean(observations)
    weights = scores_to_weights(scores)
```

체크포인트 로드는 저장된 `log_std`를 그대로 복원한다. 범위를 설정한 기존 체크포인트의 `log_std`가 범위 밖일 수 있으므로 샘플링을 재개하기 전에 `project_log_std_()`를 호출한다. 탐색 설정이 없는 버전 1 체크포인트는 저장된 `log_std`와 종목 순서를 복원하고 범위 제한 없이 샘플링한다. PR #9의 형식으로 저장된 체크포인트는 `expected_tickers` 없이 복원해 평균 점수를 재현할 수 있다. 이 경우 저장된 종목 순서가 없으므로, 원래 순서를 별도로 확인해 새 체크포인트의 첫 저장에 전달한다. 전처리 설정과 옵티마이저 상태는 호출자가 관리한다.

## 검증 범위

저장소 루트에서 `python -m pip install -r requirements.txt`로 의존성을 설치하고 `python -m pytest -q tests/test_agents_policy.py tests/test_agents_weights.py tests/test_agents_exploration.py`를 실행한다. 3종목과 10종목의 단일·배치 정책망 출력과 기울기, 체크포인트 복원과 종목 순서 검증, 비중의 합과 음수 여부, 큰 점수에서의 안정성, 비중에서 입력 점수로 전달되는 기울기를 확인한다. 실제 강화학습의 학습 동작과 투자 성과는 별도 검증이 필요하다.
