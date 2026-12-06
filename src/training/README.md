# 학습·업데이트 모듈

종목별 에이전트를 REINFORCE로 학습한다. 개별 보상 전략과 공동 보상 전략은 **같은 코드**를 쓰고, `agent_rewards` 에 넘기는 `mode` 하나만 다르다.

| mode | 에이전트 i가 받는 보상 |
| --- | --- |
| `individual` | `c_i` — 환경이 돌려준 종목별 기여도 그대로 |
| `shared` | `Σ c_j` — 포트폴리오 순수익률을 모든 에이전트에게 |

## 한 번의 업데이트

1. 학습 구간에서 길이 `episode_days` 의 연속 구간을 `episodes_per_update` 개 뽑는다. 구간은 시드로 정해지므로 두 mode가 같은 구간을 같은 순서로 본다.
2. 구간마다 환경을 만들어 끝까지 실행한다: 관측값 → `policy.sample` → `scores_to_weights` → `env.step`.
3. 기여도를 mode에 따라 에이전트별 보상으로 바꾸고, 할인 수익 `G_t = r_t + gamma · G_{t+1}` 을 구한다.
4. 에이전트별로 평균 0, 표준편차 1로 맞춘다. 공동 보상은 10종목 합이라 개별 보상보다 값이 크므로, 두 mode에 동일한 표준화 규칙을 적용해 보상 스케일 차이를 줄인다. 다만 `log_prob` 의 기울기와 관측값이 다르므로 실제 파라미터 업데이트 크기까지 같아지는 것은 아니다.
5. 손실 `-mean(log_prob · 어드밴티지)` 로 Adam 한 스텝. 에이전트 i의 정책망과 `log_std[i]` 에는 i열의 어드밴티지만 전달된다.

`eval_every` 번마다 검증 구간을 평균 점수(`policy.mean`)로 한 번 실행해 누적수익률과 MDD를 기록한다. 실행과 지표 계산에는 ⑤ 평가 모듈의 `backtest_policy`, `evaluate_backtest` 를 그대로 쓰고 검증 구간의 거래일 전체를 `period_dates` 로 넘기므로, `validation.csv` 의 값은 최종 평가와 같은 방식과 같은 일별 자산 기준으로 계산된다. 첫 리밸런싱 전 날짜는 초기 현금으로 기록되므로 누적수익률과 MDD에는 영향이 없다. 누적수익률이 가장 높은 모델을 `best.pt` 로 저장하고, 같으면 MDD가 낮은 쪽, 그래도 같으면 앞선 쪽을 고른다.

## 실제 주가로 실행

① 데이터 모듈로 만든 시세 CSV를 `--prices` 로 넘긴다. 종목 순서는 `configs/default.yaml` 의 `universe.tickers` 를 따르고, `--pilot` 이면 앞의 3종목(삼성전자, SK하이닉스, 현대차)만 쓴다. 명단이 비어 있으면 CSV에 처음 나온 순서를 쓴다.

```bash
python -m src.data --yahoo --out data/raw/market_YYYY-MM-DD.csv          # 시세 한 번 내려받기 (①)
python -m src.training --prices data/raw/market_YYYY-MM-DD.csv --pilot --mode individual --seed 0
python -m src.training --prices data/raw/market_YYYY-MM-DD.csv --mode shared --seed 0
```

- 관측값은 `Observations.at`(10종목 410차원, 3종목 123차원)이고, 학습·검증 구간은 `Observations.indices` 의 `train`, `valid` 행이다. 평가 구간(`test`)은 학습 코드에서 쓰지 않는다.
- CSV 전체의 체크섬을 먼저 확인한 뒤, 검증 종료일까지의 행만 읽어 검사한다. 학습 시작 전 관측 준비 구간(20거래일)은 포함된다. 그래서 검증 종료일까지만 담은 CSV로도 실행되고, 평가 구간 시세에 결측이 있어도 학습은 멈추지 않는다.
- 결과는 `results/train/{mode}/seed{n}/`, 모델은 `checkpoints/{mode}/seed{n}/` 에 쓰며 둘 다 git에 올라가지 않는다. 모델은 공유 드라이브로 전달한다.
- `config.yaml` 에 사용한 시세 파일 경로, 기간, 실제로 적용한 재조정 요일을 남긴다.
- `rebalance_weekday` 가 설정에 없으면(`TBD`) 실행 전에 멈춘다. 확정 전에는 `--rebalance-weekday 2` 를 붙인다.
- 10종목 300회 기준 한 번에 수 분 걸린다. 빨리 보려면 `--iterations 20` 을 붙인다.

## 데모 실행

실제 주가 없이 학습 과정만 확인한다. 첫 번째 종목만 오르는 가짜 시장이라, 학습이 되면 그 종목의 비중이 올라간다.

```bash
python -m src.training --demo --pilot --mode shared --seed 0 --rebalance-weekday 2
python -m src.training --demo --pilot --mode individual --seed 0 --rebalance-weekday 2
```

`--pilot` 은 3종목, 생략하면 10종목이다. 결과는 `results/demo/`, `checkpoints/demo/` 에 쓰며 둘 다 git에 올라가지 않는다. `configs/default.yaml` 의 `rebalance_weekday` 가 확정되면 `--rebalance-weekday` 는 생략한다. 3종목 기본 설정(300회)은 CPU에서 몇 분 걸린다. 빨리 보려면 `--iterations 50` 을 붙인다.

## 코드에서 호출하기

```python
from src.agents import StockPolicy
from src.env import PortfolioEnv
from src.training import TrainSettings, run_paths, train

settings = TrainSettings.from_config(config["training"], mode="individual", seed=0)

def env_factory(rows):
    return PortfolioEnv(market, config["trading"], period_indices=rows, observation_at=observation_at)

policy = StockPolicy(len(tickers), observation_dim, settings.hidden_dim, seed=settings.seed)
run_dir, checkpoint_dir = run_paths(settings.mode, settings.seed)
log, validation, best = train(
    policy, env_factory, train_rows, settings,
    tickers=tickers, valid_rows=valid_rows,
    run_dir=run_dir, checkpoint_dir=checkpoint_dir, config_snapshot=config,
)
```

- `env_factory(rows)` 는 연속된 시장 행 번호를 받아 새 환경을 돌려주는 함수다. 학습 구간의 일부와 검증 구간 전체에 대해 호출된다.
- 관측값은 환경이 돌려준 NumPy 배열을 학습 코드가 정책망의 dtype(float32)으로 바꿔 넣는다.
- 실제 주가에서는 `market = MarketData.from_frame(...)`, `observation_at=Observations.at`, `observation_dim=Observations.size`, `train_rows`/`valid_rows = Observations.indices[...]` 를 연결한다(`__main__.py` 의 `--prices` 경로). 최종 평가 구간은 학습 코드에서 쓰지 않는다.

## 산출물

| 파일 | 내용 |
| --- | --- |
| `results/train/{mode}/seed{n}/log.csv` | 업데이트 1회당 한 줄: `iteration`, `episode_return`, `reward_mean_agent_0..`, `weight_mean_0..`, `policy_loss`, `grad_norm` |
| `results/train/{mode}/seed{n}/validation.csv` | `iteration`, `val_cumulative_return`, `val_mdd` |
| `results/train/{mode}/seed{n}/config.yaml` | 실행에 쓴 설정 사본, 종목 순서, 모델 선택 기준과 선택된 iteration(`model_selection`) |
| `checkpoints/{mode}/seed{n}/best.pt`, `final.pt` | 검증으로 선택한 모델과 마지막 업데이트 모델. 종목 순서 포함 |

`episode_return` 과 `weight_mean` 은 탐색 잡음이 섞인 학습 중 값이다. 전략의 성과는 `validation.csv` 와 평가 모듈의 결과로 본다.

## 설정

`configs/default.yaml` 의 `training` 항목에서 읽는다. `algorithm`, `advantage_normalization`, `hidden_dim`, `learning_rate`, `gamma`, `iterations`, `episodes_per_update`, `episode_days`, `eval_every` 는 **예비값**이며 #6 에서 확정한다.

- `gamma` 의 예비값은 0이다. 에이전트의 행동은 주가를 바꾸지 못하고 매주 목표 비중을 새로 정하므로, 한 행동의 영향은 거의 그 구간의 손익과 거래비용에 담긴다. 먼 구간의 보상을 더하면 잡음이 더 많이 들어온다.
- 탐색 표준편차는 정책망의 `log_std` 초기값(0, 즉 표준편차 1)을 그대로 쓴다. 초기값과 범위 제한은 아직 정하지 않았다.

## 검증 범위

`python -m pytest -q tests/test_training.py` 로 다음을 확인한다. 보상 mode별 변환, 할인 수익과 표준화, 에피소드 수익률·일별 자산이 환경 회계와 일치하는지, 에이전트 i의 기울기가 i열 보상에서만 오는지, 가짜 시장에서 두 mode 모두 오르는 종목의 비중이 커지는지, 같은 시드의 재현성과 첫 업데이트 전 두 mode의 궤적 일치, 산출물 경로와 열 이름, 모델 선택 규칙. `tests/test_training_cli.py` 는 `--prices` 실행이 설정의 종목 순서·예비 종목 수를 따르고, 관측값 크기와 산출물이 맞는지 확인한다.

Yahoo에서 받은 실제 시세(2018~2024)로 3종목·10종목 실행이 끝까지 도는 것은 확인했다. 학습 결과와 투자 성과는 아직 검증하지 않았다.
