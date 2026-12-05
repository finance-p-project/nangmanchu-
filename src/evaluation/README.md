
# 평가·실험 실행 모듈

동일 비중 전략과 강화학습 전략을 공통 거래 환경에서
백테스트하고 성과를 비교하는 모듈입니다.

## 파일 구성

- `backtest.py`: 공통 백테스트 및 거래 기록
- `metrics.py`: 성과 지표 계산
- `runner.py`: 정책망 평가, 체크포인트 복원, 반복 실험 및 CSV 저장
- `plots.py`: 자산가치, 낙폭, 목표 비중 시각화
- `__init__.py`: 공개 함수 연결

## 1. 학습 과정에서 검증 백테스트 사용

④ 학습 모듈에서 이미 생성한 정책망을 직접 평가할 수 있습니다.

```python
from src.evaluation import backtest_policy, evaluate_backtest

initial, equity, trades = backtest_policy(
    env,
    policy,
    period_dates=market.dates[valid_rows],
)

metrics = evaluate_backtest(initial, equity, trades)

val_cumulative_return = metrics["cumulative_return"]
val_mdd = metrics["mdd"]
```

평가 시 eval(), no_grad(), mean(obs)를 사용하며,
관측값을 정책망의 dtype과 device에 맞춰 변환합니다.
공통 scores_to_weights 함수를 한 번 적용합니다.


backtest_policy()는 평가 전 정책망의 학습 상태를 저장하고,
정상 종료 또는 예외 발생 시에도 기존 상태를 복원합니다.

policy.tickers가 존재하는 경우 환경의 종목 순서와 비교하며,
불일치하면 ValueError를 발생시킵니다.
policy.tickers가 None인 신규 모델은 호출자가 종목 순서를
보장해야 합니다.

make_policy_strategy()를 단독으로 사용할 경우에는
호출자가 정책망의 평가 상태를 관리해야 합니다.

period_dates에는 해당 평가 구간의 거래일 전체를 전달합니다.
최초 체결 전까지는 초기 현금을 유지한 것으로 기록합니다.

## 2. 체크포인트 평가

```python
from src.evaluation import evaluate_checkpoint

metrics, equity, trades = evaluate_checkpoint(
    env,
    "checkpoints/individual/seed0/best.pt",
    period_dates=market.dates[test_rows],
)
```

체크포인트 복원 시 환경과 모델의 종목 순서를 검증합니다.
최종 테스트 성과로 모델을 재선택하지 않습니다.

## 3. 여러 시드 반복 평가

```python
from src.evaluation import (
    run_experiments,
    summarize_experiments,
    save_experiment_results,
)

results, equity_paths, trade_histories = run_experiments(
    env_factory,
    modes=["individual"],
    seeds=[0, 1, 2, 3, 4],
    checkpoint_dir="checkpoints",
    checkpoint_name="best.pt",
    period_dates=market.dates[test_rows],
)

summary = summarize_experiments(results)

save_experiment_results(
    results,
    equity_paths,
    trade_histories,
    "results/evaluation",
)
```

env_factory()는 동일한 평가 기간과 거래 조건으로
새 거래 환경을 반환하는 함수입니다.

최종 실험의 시드와 거래 조건은 공통 설정 파일을 따릅니다.
공동 보상 전략은 modes에 "shared"를 추가하여 비교할 수 있습니다.

## 4. 성과 지표

| 지표 | 계산 기준 |
| --- | --- |
| cumulative_return | 최종 자산 / 초기 자산 - 1 |
| final_value | 최종 자산가치 |
| mdd | 초기 자산을 포함한 최대낙폭, 양수 표시 |
| annual_vol | 일별 수익률 표본 표준편차 × sqrt(252) |
| sharpe_zero_rf | 일별 평균 수익률 / 표준편차 × sqrt(252) |
| turnover | 각 재조정 시점의 (매수·매도 금액 절댓값 합 / 해당 거래 직전 자산)을 계산한 뒤 합산 |
| cost | 누적 거래비용 |
| mean_hhi | 리밸런싱 시점 목표 비중 제곱합의 평균 |

- 최초 매수비용과 초기 낙폭을 포함합니다.
- 거래회전율에는 최초 매수도 포함합니다.
- HHI는 실제 일별 보유 비중이 아닌 목표 비중 기준입니다.
- 샤프지수의 무위험수익률은 0으로 가정합니다.
- 표준편차를 계산할 수 없거나 변동성이 0이면
  해당 지표는 NaN으로 기록합니다.
- 동일 비중 전략은 결정적이므로 한 번만 평가합니다.

## 5. 결과 파일

- `seed_results.csv`: 전략별·시드별 성과
- `summary.csv`: 전략별 평균과 표준편차
- `equity_paths.csv`: 날짜별 자산가치
- `trade_histories.csv`: 거래비용, 회전율, HHI 및 목표 비중

## 6. 그래프 생성

```python
from src.evaluation.plots import (
    plot_equity_paths,
    plot_drawdown_paths,
    plot_weights,
)

plot_equity_paths(equity_paths, initial_cash, output_dir)
plot_drawdown_paths(equity_paths, initial_cash, output_dir)

plot_weights(
    trade_histories["equal_weight"],
    tickers,
    output_dir,
    "equal_weight",
)
```

## 7. 테스트

저장소 루트에서 실행합니다.

```bash
python -m pytest -q tests/test_evaluation.py
```

검증 항목:

- 동일 비중 백테스트 및 성과 지표
- 최초 체결 전 현금 기록
- 정책망의 결정적 평가
- 체크포인트 저장·복원 전후 결과 일치
- 시드별 반복 평가 및 평균·표준편차
- 체크포인트 누락 오류 처리
- CSV 및 PNG 파일 생성
- 정상 종료 및 예외 발생 시 정책망 학습 상태 복원
- 메모리 내 정책망의 종목 순서 일치 및 불일치 검증

현재 합성 데이터와 임시 체크포인트를 사용한 검증을
완료했습니다. 실제 주가 및 학습된 모델을 이용한 최종
투자 성과 실험은 후속 작업으로 진행합니다.
