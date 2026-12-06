# 거래정지 공시 참조 자료

[halts.csv](halts.csv)는 프로젝트의 코스피 보통주 10종목을 대상으로 확인한 거래정지 사례 4건입니다. 2017년 10월부터 2025년 12월까지의 KRX 시세 아카이브에서 해당 10종목의 거래량 0 기록 41건과 대조했습니다. [대조에 사용한 아카이브](https://github.com/FinanceData/marcap/tree/97bca96b7712c980e143780cd4aa4a7e581fad92/data)

| 열 | 의미 |
| --- | --- |
| `ticker` | 앞자리 0을 포함하는 6자리 종목 코드 |
| `halt_announcement_date_kst` | `halt_source_url`에 기록된 정지 공시일 |
| `first_affected_session` | 정지로 시가 매매가 불가능한 첫 거래일 |
| `first_resumed_session` | 시가 매매가 재개되는 첫 거래일 |
| `resumption_announcement_date_kst` | `resume_source_url`에 기록된 재개 일정 발표일 |
| `halt_source_url`, `resume_source_url` | 정지 공시와 재개 일정의 출처 |
| `reason` | 거래정지 사유 |

날짜는 한국시간 기준이며 공개 시각은 수록하지 않았습니다. 이 파일을 시가 체결에 연결할 때는 정지 공시와 재개 발표의 공개일이 각 체결일보다 앞서는지 각각 확인합니다. 당일 공개 자료까지 사용하려면 시가 체결 전 공개됐음을 확인할 수 있는 시각 정보가 필요합니다. 재개가 발표되기 전까지는 정지 상태를 유지하며, 발표 후에는 `first_resumed_session`의 시가부터 매매 가능합니다.

삼성바이오로직스는 2018년 11월 14일 정규장 종료 후 정지돼 11월 15일 시가부터 매매할 수 없었습니다. 12월 11일 재개 일정은 12월 10일에 발표됐습니다. 거래정지 범위는 거래소 달력의 실제 거래일 기준으로 확인했으며, 거래량 0은 사후 대조에 사용했습니다. [거래정지 조치](https://kind.krx.co.kr/external/2018/11/14/001858/20181114003243/99810.htm) · [거래재개 발표 보도](https://www.yna.co.kr/view/AKR20181210152052008)
