# 7장: 시계열 분석

> 참고 교재: 딥러닝 파이토치 교과서 (서지영, 길벗), 7장
> 범위: **ARIMA → RNN 셀·계층 → LSTM 셀·계층 → GRU 셀·계층 → 양방향 LSTM**
> 이전: [../chapter6/README.md](../chapter6/README.md) / 다음: [../chapter8/README.md](../chapter8/README.md)

> 실습 환경: **Python 3.9 / PyTorch 1.9.0 (CPU) / Jupyter Notebook**. 01은 책 설명 바탕, 02~08은 공식 예제 `chap07/python_7장.ipynb` 그대로다.
> 노트북 안의 절 번호는 책 목차와 다르다(예: 노트북 `7.2.1 RNNCell` = 책 `7-4-1`). 문서는 **책 목차 번호**를 따른다.

## 문서 읽는 법
- `[셀 N]` 하나 = 주피터 노트북 셀 하나. 위에서부터 그대로 옮겨 적고 **Shift+Enter**로 실행한다.
- 코드 아래 글머리(`- 코드: 설명`)는 그 줄이 하는 일이다. 입력하지 않는다.
- **▼ 출력값** 표시가 붙은 블록은 **실행 결과**다(내 결과와 숫자가 달라도 괜찮다).
- 훈련 셀 아래 `⏱ 빨리 돌리기`가 있으면 그 숫자만 줄여 적는다. 정확도·그래프가 책·실행 결과 블록과 달라도 괜찮다(교수님 기준: 정확도는 보지 않음).
- `[셀 0] 추가 설치`가 있으면 먼저 실행 → **Kernel → Restart** → 셀 맨 앞에 `#`을 붙여 막는다.
- 01의 `# ★ 변경 (책: ...)` 주석은 책 코드에서 바꾼 줄 표시다. 입력하지 않아도 된다.

## 진행 순서
| 순서 | 문서 | 내용 | 교재 | 추가 설치 | 데이터 |
|---|---|---|---|---|---|
| 1 | [01-arima.md](01-arima.md) | ARIMA(5,1,0)로 판매량 예측 (책 설명 바탕, 책과 대조 필요) | 7-2-4 | [셀 0] statsmodels | `sales.csv` |
| 2 | [02-rnn-cell.md](02-rnn-cell.md) | RNNCell로 IMDB 리뷰 감성 분류 | 7-4-1 | [셀 0] torchtext 0.10.0 | IMDB (자동, 약 84MB) |
| 3 | [03-rnn.md](03-rnn.md) | nn.RNN으로 IMDB 감성 분류 | 7-4-2 | (02에서 했으면 생략) | IMDB |
| 4 | [04-lstm-cell.md](04-lstm-cell.md) | LSTM 셀 직접 구현, MNIST 분류 | 7-5-2 | 없음 | MNIST (자동) |
| 5 | [05-lstm.md](05-lstm.md) | nn.LSTM으로 스타벅스 거래량 예측 | 7-5-3 | 없음 | `SBUX.csv` |
| 6 | [06-gru-cell.md](06-gru-cell.md) | GRU 셀 직접 구현, MNIST 분류 | 7-6-2 | 없음 | MNIST |
| 7 | [07-gru.md](07-gru.md) | nn.GRU로 스타벅스 거래량 예측 | 7-6-3 | 없음 | `SBUX.csv` |
| 8 | [08-bilstm.md](08-bilstm.md) | 양방향 LSTM으로 스타벅스 거래량 예측 | 7-7-2 | 없음 | `SBUX.csv` |
| - | [troubleshooting.md](troubleshooting.md) | 문서별 오류와 주의사항 | | | |

## 준비 (데이터)
창 ②에서 (`chapter07` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter07
curl -L -o sales.csv https://github.com/gilbutITbook/080289/raw/main/chap07/data/sales.csv
curl -L -o SBUX.csv https://github.com/gilbutITbook/080289/raw/main/chap07/data/SBUX.csv
cd ..
```
- IMDB와 MNIST는 코드가 자동으로 내려받는다(인터넷 필요).

## 커밋 지점
각 시점에서 노트북을 저장(Ctrl+S)한 뒤 창 ②에서 커밋·푸시한다(`git add .` → `git commit -m "..."` → `git push`).

| 시점(문서·셀) | 노트북 이름 예시 | 확인할 결과 | 커밋 메시지 예시 |
|---|---|---|---|
| 01 [셀 1], [셀 2] | `07_01_arima` | ARIMA 요약표, 잔차 그래프, `Test MSE` | `7장 7-2-4 ARIMA` |
| 02 [셀 14] | `07_02_rnn_cell` | `epoch: 0 loss: ... accuracy: ...` | `7장 7-4-1 RNN 셀` |
| 03 [셀 10] | `07_03_rnn` | `Test Loss ... Test Accuracy ...` | `7장 7-4-2 RNN 계층` |
| 04 [셀 11] | `07_04_lstm_cell` | `Test Loss ... Test Accuracy ...` | `7장 7-5-2 LSTM 셀` |
| 05 [셀 12] | `07_05_lstm` | 실제·예측 거래량 그래프 | `7장 7-5-3 LSTM 계층` |
| 06 [셀 11] | `07_06_gru_cell` | `Test Loss ... Test Accuracy ...` | `7장 7-6-2 GRU 셀` |
| 07 [셀 11] | `07_07_gru` | 실제·예측 그래프 | `7장 7-6-3 GRU 계층` |
| 08 [셀 12] | `07_08_bilstm` | 실제·예측 그래프 | `7장 7-7-2 양방향 LSTM` |

## 만들지 않은 절
| 절 | 이유 |
|---|---|
| 7-1, 7-2-1 ~ 7-2-3 | AR·MA·ARMA 설명(수식 그림)만 있다. 코드는 7-2-4에만 있다. |
| 7-3 RNN, 7-3-1 | 개념 설명. 책의 코드 조각(Embedding + RNNCell)은 02에 그대로 들어 있다. |
| 7-5-1, 7-6-1, 7-7-1 | LSTM·GRU·양방향 RNN 구조 설명만 있다. |
