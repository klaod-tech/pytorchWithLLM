# 7장 오류와 해결 모음

문서별로 정리했다. 각 문서 맨 위의 "막히면" 링크로 들어온다.

## 01-arima.md (7-2-4 ARIMA 모델)

| 상황 | 설명 |
|---|---|
| `No module named 'statsmodels.tsa.arima_model'` | 책 코드 그대로 쓴 경우. statsmodels 0.13부터 없어졌다. 문서처럼 `from statsmodels.tsa.arima.model import ARIMA`로 쓴다. |
| `cannot import name 'datetime' from 'pandas'` | 판다스 2.0부터 없어졌다. `from datetime import datetime`으로 쓴다. |
| `read_csv() got an unexpected keyword argument 'squeeze'` | 판다스 2.0부터 없어졌다. 끝에 `.squeeze('columns')`를 붙인다. |
| `fit() got an unexpected keyword argument 'disp'` | 새 ARIMA에는 `disp`가 없다. `fit()`만 쓴다. |
| `ValueWarning: No frequency information` / `date_parser` FutureWarning | 경고일 뿐 결과는 나온다. |
| 숫자가 책과 다름 | 새 ARIMA는 계산 방식(상태 공간 모델)이 달라 계수·MSE가 조금 다르다. |

## 02-rnn-cell.md (7-4-1 RNN 셀 구현 (RNNCell, IMDB 감성 분류))

| 상황 | 설명 |
|---|---|
| `No module named 'torchtext'` / `has no attribute 'legacy'` | [셀 0]을 실행하지 않았거나 다른 버전이 설치됨. `%pip install "numpy<2" torchtext==0.10.0` 후 Kernel → Restart. |
| torchtext 설치 중 torch를 다른 버전으로 바꾸려 함 | 버전을 `==0.10.0`으로 정확히 적었는지 확인한다(다른 버전은 다른 파이토치를 요구). |
| [셀 4] 내려받기 실패 | 인터넷 연결 확인. IMDB 주소(스탠퍼드 서버)가 느리거나 막혀 있을 수 있다(확인 필요). |
| 정확도가 0.5 근처 | 책 코드 그대로의 결과다(공식 노트북도 0.5). 학습률이 작고 RNNCell이 긴 문장에 약하다. |

## 03-rnn.md (7-4-2 RNN 계층 구현 (nn.RNN, IMDB 감성 분류))

| 상황 | 설명 |
|---|---|
| [셀 9]에서 `NameError: name 'e' is not defined` | [셀 7] `train` 함수가 [셀 9]의 반복 변수 `e`를 쓴다. [셀 9]를 그대로 실행하면 된다(함수만 따로 부르면 오류). |
| `self.dropout(h_t)` 결과를 안 씀 | 책 코드 그대로다. 드롭아웃 결과를 변수에 담지 않아 실제로 적용되지 않는다. |
| 정확도가 0.5 근처 | 책 코드 그대로의 결과다(공식 노트북 0.56). |

## 04-lstm-cell.md (7-5-2 LSTM 셀 구현 (MNIST))

| 상황 | 설명 |
|---|---|
| [셀 3] 내려받기 실패 (`HTTP Error 403` 등) | MNIST 원래 주소(yann.lecun.com)가 자주 막힌다. torchvision이 다른 주소로 다시 시도하니 출력 끝까지 기다린다. 그래도 실패하면 잠시 뒤 다시 실행한다. |
| `nn.functional.sigmoid is deprecated` 경고 | 공식 노트북에도 나오는 경고. 결과에는 문제없다. |
| [셀 7] `c0`에서 `hidden_dim` | 책 코드 그대로다. `self.hidden_dim`이 아니라 [셀 8]에서 만든 바깥 변수 `hidden_dim`을 쓴다. [셀 8]을 실행했다면 문제없다. |

## 05-lstm.md (7-5-3 LSTM 계층 구현 (스타벅스 주가 예측))

| 상황 | 설명 |
|---|---|
| `FileNotFoundError` | `SBUX.csv` 경로를 확인한다. |
| 예측선이 평평함 | 은닉 크기 2, 학습률 0.0001이라 거의 평균만 맞춘다. 책 코드 그대로의 결과다. |

## 06-gru-cell.md (7-6-2 GRU 셀 구현 (MNIST))

| 상황 | 설명 |
|---|---|
| 내려받기 실패, sigmoid 경고 | 7-5-2(04-lstm-cell.md)와 같다. |

## 07-gru.md (7-6-3 GRU 계층 구현 (스타벅스 주가 예측))

- 7-5-3(05-lstm.md)과 같다.

## 08-bilstm.md (7-7-2 양방향 LSTM 구현 (스타벅스 주가 예측))

- 7-5-3(05-lstm.md)과 같다.
