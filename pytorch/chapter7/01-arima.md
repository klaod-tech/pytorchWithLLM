# 01. ARIMA 모델 (교재 7-2-4)

> ⚠️ 이 절의 코드는 공식 예제 노트북에 없고 책 본문(코드 7-1, 7-2)에만 있다. 책 설명을 바탕으로 같은 동작을 하도록 쓴 코드라 **책과 대조 필요**.
> 책 코드의 `statsmodels.tsa.arima_model`, `pandas.datetime`, `read_csv(squeeze=True)`, `fit(disp=0)`은 지금 버전에서 **없어졌다**. 바뀐 줄에는 `# ★ 변경 (책: ...)`을 붙였다. ★ 주석은 입력하지 않아도 된다.
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (10초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter07
if not exist 07_01_arima.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 07_01_arima.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter07\07_01_arima.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter07` → `07_01_arima.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter07` 폴더를 먼저 만든다.

## 핵심 개념

| 모델 | 뜻 |
|---|---|
| AR (자기 회귀) | 현재 값을 **과거 값들**로 예측한다 |
| MA (이동 평균) | 현재 값을 **과거 오차들**로 예측한다 |
| ARMA | AR + MA |
| ARIMA(p, d, q) | ARMA에 **차분(d번 빼기)**을 더해 추세가 있는 데이터도 다룬다. p = AR 차수, d = 차분 횟수, q = MA 차수 |

- 이 절은 `ARIMA(5, 1, 0)`: 과거 5개 값을 보고, 1번 차분하고, MA는 쓰지 않는다.
- 순서: `ARIMA()`로 모델 만들기 → `fit()`으로 학습 → `forecast()`로 예측.

## 준비

창 ②에서 (`chapter07` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter07
curl -L -o sales.csv https://github.com/gilbutITbook/080289/raw/main/chap07/data/sales.csv
cd ..
```
- 3년치 월별 판매량 데이터(36행)다. `Month` 열이 `1-01`처럼 "연도 끝자리-월"이다.
- 책 경로는 `'../chap7/data/sales.csv'`다. 위처럼 받았으면 `'sales.csv'`로 쓴다(아래 코드는 이미 바꿔 두었다).

---

## [셀 0] 추가 설치 (책에 없음)

```python
%pip install "numpy<2" statsmodels
```

> 이 셀은 **주피터 노트북 셀에 입력한다**(Anaconda Prompt가 아님). 창 ②에서 하고 싶으면 `conda activate 가상환경이름` → `pip install "numpy<2" statsmodels` (앞의 `%`를 뺀다). 결과는 같다.

- `%pip install ...`: 시계열 분석 라이브러리 statsmodels를 설치한다.
- `"numpy<2"`: 다른 라이브러리가 numpy를 2.x로 올려 파이토치 1.9.0이 깨지는 것을 막는다.

실행이 끝나면 **Kernel → Restart**를 누르고, 이 셀 맨 앞에 `#`을 붙여 막은 뒤 [셀 1]부터 실행한다.

## [셀 1] ARIMA 학습과 잔차 확인 (책 코드 7-1)

```python
from pandas import read_csv
from datetime import datetime                     # ★ 변경 (책: from pandas import datetime)
from pandas import DataFrame
from statsmodels.tsa.arima.model import ARIMA      # ★ 변경 (책: from statsmodels.tsa.arima_model import ARIMA)
from matplotlib import pyplot

def parser(x):
    return datetime.strptime('199'+x, '%Y-%m')

series = read_csv('sales.csv', header=0, parse_dates=[0], index_col=0, date_parser=parser).squeeze('columns')   # ★ 변경 (책: squeeze=True 인자)
model = ARIMA(series, order=(5,1,0))
model_fit = model.fit()                            # ★ 변경 (책: model.fit(disp=0))
print(model_fit.summary())
residuals = DataFrame(model_fit.resid)
residuals.plot()
pyplot.show()
residuals.plot(kind='kde')
pyplot.show()
print(residuals.describe())
```

- `parser(x)`: `'1-01'` 앞에 `'199'`를 붙여 `1991-01` 날짜로 바꾼다.
- `read_csv(..., parse_dates=[0], index_col=0, date_parser=parser)`: 첫 열을 날짜로 읽어 인덱스로 쓴다.
- `.squeeze('columns')`: 열이 하나뿐인 표를 시리즈(1차원)로 바꾼다.
- `ARIMA(series, order=(5,1,0))`: p=5, d=1, q=0인 ARIMA 모델이다.
- `model_fit.summary()`: 계수, AIC 같은 학습 결과 표를 출력한다.
- `model_fit.resid`: 잔차(실제 - 예측). 선 그래프와 밀도 그래프(`kind='kde'`)로 그린다.
- `residuals.describe()`: 잔차의 개수·평균·표준편차 등을 출력한다. 평균이 0에서 멀면 예측이 한쪽으로 치우친 것이다.

결과: 요약표, 잔차 그래프 2개, 잔차 통계가 나온다. 책은 옛 버전 기준이라 숫자가 조금 다르다(책: `AIC 408.699`, 잔차 `count 35`).

## [셀 2] 한 달씩 예측하며 비교 (책 코드 7-2)

```python
import numpy as np
from pandas import read_csv
from datetime import datetime                     # ★ 변경 (책: from pandas import datetime)
from matplotlib import pyplot
from statsmodels.tsa.arima.model import ARIMA      # ★ 변경 (책: from statsmodels.tsa.arima_model import ARIMA)
from sklearn.metrics import mean_squared_error

def parser(x):
    return datetime.strptime('199'+x, '%Y-%m')

series = read_csv('sales.csv', header=0, parse_dates=[0], index_col=0, date_parser=parser).squeeze('columns')   # ★ 변경 (책: squeeze=True 인자)
X = series.values
X = np.nan_to_num(X)
size = int(len(X) * 0.66)
train, test = X[0:size], X[size:len(X)]
history = [x for x in train]
predictions = list()
for t in range(len(test)):
    model = ARIMA(history, order=(5,1,0))
    model_fit = model.fit()                        # ★ 변경 (책: model.fit(disp=0))
    output = model_fit.forecast()
    yhat = output[0]
    predictions.append(yhat)
    obs = test[t]
    history.append(obs)
    print('predicted=%f, expected=%f' % (yhat, obs))
error = mean_squared_error(test, predictions)
print('Test MSE: %.3f' % error)
pyplot.plot(test)
pyplot.plot(predictions, color='red')
pyplot.show()
```

- `np.nan_to_num(X)`: 빈 값(NaN)을 0으로 바꾼다.
- `size = int(len(X) * 0.66)`: 앞 66%는 훈련, 나머지(13개월)는 테스트다.
- `for t in range(len(test))`: 테스트 달마다 반복한다. 지금까지의 데이터(`history`)로 모델을 다시 학습해 **다음 한 달**만 예측한다.
- `model_fit.forecast()`: 다음 한 시점을 예측한다. `output[0]`이 예측값이다.
- `history.append(obs)`: 실제 값을 기록에 더해 다음 달 예측에 쓴다.
- `mean_squared_error(test, predictions)`: 실제와 예측의 평균 제곱 오차다.
- `pyplot.plot(...)`: 실제 값(기본색)과 예측(빨강)을 함께 그린다.

**▼ 출력값**  결과(책 기준, 숫자는 조금 다를 수 있다):
```
predicted=354.377730, expected=346.300000
...
predicted=522.091111, expected=676.900000
Test MSE: 8074.991
```

---
다음: [02-rnn-cell.md](02-rnn-cell.md)
