# 04. 로지스틱 회귀와 선형 회귀 (교재 3-1-4)

> 출처: 출판사 공식 예제 `chap03/python_3장.ipynb` (코드는 노트북 그대로)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (11초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter03
if not exist 03_04_regression.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 03_04_regression.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter03\03_04_regression.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter03` → `03_04_regression.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter03` 폴더를 먼저 만든다.

## 핵심 개념

| 구분 | 로지스틱 회귀 | 선형 회귀 |
|---|---|---|
| 하는 일 | **분류** (어느 클래스인지) | **값 예측** (연속된 숫자) |
| 출력 | 0~1 사이 확률 → 클래스 | 직선 위의 값 |
| 이 절의 예제 | 손글씨 숫자(0~9) 분류 | 최저 기온으로 최고 기온 예측 |

## 준비

창 ②에서 (`chapter03` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter03
curl -L -o weather.csv https://github.com/gilbutITbook/080289/raw/main/chap03/data/weather.csv
cd ..
```
- 로지스틱 회귀는 sklearn 내장 `load_digits`라 내려받을 필요 없다.
- **경로**: [셀 8]의 `'../chap03/data/weather.csv'` → `'weather.csv'` — 코드에 이미 반영함(`# ★ 변경`)
- 추가 설치 없음

---

# 로지스틱 회귀

## [셀 1] 데이터 불러오기

```python
%matplotlib inline
from sklearn.datasets import load_digits
digits = load_digits()
print("Image Data Shape" , digits.data.shape)
print("Label Data Shape", digits.target.shape)
```

- `load_digits()`: 8×8 픽셀 손글씨 숫자 이미지 1797장을 불러온다.
- `digits.data.shape`: (1797, 64): 이미지 한 장이 64개 숫자로 펼쳐져 있다.
- `digits.target.shape`: (1797,): 각 이미지의 정답 숫자이다.

**▼ 출력값**
```
Image Data Shape (1797, 64)
Label Data Shape (1797,)
```

## [셀 2] 이미지 5장 그려 보기

```python
import numpy as np 
import matplotlib.pyplot as plt

plt.figure(figsize=(20,4))
for index, (image, label) in enumerate(zip(digits.data[0:5], digits.target[0:5])):
    plt.subplot(1, 5, index + 1)
    plt.imshow(np.reshape(image, (8,8)), cmap=plt.cm.gray)
    plt.title('Training: %i\n' % label, fontsize = 20)
```

- `zip(digits.data[0:5], digits.target[0:5])`: 앞의 5장과 정답을 짝지어 꺼낸다.
- `plt.subplot(1, 5, index + 1)`: 1행 5열 칸 중 몇 번째에 그릴지 정한다.
- `np.reshape(image, (8,8))`: 64개로 펼쳐진 값을 다시 8×8 이미지로 바꾼다.
- `plt.title('Training: %i\n' % label)`: 각 그림 위에 정답 숫자를 쓴다.

실행하면 0~4 손글씨 이미지 5장이 나온다.

## [셀 3] 분리하고 학습

```python
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(digits.data, digits.target, test_size=0.25, random_state=0)

from sklearn.linear_model import LogisticRegression
logisticRegr = LogisticRegression()
logisticRegr.fit(x_train, y_train)
```

- `test_size=0.25, random_state=0`: 25%를 테스트용으로 나누고, 나누는 방식을 고정한다.
- `LogisticRegression()`: 로지스틱 회귀 모델을 만든다.
- `.fit(x_train, y_train)`: 학습한다.

**▼ 출력값**
```
LogisticRegression()
```

> 출력값 위에 분홍색 `ConvergenceWarning: lbfgs failed to converge`가 함께 나올 수 있다. 오류가 아니라 경고이고(반복 횟수가 기본값 100번에서 멈췄다는 뜻), 다음 셀은 그대로 실행된다.

## [셀 4] 일부 예측해 보기

```python
logisticRegr.predict(x_test[0].reshape(1,-1))
logisticRegr.predict(x_test[0:10])
```

- `x_test[0].reshape(1,-1)`: 한 장만 예측할 때도 (1, 64)처럼 2차원으로 넣어야 한다.
- `predict(x_test[0:10])`: 10장을 예측한다. 셀의 마지막 줄만 화면에 나온다.

**▼ 출력값**
```
array([2, 8, 2, 6, 6, 7, 1, 9, 8, 5])
```

## [셀 5] 정확도

```python
predictions = logisticRegr.predict(x_test)
score = logisticRegr.score(x_test, y_test)
print(score)
```

- `logisticRegr.score(x_test, y_test)`: 테스트 데이터로 정확도를 바로 계산한다.

**▼ 출력값**
```
0.9511111111111111
```

## [셀 6] 혼동 행렬 히트맵

```python
import numpy as np 
import seaborn as sns
from sklearn import metrics

cm = metrics.confusion_matrix(y_test, predictions)
plt.figure(figsize=(9,9))
sns.heatmap(cm, annot=True, fmt=".3f", linewidths=.5, square = True, cmap = 'Blues_r');
plt.ylabel('Actual label');
plt.xlabel('Predicted label');
all_sample_title = 'Accuracy Score: {0}'.format(score)
plt.title(all_sample_title, size = 15);
plt.show();
```

- `metrics.confusion_matrix(...)`: 10×10 혼동 행렬을 만든다.
- `sns.heatmap(cm, annot=True, ...)`: 색으로 칠한 표로 그리고, 칸마다 숫자를 쓴다.
- `fmt=".3f"`: 칸의 숫자를 소수점 3자리로 쓴다.
- `plt.title(...)`: 제목에 정확도를 넣는다.

---

# 선형 회귀

## [셀 7] 라이브러리 불러오기

```python
import pandas as pd  
import numpy as np  
import matplotlib.pyplot as plt  
import seaborn as seabornInstance 
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LinearRegression
from sklearn import metrics
%matplotlib inline
```

## [셀 8] 데이터 불러오기

```python
dataset = pd.read_csv('weather.csv')  # ★ 변경 (책: '../chap03/data/weather.csv')
```

## [셀 9] 최저 기온과 최고 기온 관계 그려 보기

```python
dataset.plot(x='MinTemp', y='MaxTemp', style='o')  
plt.title('MinTemp vs MaxTemp')  
plt.xlabel('MinTemp')  
plt.ylabel('MaxTemp') 
plt.show()
```

- `dataset.plot(x=..., y=..., style='o')`: x축 최저 기온, y축 최고 기온으로 점을 찍는다. 오른쪽 위로 올라가는 모양이면 직선으로 예측할 만하다.

## [셀 10] 분리하고 학습

```python
X = dataset['MinTemp'].values.reshape(-1,1)
y = dataset['MaxTemp'].values.reshape(-1,1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
regressor = LinearRegression()
regressor.fit(X_train, y_train)
```

- `.values.reshape(-1,1)`: (N,) 모양을 (N, 1)로 바꾼다. sklearn은 입력이 2차원이어야 한다.
- `LinearRegression()`: 선형 회귀 모델을 만든다.
- `regressor.fit(...)`: 데이터에 가장 잘 맞는 직선을 찾는다.

**▼ 출력값**
```
LinearRegression()
```

## [셀 11] 실제값과 예측값 비교

```python
y_pred = regressor.predict(X_test)
df = pd.DataFrame({'Actual': y_test.flatten(), 'Predicted': y_pred.flatten()})
df
```

- `.flatten()`: (N, 1)을 다시 1차원으로 펴서 표에 넣는다.
- `pd.DataFrame({...})`: 실제값과 예측값을 두 열로 나란히 보여 준다.

**▼ 출력값**
```
    Actual  Predicted
0     25.2  23.413030
1     11.5  13.086857
...
73    12.2  14.070302

[74 rows x 2 columns]
```

## [셀 12] 회귀선 그리기

```python
plt.scatter(X_test, y_test,  color='gray')
plt.plot(X_test, y_pred, color='red', linewidth=2)
plt.show()
```

회색 점은 실제값이고, 빨간 선은 모델이 찾은 직선이다.

## [셀 13] 오차 계산

```python
print('평균제곱법:', metrics.mean_squared_error(y_test, y_pred))  
print('루트 평균제곱법:', np.sqrt(metrics.mean_squared_error(y_test, y_pred)))
```

- `mean_squared_error`: (실제 - 예측)²의 평균(MSE)이다.
- `np.sqrt(...)`: MSE의 제곱근(RMSE)이다. 원래 단위(℃)로 오차를 볼 수 있다.

**▼ 출력값**
```
평균제곱법: 17.011877668640622
루트 평균제곱법: 4.124545753006096
```

예측이 평균 4℃ 정도 빗나간다는 뜻이다.

---
다음: [05-kmeans.md](05-kmeans.md)
