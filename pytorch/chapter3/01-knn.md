# 01. K-최근접 이웃 (KNN) (교재 3-1-1)

> 출처: 출판사 공식 예제 `chap03/python_3장.ipynb` (코드는 노트북 그대로)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (10초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter03
if not exist 03_01_knn.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 03_01_knn.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter03\03_01_knn.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter03` → `03_01_knn.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter03` 폴더를 먼저 만든다.

## 핵심 개념

- 새 데이터와 **가장 가까운 k개**의 데이터를 찾아 다수결로 분류한다.
- k가 너무 작으면 잡음에 휘둘리고, 너무 크면 경계가 뭉개진다. 그래서 여러 k로 실험해서 고른다.

## 준비

창 ②에서 (`chapter03` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter03
curl -L -o iris.data https://github.com/gilbutITbook/080289/raw/main/chap03/data/iris.data
cd ..
```
- **경로**: [셀 1]의 `'../chap03/data/iris.data'` → `'iris.data'` — 코드에 이미 반영함(`# ★ 변경`)
- 추가 설치 없음

---

## [셀 1] 라이브러리와 데이터 불러오기

```python
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn import metrics
names = ['sepal-length', 'sepal-width', 'petal-length', 'petal-width', 'Class']
dataset = pd.read_csv('iris.data', names=names)  # ★ 변경 (책: '../chap03/data/iris.data')
```

- `names = [...]`: `iris.data`에는 열 이름 줄이 없어서 열 이름을 직접 정한다.
- `pd.read_csv(..., names=names)`: 파일을 읽으면서 위 이름을 열 이름으로 붙인다.

## [셀 2] 입력·정답 분리, 훈련/테스트 분리

```python
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, 4].values

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20)
```

- `dataset.iloc[:, :-1].values`: 마지막 열을 뺀 4개 열(꽃받침·꽃잎 크기)을 입력 X로 쓴다.
- `dataset.iloc[:, 4].values`: 5번째 열(품종)을 정답 y로 쓴다.
- `train_test_split(..., test_size=0.20)`: 80%는 훈련용, 20%는 테스트용으로 나눈다.

## [셀 3] 표준화 (스케일 맞추기)

```python
from sklearn.preprocessing import StandardScaler
s = StandardScaler()

X_train = s.fit_transform(X_train)
X_test = s.fit_transform(X_test)
```

- `StandardScaler()`: 각 특성의 평균을 0, 표준편차를 1로 맞추는 도구이다. KNN은 거리를 쓰기 때문에 단위를 맞춰야 한다.
- `s.fit_transform(X_train)`: 훈련 데이터의 평균·표준편차를 구하고 그 값으로 변환한다.

## [셀 4] KNN 모델 학습

```python
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=50)
knn.fit(X_train, y_train)
```

- `KNeighborsClassifier(n_neighbors=50)`: 가까운 이웃 50개를 보고 분류하는 모델을 만든다.
- `knn.fit(X_train, y_train)`: 훈련 데이터를 저장한다(KNN은 따로 계산하지 않고 데이터를 기억해 둠).

**▼ 출력값**
```
KNeighborsClassifier(n_neighbors=50)
```

## [셀 5] 정확도 확인

```python
from sklearn.metrics import accuracy_score
y_pred = knn.predict(X_test)
print("정확도: {}".format( accuracy_score(y_test, y_pred)))
```

**▼ 출력값**
```
정확도: 0.9333333333333333
```

## [셀 6] 최적의 k 찾기 (k = 1~10)

```python
k=10
acc_array=np.zeros(k)
for k in np.arange(1,k+1,1): 
    classifier = KNeighborsClassifier(n_neighbors=k).fit(X_train,y_train) 
    y_pred = classifier.predict(X_test)
    acc = metrics.accuracy_score(y_test, y_pred)
    acc_array[k-1]=acc 

max_acc=np.amax(acc_array)
acc_list=list(acc_array)
k=acc_list.index(max_acc)
print("정확도 ", max_acc, "으로 최적의 k는", k+1, "입니다.")
```

- `acc_array=np.zeros(k)`: k별 정확도를 담을 길이 10짜리 배열을 만든다.
- `for k in np.arange(1,k+1,1)`: k를 1부터 10까지 바꿔 가며 반복한다.
- `acc_array[k-1]=acc`: k번째 정확도를 저장한다(인덱스는 0부터라 k-1).
- `np.amax(acc_array)`: 가장 높은 정확도를 찾는다.
- `acc_list.index(max_acc)`: 가장 높은 정확도가 몇 번째인지 찾는다. 실제 k는 `+1`한 값이다.

**▼ 출력값**
```
정확도  1.0 으로 최적의 k는 1 입니다.
```

---
다음: [02-svm.md](02-svm.md)
