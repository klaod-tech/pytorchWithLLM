# 05. K-평균 군집화 (교재 3-2-1)

> 출처: 출판사 공식 예제 `chap03/python_3장.ipynb` (코드는 노트북 그대로)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (11초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter03
if not exist 03_05_kmeans.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 03_05_kmeans.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter03\03_05_kmeans.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter03` → `03_05_kmeans.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter03` 폴더를 먼저 만든다.

## 핵심 개념

- 정답 없이 데이터를 **k개 그룹**으로 묶는다(비지도 학습).
- 과정: 중심점 k개를 정함 → 각 데이터를 가장 가까운 중심에 배정 → 중심을 다시 계산 → 변화가 없을 때까지 반복
- k는 사람이 정해야 해서 **엘보 방법**(그래프가 꺾이는 지점)으로 고른다.

## 준비

창 ②에서 (`chapter03` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter03
curl -L -o "sales data.csv" "https://github.com/gilbutITbook/080289/raw/main/chap03/data/sales%20data.csv"
cd ..
```
- 파일 이름에 띄어쓰기가 있어서 따옴표로 감싼다.
- **경로**: [셀 2]의 `'../chap03/data/sales data.csv'` → `'sales data.csv'` — 코드에 이미 반영함(`# ★ 변경`)
- 추가 설치 없음

---

## [셀 1] 라이브러리 불러오기

```python
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
```

## [셀 2] 데이터 불러오기

```python
data = pd.read_csv('sales data.csv')  # ★ 변경 (책: '../chap03/data/sales data.csv')
data.head()
```

**▼ 출력값**
```
   Channel  Region  Fresh  Milk  Grocery  Frozen  Detergents_Paper  Delicassen
0        2       3  12669  9656     7561     214              2674        1338
1        2       3   7057  9810     9568    1762              3293        1776
...
```

도매 고객별 상품군(신선식품, 우유, 식료품 등) 구매 금액 데이터이다.

## [셀 3] 범주형 열을 원-핫 인코딩

```python
categorical_features = ['Channel', 'Region']
continuous_features = ['Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents_Paper', 'Delicassen']

for col in categorical_features:
    dummies = pd.get_dummies(data[col], prefix=col)
    data = pd.concat([data, dummies], axis=1)
    data.drop(col, axis=1, inplace=True)
data.head()
```

- `categorical_features`: 숫자이지만 의미는 "종류"인 열(유통 채널, 지역)이다.
- `pd.get_dummies(data[col], prefix=col)`: 종류마다 0/1 열을 만든다(예: `Channel_1`, `Channel_2`).
- `pd.concat([data, dummies], axis=1)`: 새 열들을 오른쪽에 붙인다.
- `data.drop(col, axis=1, inplace=True)`: 원래 열은 지운다.

## [셀 4] 0~1 범위로 정규화

```python
mms = MinMaxScaler()
mms.fit(data)
data_transformed = mms.transform(data)
```

- `MinMaxScaler()`: 각 열을 최솟값 0, 최댓값 1 범위로 바꾼다. 금액처럼 큰 값이 거리 계산을 독차지하지 않게 한다.
- `mms.fit(data)`: 열마다 최솟값·최댓값을 구한다.
- `mms.transform(data)`: 구한 값으로 변환한다.

## [셀 5] 엘보 방법으로 적당한 k 찾기

```python
mms = MinMaxScaler()
mms.fit(data)
data_transformed = mms.transform(data)

Sum_of_squared_distances = []
K = range(1,15)
for k in K:
    km = KMeans(n_clusters=k)
    km = km.fit(data_transformed)
    Sum_of_squared_distances.append(km.inertia_)

plt.plot(K, Sum_of_squared_distances, 'bx-')
plt.xlabel('k')
plt.ylabel('Sum_of_squared_distances')
plt.title('Optimal k')
plt.show()
```

- 앞 3줄: [셀 4]와 같은 정규화이다(노트북에 중복으로 들어 있음).
- `K = range(1,15)`: k를 1부터 14까지 바꿔 본다.
- `KMeans(n_clusters=k)`: k개 그룹으로 묶는 모델을 만든다.
- `km.inertia_`: 각 데이터와 자기 그룹 중심 사이 거리 제곱의 합이다. 작을수록 그룹이 촘촘하다.
- `plt.plot(K, ..., 'bx-')`: k에 따른 inertia를 파란 x 표시와 선으로 그린다.

그래프가 급하게 내려가다 **완만해지기 시작하는 k**(팔꿈치 모양)가 적당한 그룹 수이다. 실행할 때마다 그래프 모양이 조금씩 다르다.

---
다음: [06-pca-dbscan.md](06-pca-dbscan.md)
