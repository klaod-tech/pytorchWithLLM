# 06. 주성분 분석 (PCA) + DBSCAN (교재 3-2-3)

> 출처: 출판사 공식 예제 `chap03/python_3장.ipynb` (코드는 노트북 그대로)
> 3-2-2 밀도 기반 군집 분석(DBSCAN) 코드도 노트북에서는 이 절에 함께 들어 있다.
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (11초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter03
if not exist 03_06_pca_dbscan.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 03_06_pca_dbscan.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter03\03_06_pca_dbscan.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter03` → `03_06_pca_dbscan.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter03` 폴더를 먼저 만든다.

## 핵심 개념

| 구분 | PCA | DBSCAN |
|---|---|---|
| 하는 일 | 특성이 많은 데이터를 **정보를 최대한 살린 채 적은 차원으로 줄임** | 점이 **빽빽하게 모인 곳**을 하나의 군집으로 묶음 |
| 이 절에서 | 17개 특성을 2개(P1, P2)로 줄임 | 줄인 2차원 데이터를 군집화 |
| 주요 값 | `n_components` (줄일 차원 수) | `eps` (이웃으로 볼 거리), `min_samples` (군집이 되려면 필요한 최소 점 개수) |

- DBSCAN은 k를 미리 정하지 않는다. 어느 군집에도 못 들어간 점은 **잡음(-1)**으로 표시한다.

## 준비

창 ②에서 (`chapter03` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter03
curl -L -o "credit card.csv" "https://github.com/gilbutITbook/080289/raw/main/chap03/data/credit%20card.csv"
cd ..
```
- 파일 이름에 띄어쓰기가 있어서 따옴표로 감싼다.
- **경로**: [셀 2]의 `'../chap03/data/credit card.csv'` → `'credit card.csv'` — 코드에 이미 반영함(`# ★ 변경`)
- 추가 설치 없음

---

## [셀 1] 라이브러리 불러오기

```python
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
  
from sklearn.cluster import DBSCAN 
from sklearn.preprocessing import StandardScaler 
from sklearn.preprocessing import normalize 
from sklearn.decomposition import PCA
```

## [셀 2] 데이터 불러오기와 빈 값 채우기

```python
X = pd.read_csv('credit card.csv')   # ★ 변경 (책: '../chap03/data/credit card.csv')
X = X.drop('CUST_ID', axis = 1) 
X.fillna(method ='ffill', inplace = True) 
print(X.head())
```

- `X.drop('CUST_ID', axis = 1)`: 분석에 필요 없는 고객 ID 열을 지운다.
- `X.fillna(method='ffill', inplace=True)`: 빈 값을 바로 위 행의 값으로 채운다.

## [셀 3] 스케일 조정 → 정규화 → PCA로 2차원 축소

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_normalized = normalize(X_scaled) 
X_normalized = pd.DataFrame(X_normalized)
pca = PCA(n_components = 2)
X_principal = pca.fit_transform(X_normalized)
X_principal = pd.DataFrame(X_principal) 
X_principal.columns = ['P1', 'P2'] 
print(X_principal.head())
```

- `StandardScaler().fit_transform(X)`: 열마다 평균 0, 표준편차 1로 맞춘다.
- `normalize(X_scaled)`: 행마다 벡터 길이가 1이 되도록 맞춘다.
- `PCA(n_components = 2)`: 2차원으로 줄이는 PCA를 만든다.
- `pca.fit_transform(...)`: 주성분을 찾고 데이터를 2차원으로 바꾼다.
- `X_principal.columns = ['P1', 'P2']`: 두 주성분 열에 이름을 붙인다.

**▼ 출력값**
```
         P1        P2
0 -0.489949 -0.679976
1 -0.519099  0.544827
2  0.330633  0.268880
3 -0.481657 -0.097610
4 -0.563512 -0.482506
```

## [셀 4] DBSCAN 군집화 (min_samples=3)

```python
db_default = DBSCAN(eps = 0.0375, min_samples = 3).fit(X_principal)
labels = db_default.labels_
```

- `eps = 0.0375`: 이 거리 안에 있는 점을 이웃으로 본다.
- `min_samples = 3`: 이웃이 3개 이상이면 군집의 중심이 될 수 있다.
- `db_default.labels_`: 점마다 붙은 군집 번호이다. `-1`은 잡음이다.

## [셀 5] 결과 그리기

```python
colours = {} 
colours[0] = 'y'
colours[1] = 'g'
colours[2] = 'b'
colours[-1] = 'k'
  
cvec = [colours[label] for label in labels]
  
r = plt.scatter(X_principal['P1'], X_principal['P2'], color ='y'); 
g = plt.scatter(X_principal['P1'], X_principal['P2'], color ='g'); 
b = plt.scatter(X_principal['P1'], X_principal['P2'], color ='b'); 
k = plt.scatter(X_principal['P1'], X_principal['P2'], color ='k'); 
  
plt.figure(figsize =(9, 9)) 
plt.scatter(X_principal['P1'], X_principal['P2'], c = cvec) 
  
plt.legend((r, g, b, k), ('Label 0', 'Label 1', 'Label 2', 'Label -1'))
plt.show()
```

- `colours[...] = ...`: 군집 번호마다 색을 정한다(0 노랑, 1 초록, 2 파랑, -1 잡음은 검정).
- `cvec = [colours[label] for label in labels]`: 점마다 칠할 색 목록을 만든다.
- `r = plt.scatter(..., color='y')` 등 4줄: 범례에 쓸 색 견본을 만들려고 그리는 그래프이다.
- `plt.figure(figsize=(9, 9))`: 실제 결과를 그릴 새 그림을 만든다.
- `plt.scatter(..., c = cvec)`: 점을 군집별 색으로 찍는다.
- `plt.legend(...)`: 범례를 붙인다.

그림이 **2개** 나온다. 첫 번째는 범례 견본용이고, 두 번째가 실제 결과이다.

## [셀 6] min_samples=50으로 다시 군집화

```python
db = DBSCAN(eps = 0.0375, min_samples = 50).fit(X_principal) 
labels1 = db.labels_

colours1 = {} 
colours1[0] = 'r'
colours1[1] = 'g'
colours1[2] = 'b'
colours1[3] = 'c'
colours1[4] = 'y'
colours1[5] = 'm'
colours1[-1] = 'k'
  
cvec = [colours1[label] for label in labels1] 
colors1 = ['r', 'g', 'b', 'c', 'y', 'm', 'k' ] 
  
r = plt.scatter(
    X_principal['P1'], X_principal['P2'], marker ='o', color = colors1[0]) 
g = plt.scatter( 
    X_principal['P1'], X_principal['P2'], marker ='o', color = colors1[1]) 
b = plt.scatter( 
    X_principal['P1'], X_principal['P2'], marker ='o', color = colors1[2]) 
c = plt.scatter( 
    X_principal['P1'], X_principal['P2'], marker ='o', color = colors1[3]) 
y = plt.scatter( 
    X_principal['P1'], X_principal['P2'], marker ='o', color = colors1[4]) 
m = plt.scatter( 
    X_principal['P1'], X_principal['P2'], marker ='o', color = colors1[5]) 
k = plt.scatter( 
    X_principal['P1'], X_principal['P2'], marker ='o', color = colors1[6]) 
  
plt.figure(figsize =(9, 9)) 
plt.scatter(X_principal['P1'], X_principal['P2'], c = cvec) 
plt.legend((r, g, b, c, y, m, k), 
           ('Label 0', 'Label 1', 'Label 2', 'Label 3', 'Label 4', 'Label 5', 'Label -1'), 
           scatterpoints = 1, 
           loc ='upper left', 
           ncol = 3, 
           fontsize = 8) 
plt.show()
```

- `min_samples = 50`: 군집이 되기 위한 조건을 엄격하게 바꿨다. 그만큼 군집 모양이 달라진다.
- `colours1`: 군집이 최대 6개(0~5)까지 나올 수 있어서 색을 7개 준비한다.
- `plt.legend(..., ncol = 3, fontsize = 8)`: 범례를 3열, 작은 글씨로 왼쪽 위에 붙인다.

## [셀 7] min_samples=100으로 다시 군집화

[셀 6]과 코드가 같고, **첫 줄만** 아래처럼 바뀐다. [셀 6] 전체를 복사해 첫 줄만 고쳐 쓰면 된다.

```python
db = DBSCAN(eps = 0.0375, min_samples = 100).fit(X_principal)
```

`min_samples`를 3 → 50 → 100으로 늘리면, 군집으로 인정받기 어려워져 검정(잡음) 점이 늘어나는 것을 비교해 볼 수 있다.

---
다음: [../chapter4/README.md](../chapter4/README.md)
