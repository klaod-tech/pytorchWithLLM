# 01. K-평균 군집화 (파이토치) (교재 11-2-1)

> 출처: 출판사 공식 예제 `chap11/python_11장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#11.2.1 K-Means`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (10초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter11
if not exist 11_01_kmeans.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 11_01_kmeans.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter11\11_01_kmeans.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter11` → `11_01_kmeans.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter11` 폴더를 먼저 만든다.

## 핵심 개념

- **K-평균**: 데이터를 k개 그룹으로 묶는다. 중심점 정하기 → 가까운 중심에 배정 → 중심 다시 계산을 반복한다(3장 3-2-1과 같은 원리).
- 이 절: `kmeans_pytorch` 라이브러리로 **파이토치 텐서**에서 K-평균을 돌려 붓꽃 데이터를 3개 군집으로 나눈다.

## 준비

창 ②에서 (`chapter11` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter11
curl -L -o iris.csv https://github.com/gilbutITbook/080289/raw/main/chap11/data/iris.csv
cd ..
```
- 경로: [셀 2]의 `'../chap11/data/iris.csv'` → `'iris.csv'` — 코드에 이미 반영함(`# ★ 변경`)
- 추가 설치: `kmeans-pytorch`(아래 [셀 0]).

---

## [셀 0] 추가 설치 (책에 없음)

```python
%pip install "numpy<2" kmeans-pytorch
```

> 이 셀은 **주피터 노트북 셀에 입력한다**(Anaconda Prompt가 아님). 창 ②에서 하고 싶으면 `conda activate 가상환경이름` → `pip install "numpy<2" kmeans-pytorch` (앞의 `%`를 뺀다). 결과는 같다.

- `%pip install ...`: 파이토치용 K-평균 라이브러리 `kmeans_pytorch`를 설치한다(공식 저장소 `chap11/data`의 `.whl` 파일과 같은 0.3 버전).
- `"numpy<2"`: 다른 라이브러리가 numpy를 2.x로 올려 파이토치 1.9.0이 깨지는 것을 막는다.

실행이 끝나면 **Kernel → Restart**를 누르고, 이 셀 맨 앞에 `#`을 붙여 막은 뒤 [셀 1]부터 실행한다.

## [셀 1] 라이브러리 불러오기

```python
#!pip install kmeans_pytorch
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from kmeans_pytorch import kmeans, kmeans_predict
import matplotlib.pyplot as plt
```

- `from kmeans_pytorch import kmeans, kmeans_predict`: 군집화 함수와, 학습한 중심으로 새 데이터를 배정하는 함수.

## [셀 2] 데이터 불러오기

```python
df = pd.read_csv('iris.csv')  # ★ 변경 (책: '../chap11/data/iris.csv')
df.info()
print('------------------------------------------')
print(df)
```

- `df.info()`: 열 이름, 개수, 자료형을 본다. `Id`, 꽃받침·꽃잎 길이·너비, `Species` 6개 열.

**▼ 출력값**
```
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 150 entries, 0 to 149
Data columns (total 6 columns):
 #   Column         Non-Null Count  Dtype  
---  ------         --------------  -----  
 0   Id             150 non-null    int64  
 1   SepalLengthCm  150 non-null    float64
 2   SepalWidthCm   150 non-null    float64
...
[150 rows x 6 columns]
```

## [셀 3] 품종을 원-핫 인코딩

```python
data=pd.get_dummies(df, columns=['Species'])
data
```

- `pd.get_dummies(df, columns=['Species'])`: 품종 열을 3개 열(0/1)로 바꾼다. 모두 8개 열이 된다.

**▼ 출력값**
```
      Id  SepalLengthCm  SepalWidthCm  PetalLengthCm  PetalWidthCm  \
0      1            5.1           3.5            1.4           0.2   
1      2            4.9           3.0            1.4           0.2   
2      3            4.7           3.2            1.3           0.2   
3      4            4.6           3.1            1.5           0.2   
4      5            5.0           3.6            1.4           0.2   
...
[150 rows x 8 columns]
```

## [셀 4] 훈련/테스트 분리

```python
from sklearn.model_selection import train_test_split
x, y = train_test_split(data, test_size=0.2, random_state=123)
```

- `test_size=0.2, random_state=123`: 120개는 군집화에, 30개는 예측에 쓴다.

## [셀 5] 장치

```python
if torch.cuda.is_available():
    device = torch.device('cuda:0')
else:
    device = torch.device('cpu')
```

## [셀 6] 표준화

```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit(data).transform(x)
y_scaled = scaler.fit(y).transform(y)
```

- `StandardScaler`로 평균 0, 표준편차 1로 바꾼다.
- `scaler.fit(data).transform(x)`: 전체 데이터 기준으로 훈련 데이터를 바꾼다.

## [셀 7] 넘파이 → 텐서

```python
x = torch.from_numpy(X_scaled)
y = torch.from_numpy(y_scaled)
```

- `torch.from_numpy(...)`: 넘파이 배열을 텐서로 바꾼다.

## [셀 8] 크기 확인

```python
print(x.size())
print(y.size())
print(x)
```

- (120, 8), (30, 8).

**▼ 출력값**
```
torch.Size([120, 8])
torch.Size([30, 8])
tensor([[ 1.2817e+00,  1.8862e+00, -5.8776e-01,  1.3314e+00,  9.2206e-01,
         -7.0711e-01, -7.0711e-01,  1.4142e+00],
...
         -7.0711e-01, -7.0711e-01,  1.4142e+00]], dtype=torch.float64)
```

## [셀 9] K-평균 실행

```python
num_clusters = 3
cluster_ids_x, cluster_centers = kmeans(
    X=x, num_clusters=num_clusters, distance='euclidean', device=device
)
```

- `num_clusters = 3`: 3개 군집.
- `distance='euclidean'`: 유클리드 거리로 가까운 중심을 고른다.
- 군집 번호(`cluster_ids_x`)와 중심(`cluster_centers`)을 돌려준다.

**▼ 출력값**
```
running k-means on cpu..
```

## [셀 10] 군집 번호와 중심 확인

```python
print(cluster_ids_x)
print(cluster_centers)
```

**▼ 출력값**
```
tensor([2, 2, 1, 1, 0, 0, 2, 1, 1, 0, 0, 1, 2, 2, 2, 2, 2, 0, 1, 1, 2, 1, 1, 0,
        0, 0, 0, 2, 0, 2, 1, 2, 0, 1, 1, 2, 0, 2, 2, 1, 0, 0, 2, 1, 2, 0, 0, 1,
        2, 2, 1, 1, 0, 0, 2, 1, 1, 0, 1, 0, 2, 1, 2, 1, 1, 0, 1, 1, 0, 2, 0, 0,
        0, 1, 1, 0, 2, 1, 1, 0, 0, 0, 2, 0, 0, 0, 2, 1, 1, 0, 2, 2, 2, 2, 1, 0,
        1, 0, 0, 1, 0, 2, 0, 2, 2, 1, 0, 1, 2, 2, 0, 0, 2, 2, 0, 1, 0, 0, 2, 2])
tensor([[-0.0063,  0.1292, -0.6246,  0.2742,  0.1631, -0.7071,  1.4142, -0.7071],
        [-1.1850, -1.0022,  0.8757, -1.3028, -1.2384,  1.4142, -0.7071, -0.7071],
        [ 1.1509,  0.9013, -0.2199,  1.0354,  1.0906, -0.7071, -0.7071,  1.4142]])
```

## [셀 11] 테스트 데이터 배정

```python
cluster_ids_y = kmeans_predict(
    y, cluster_centers, 'euclidean', device=device
)
```

- `kmeans_predict(y, cluster_centers, ...)`: 30개 테스트 데이터를 가장 가까운 중심에 배정한다.

**▼ 출력값**
```
predicting on cpu..
```

## [셀 12] 배정 결과 확인

```python
print(cluster_ids_y)
```

**▼ 출력값**
```
tensor([0, 2, 2, 0, 1, 2, 0, 1, 1, 0, 2, 1, 0, 2, 2, 2, 1, 1, 0, 1, 1, 2, 1, 2,
        1, 1, 1, 2, 2, 1])
```

## [셀 13] 산점도

```python
plt.figure(figsize=(4, 3), dpi=160)
plt.scatter(y[:, 0], y[:, 1],c=cluster_ids_y, cmap='viridis', marker='x')

plt.scatter(
    cluster_centers[:, 0], cluster_centers[:, 1],
    c='white',
    alpha=0.6,
    edgecolors='black',
    linewidths=2
)

plt.tight_layout()
plt.show()
```

- `plt.scatter(y[:, 0], y[:, 1], c=cluster_ids_y, marker='x')`: 테스트 데이터를 군집 색으로 그린다.
- 흰 원: 군집 중심.

군집별 색의 x 표시와 중심(흰 원) 산점도가 나온다.

---
다음: [02-gmm.md](02-gmm.md)
