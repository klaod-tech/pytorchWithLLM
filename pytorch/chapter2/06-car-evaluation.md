# 06. 파이토치 코드 맛보기 (교재 2-4)

> 출처: 출판사 공식 예제 `chap02/python_2장.ipynb` (코드는 노트북 그대로)
> 데이터: `car_evaluation.csv` — https://github.com/gilbutITbook/080289 의 `chap02/data/` 폴더에 있다.
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (12초) — `⏱ 빨리 돌리기` 적용, 데이터·가중치 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter02
if not exist 02_06_car_evaluation.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 02_06_car_evaluation.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter02\02_06_car_evaluation.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter02` → `02_06_car_evaluation.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter02` 폴더를 먼저 만든다.

## 핵심 개념

- 자동차 정보(가격, 유지비, 문 개수, 탑승 인원, 트렁크 크기, 안전성)로 자동차 **등급(output)**을 분류한다.
- 흐름: **데이터 불러오기 → 범주형을 숫자로 변환 → 임베딩 크기 정하기 → 훈련/테스트 분리 → 모델 정의 → 훈련 → 평가**

| 열 | 뜻 | 값 예시 |
|---|---|---|
| price | 가격 | vhigh, high, med, low |
| maint | 유지비 | vhigh, high, med, low |
| doors | 문 개수 | 2, 3, 4, 5more |
| persons | 탑승 인원 | 2, 4, more |
| lug_capacity | 트렁크 크기 | small, med, big |
| safety | 안전성 | low, med, high |
| output | 등급 (맞혀야 할 값) | unacc, acc, good, vgood |

## 준비

창 ②에서 (`chapter02` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter02
curl -L -o car_evaluation.csv https://github.com/gilbutITbook/080289/raw/main/chap02/data/car_evaluation.csv
cd ..
```
- **경로**: [셀 2]의 `r'../chap02/data/car_evaluation.csv'` → `r'car_evaluation.csv'` — 코드에 이미 반영함(`# ★ 변경`)
- 추가 설치 없음

---

## [셀 1] 라이브러리 불러오기

```python
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
%matplotlib inline
```

- `torch`, `torch.nn`: 파이토치 본체와 신경망 층 모음이다.
- `numpy`, `pandas`: 수치 계산과 표 데이터를 다룬다.
- `matplotlib`, `seaborn`: 그래프를 그린다.
- `%matplotlib inline`: 그래프를 노트북 안에 표시한다. `%`는 한 개만 쓴다.

## [셀 2] 데이터 불러오기

```python
dataset = pd.read_csv(r'car_evaluation.csv')  # ★ 변경 (책: r'../chap02/data/car_evaluation.csv')
```

- `pd.read_csv(r'...')`: CSV 파일을 읽는다. `r`을 붙이면 경로의 `\`를 그대로 읽는다.

## [셀 3] 데이터 확인

```python
dataset.head()
```

`head()`는 처음 5행을 보여 준다.

**▼ 출력값**
```
   price  maint doors persons lug_capacity safety output
0  vhigh  vhigh     2       2        small    low  unacc
1  vhigh  vhigh     2       2        small    med  unacc
2  vhigh  vhigh     2       2        small   high  unacc
3  vhigh  vhigh     2       2          med    low  unacc
4  vhigh  vhigh     2       2          med    med  unacc
```

## [셀 4] 등급 분포를 파이 차트로 그리기

```python
fig_size = plt.rcParams["figure.figsize"]
fig_size[0] = 8
fig_size[1] = 6
plt.rcParams["figure.figsize"] = fig_size
dataset.output.value_counts().plot(kind='pie', autopct='%0.05f%%', colors=['lightblue', 'lightgreen', 'orange', 'pink'], explode=(0.05, 0.05, 0.05,0.05))
```

- `plt.rcParams["figure.figsize"]`: 그래프 크기 설정을 가져와 가로 8, 세로 6으로 바꾼다.
- `dataset.output.value_counts()`: 등급별 개수를 센다.
- `.plot(kind='pie', ...)`: 파이 차트를 그린다.
- `autopct='%0.05f%%'`: 조각마다 비율(%)을 표시한다.
- `explode=(0.05, ...)`: 조각을 조금씩 떨어뜨려 보기 좋게 한다.

## [셀 5] 범주형 열 목록

```python
categorical_columns = ['price', 'maint', 'doors', 'persons', 'lug_capacity', 'safety']
```

입력으로 쓸 6개 열이다. 모두 문자로 된 **범주형** 데이터이다.

## [셀 6] 범주형(category) 자료형으로 변환

```python
for category in categorical_columns:
    dataset[category] = dataset[category].astype('category')
```

- `.astype('category')`: 각 열을 판다스의 범주형 자료형으로 바꾼다. 그래야 다음 셀에서 숫자 코드를 얻을 수 있다.

## [셀 7] 범주를 숫자로 바꿔 하나의 배열로 합치기

```python
price = dataset['price'].cat.codes.values
maint = dataset['maint'].cat.codes.values
doors = dataset['doors'].cat.codes.values
persons = dataset['persons'].cat.codes.values
lug_capacity = dataset['lug_capacity'].cat.codes.values
safety = dataset['safety'].cat.codes.values

categorical_data = np.stack([price, maint, doors, persons, lug_capacity, safety], 1)
categorical_data[:10]
```

- `.cat.codes.values`: 범주를 0, 1, 2… 숫자로 바꿔 넘파이 배열로 꺼낸다(알파벳 순서대로 번호를 매김).
- `np.stack([...], 1)`: 6개 배열을 열 방향으로 붙여 (1728, 6) 배열을 만든다.
- `categorical_data[:10]`: 처음 10행을 확인한다.

**▼ 출력값**
```
array([[3, 3, 0, 0, 2, 1],
       [3, 3, 0, 0, 2, 2],
       [3, 3, 0, 0, 2, 0],
       ...
       [3, 3, 0, 1, 2, 1]], dtype=int8)
```

## [셀 8] 넘파이 배열을 텐서로 변환

```python
categorical_data = torch.tensor(categorical_data, dtype=torch.int64)
categorical_data[:10]
```

- `dtype=torch.int64`: 임베딩 층에 넣으려면 정수(int64) 텐서여야 한다.

## [셀 9] 정답(output)을 텐서로 변환

```python
outputs = pd.get_dummies(dataset.output)
outputs = outputs.values
outputs = torch.tensor(outputs).flatten()

print(categorical_data.shape)
print(outputs.shape)
```

- `pd.get_dummies(dataset.output)`: 등급 4개를 원-핫 인코딩한다. 결과는 (1728, 4) 표이다.
- `outputs.values`: 넘파이 배열로 꺼낸다.
- `torch.tensor(outputs).flatten()`: 텐서로 바꾸고 1차원으로 편다. 1728 × 4 = 6912개가 된다.

**▼ 출력값**
```
torch.Size([1728, 6])
torch.Size([6912])
```

## [셀 10] 임베딩 크기 정하기

```python
categorical_column_sizes = [len(dataset[column].cat.categories) for column in categorical_columns]
categorical_embedding_sizes = [(col_size, min(50, (col_size+1)//2)) for col_size in categorical_column_sizes]
print(categorical_embedding_sizes)
```

- `len(dataset[column].cat.categories)`: 열마다 범주가 몇 개인지 센다(예: price는 4개).
- `(col_size, min(50, (col_size+1)//2))`: (범주 개수, 임베딩 벡터 크기) 쌍을 만든다. 벡터 크기는 범주 개수의 절반 정도로 하고, 최대 50으로 제한한다.

**▼ 출력값**
```
[(4, 2), (4, 2), (4, 2), (3, 2), (3, 2), (3, 2)]
```

## [셀 11] 훈련/테스트 데이터 분리

```python
total_records = 1728
test_records = int(total_records * .2)

categorical_train_data = categorical_data[:total_records-test_records]
categorical_test_data = categorical_data[total_records-test_records:total_records]
train_outputs = outputs[:total_records-test_records]
test_outputs = outputs[total_records-test_records:total_records]
```

- `test_records = int(1728 * .2)`: 테스트 데이터 개수는 20%인 345개이다.
- `[:total_records-test_records]`: 앞쪽 1383개를 훈련용으로 쓴다.
- `[total_records-test_records:total_records]`: 뒤쪽 345개를 테스트용으로 쓴다.

## [셀 12] 분리 결과 확인

```python
print(len(categorical_train_data))
print(len(train_outputs))
print(len(categorical_test_data))
print(len(test_outputs))
```

**▼ 출력값**
```
1383
1383
345
345
```

## [셀 13] 모델 클래스 정의

```python
class Model(nn.Module):
    def __init__(self, embedding_size, output_size, layers, p=0.4):
        super().__init__()
        self.all_embeddings = nn.ModuleList([nn.Embedding(ni, nf) for ni, nf in embedding_size])
        self.embedding_dropout = nn.Dropout(p)
        
        all_layers = []
        num_categorical_cols = sum((nf for ni, nf in embedding_size))
        input_size = num_categorical_cols 

        for i in layers:
            all_layers.append(nn.Linear(input_size, i))
            all_layers.append(nn.ReLU(inplace=True))
            all_layers.append(nn.BatchNorm1d(i))
            all_layers.append(nn.Dropout(p))
            input_size = i

        all_layers.append(nn.Linear(layers[-1], output_size))
        self.layers = nn.Sequential(*all_layers)

    def forward(self, x_categorical):
        embeddings = []
        for i,e in enumerate(self.all_embeddings):
            embeddings.append(e(x_categorical[:,i]))
        x = torch.cat(embeddings, 1)
        x = self.embedding_dropout(x)
        x = self.layers(x)
        return x
```

- `nn.ModuleList([nn.Embedding(ni, nf) ...])`: 열마다 임베딩 층을 하나씩, 모두 6개 만든다. 범주 번호를 길이 `nf`짜리 벡터로 바꾼다.
- `nn.Dropout(p)`: 학습할 때 일부 값을 0으로 만들어 과적합을 줄인다.
- `sum((nf for ni, nf in embedding_size))`: 임베딩 벡터 크기를 모두 더한다. 2 × 6 = 12가 첫 층의 입력 크기가 된다.
- `for i in layers:`: 은닉층 크기 목록(예: 200, 100, 50)대로 층을 쌓는다.
- `nn.Linear → ReLU → BatchNorm1d → Dropout`: 은닉층 하나를 이루는 4개 층이다.
- `nn.Linear(layers[-1], output_size)`: 마지막 출력층이다. 등급 4개의 점수를 낸다.
- `nn.Sequential(*all_layers)`: 리스트에 담은 층들을 순서대로 하나로 묶는다.
- `e(x_categorical[:,i])`: i번째 열을 i번째 임베딩 층에 통과시킨다.
- `torch.cat(embeddings, 1)`: 6개 임베딩 결과를 옆으로 붙여 (배치, 12) 모양으로 만든다.
- `self.layers(x)`: 은닉층들과 출력층을 통과시킨다.

## [셀 14] 모델 객체 생성

```python
model = Model(categorical_embedding_sizes, 4, [200,100,50], p=0.4)
print(model)
```

- `Model(categorical_embedding_sizes, 4, [200,100,50], p=0.4)`: 출력 4개, 은닉층 200→100→50, 드롭아웃 비율 0.4인 모델을 만든다.
- `print(model)`: 모델 구조를 출력한다.

## [셀 15] 손실 함수와 옵티마이저

```python
loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
```

- `nn.CrossEntropyLoss()`: 다중 분류용 손실 함수이다.
- `torch.optim.Adam(..., lr=0.001)`: Adam 옵티마이저이고, 학습률은 0.001이다.

## [셀 16] 장치(CPU/GPU) 선택

```python
if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')
```

GPU가 있으면 GPU를, 없으면 CPU를 쓴다. 지금 실습 환경에서는 CPU가 선택된다.

## [셀 17] 모델 훈련

```python
epochs = 50  # ⏱ 변경 (책: epochs = 500)
aggregated_losses = []
train_outputs = train_outputs.to(device=device, dtype=torch.int64)
for i in range(epochs):
    i += 1
    y_pred = model(categorical_train_data)
    single_loss = loss_function(y_pred, train_outputs)
    aggregated_losses.append(single_loss)

    if i%25 == 1:
        print(f'epoch: {i:3} loss: {single_loss.item():10.8f}')

    optimizer.zero_grad()
    single_loss.backward()
    optimizer.step()

print(f'epoch: {i:3} loss: {single_loss.item():10.10f}')
```

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: `epochs = 500` → `epochs = 50`로 바꿔 두었다. 몇 초면 끝난다. 정확도·손실·그래프는 책과 달라지지만 실습 확인에는 문제없다.

- `epochs = 500`: 훈련 데이터 전체를 500번 반복해서 학습한다.
- `train_outputs.to(device=..., dtype=torch.int64)`: 정답을 장치로 옮기고 정수형으로 바꾼다. CrossEntropyLoss는 정답이 정수여야 한다.
- `y_pred = model(categorical_train_data)`: 예측값을 계산한다.
- `loss_function(y_pred, train_outputs)`: 손실을 계산한다.
- `aggregated_losses.append(...)`: 손실값을 리스트에 모아 둔다.
- `if i%25 == 1:`: 1, 26, 51…번째 에포크마다 손실을 출력한다.
- `zero_grad → backward → step`: 기울기 초기화 → 역전파 → 가중치 갱신 순서이다.

**▼ 출력값**
```
epoch:   1 loss: 1.65249419
epoch:  26 loss: 1.45879722
...
epoch: 476 loss: 0.57660651
epoch: 500 loss: 0.5747064352
```

결과 숫자는 실행할 때마다 조금씩 다르다.

## [셀 18] 테스트 데이터로 손실 계산

```python
test_outputs = test_outputs.to(device=device, dtype=torch.int64)
with torch.no_grad():
    y_val = model(categorical_test_data)
    loss = loss_function(y_val, test_outputs)
print(f'Loss: {loss:.8f}')
```

- `torch.no_grad()`: 평가할 때는 기울기를 계산하지 않아 메모리와 시간을 아낀다.
- `model(categorical_test_data)`: 테스트 데이터를 예측한다.

**▼ 출력값**
```
Loss: 0.56376094
```

## [셀 19] 예측값 확인

```python
print(y_val[:5])
```

샘플 5개에 대해 클래스 4개의 점수를 보여 준다. 점수가 가장 큰 클래스가 예측 결과이다.

## [셀 20] 점수가 가장 큰 클래스 고르기

```python
y_val = np.argmax(y_val, axis=1)
print(y_val[:5])
```

- `np.argmax(y_val, axis=1)`: 행마다 점수가 가장 큰 열의 번호를 고른다.

**▼ 출력값**
```
tensor([0, 0, 0, 0, 0])
```

## [셀 21] 평가 지표 출력

```python
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

print(confusion_matrix(test_outputs,y_val))
print(classification_report(test_outputs,y_val))
print(accuracy_score(test_outputs, y_val))
```

- `confusion_matrix`: 정답과 예측을 비교한 혼동 행렬을 출력한다.
- `classification_report`: 클래스별 정밀도, 재현율, F1 점수를 출력한다.
- `accuracy_score`: 전체 정확도를 출력한다.

**▼ 출력값**
```
[[259   0]
 [ 85   1]]
...
0.7536231884057971
```

---
다음: [../chapter3/README.md](../chapter3/README.md)
