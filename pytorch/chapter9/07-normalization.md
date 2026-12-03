# 07. 정규화 (당뇨병 데이터 이진 분류) (교재 9-2-5)

> 출처: 출판사 공식 예제 `chap09/python_9장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `# 9.2.5정규화(Normalization)`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (10초) — `⏱ 빨리 돌리기` 적용, 데이터·가중치 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter09
if not exist 09_07_normalization.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 09_07_normalization.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter09\09_07_normalization.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter09` → `09_07_normalization.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter09` 폴더를 먼저 만든다.

## 핵심 개념

- **정규화**: 특성마다 값의 범위가 다르면(예: 나이 20~80, 혈당 0~200) 큰 값이 학습을 좌우한다. 범위를 맞춰 준다.

| 도구 | 바꾸는 방식 |
|---|---|
| `StandardScaler` | 평균 0, 표준편차 1 |
| `MinMaxScaler` | 최솟값 0, 최댓값 1 |

- 이 절: 당뇨병 데이터(특성 8개)를 정규화하고, 완전연결층 + 배치 정규화 + 드롭아웃 모델로 당뇨병 여부(0/1)를 분류한다.

## 준비

창 ②에서 (`chapter09` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter09
curl -L -o diabetes.csv https://github.com/gilbutITbook/080289/raw/main/chap09/data/diabetes.csv
cd ..
```
- 경로: [셀 2]의 `'../chap09/data/diabetes.csv'` → `'diabetes.csv'` — 코드에 이미 반영함(`# ★ 변경`)
- 추가 설치 없음.

---

## [셀 1] 라이브러리 불러오기

```python
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

## [셀 2] 데이터 불러오기와 분리

```python
df = pd.read_csv('diabetes.csv')  # ★ 변경 (책: '../chap09/data/diabetes.csv')
X = df[df.columns[:-1]]
y = df['Outcome']

X = X.values
y = torch.tensor(y.values)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33)
```

- `df.columns[:-1]`: 마지막 열(`Outcome`)을 뺀 8개 열이 입력이다.
- `train_test_split(..., test_size=0.33)`: 67%는 훈련, 33%는 테스트(무작위라 실행마다 다르다).

## [셀 3] 정규화

```python
ms = MinMaxScaler()
ss = StandardScaler()

X_train = ss.fit_transform(X_train)
X_test = ss.fit_transform(X_test)
y_train =y_train.reshape(-1, 1)
y_test =y_test.reshape(-1, 1)
y_train = ms.fit_transform(y_train)
y_test = ms.fit_transform(y_test)
```

- 입력은 `StandardScaler`, 정답은 `MinMaxScaler`로 바꾼다.
- `reshape(-1, 1)`: 스케일러는 2차원을 받아서 (N, 1)로 바꾼다.

## [셀 4] 커스텀 데이터셋

```python
class customdataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.len = len(self.X)
    def __getitem__(self, index):
        return self.X[index], self.y[index]
    def __len__(self):
        return self.len
```

- `__getitem__`: (입력, 정답) 한 쌍을 돌려준다.
- `__len__`: 데이터 개수.

## [셀 5] 데이터셋과 데이터로더

```python
train_data = customdataset(torch.FloatTensor(X_train), 
                       torch.FloatTensor(y_train))
test_data = customdataset(torch.FloatTensor(X_test), 
                       torch.FloatTensor(y_test))

train_loader = DataLoader(dataset=train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(dataset=test_data, batch_size=64, shuffle=False)
```

- `torch.FloatTensor(...)`: 넘파이 배열을 실수 텐서로 바꾼다.
- 64개씩 꺼낸다.

## [셀 6] 이진 분류 모델

```python
class binaryClassification(nn.Module):
    def __init__(self):
        super(binaryClassification, self).__init__()
        self.layer_1 = nn.Linear(8, 64, bias=True) 
        self.layer_2 = nn.Linear(64, 64, bias=True)
        self.layer_out = nn.Linear(64, 1, bias=True)         
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.1)
        self.batchnorm1 = nn.BatchNorm1d(64)
        self.batchnorm2 = nn.BatchNorm1d(64)
        
    def forward(self, inputs):
        x = self.relu(self.layer_1(inputs))
        x = self.batchnorm1(x)
        x = self.relu(self.layer_2(x))
        x = self.batchnorm2(x)
        x = self.dropout(x)
        x = self.layer_out(x)        
        return x
```

- 8 → 64 → 64 → 1 완전연결층.
- `BatchNorm1d(64)`: 배치 정규화, `Dropout(p=0.1)`: 10% 드롭아웃.
- 출력은 점수 하나(시그모이드 전 값)다.

## [셀 7] 설정값, 모델, 손실 함수, 옵티마이저

```python
epochs = 100+1  # ⏱ 변경 (책: epochs = 1000+1)
print_epoch = 100
LEARNING_RATE = 1e-2

model = binaryClassification()
model.to(device)
print(model)
BCE = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
```

- `epochs = 1000+1`: 0~1000 에포크. `print_epoch = 100`마다 출력.
- `BCEWithLogitsLoss()`: 시그모이드 + 이진 크로스 엔트로피를 한 번에 계산한다.
- `SGD(..., lr=1e-2)`.

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: `epochs = 1000+1` → `epochs = 100+1`로 바꿔 두었다. 출력도 0, 100 두 번만 나온다. 정확도·손실·그래프는 책과 달라지지만 실습 확인에는 문제없다.

**▼ 출력값**
```
binaryClassification(
  (layer_1): Linear(in_features=8, out_features=64, bias=True)
  (layer_2): Linear(in_features=64, out_features=64, bias=True)
  (layer_out): Linear(in_features=64, out_features=1, bias=True)
  (relu): ReLU()
  (dropout): Dropout(p=0.1, inplace=False)
  (batchnorm1): BatchNorm1d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
  (batchnorm2): BatchNorm1d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
)
```

## [셀 8] 정확도 함수

```python
def accuracy(y_pred, y_test):
    y_pred_tag = torch.round(torch.sigmoid(y_pred))
    correct_results_sum = (y_pred_tag == y_test).sum().float()
    acc = correct_results_sum/y_test.shape[0]
    acc = torch.round(acc * 100)    
    return acc
```

- `torch.round(torch.sigmoid(y_pred))`: 확률을 0/1로 반올림한다.
- 맞힌 비율을 %로 바꾸고 반올림한다.

## [셀 9] 학습과 테스트

```python
for epoch in range(epochs):    
    iteration_loss = 0.
    iteration_accuracy = 0.
    
    model.train()
    for i, data in enumerate(train_loader):
        X, y = data
        y_pred = model(X.float())
        loss = BCE(y_pred, y.reshape(-1,1).float())     
      
        iteration_loss += loss
        iteration_accuracy += accuracy(y_pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if(epoch % print_epoch == 0):
        print('Train: epoch: {0} - loss: {1:.5f}; acc: {2:.3f}'.format(epoch, iteration_loss/(i+1), iteration_accuracy/(i+1)))
    
    iteration_loss = 0.
    iteration_accuracy = 0.
    model.eval()
    for i, data in enumerate(test_loader):
        X, y = data
        y_pred = model(X.float())
        loss = BCE(y_pred, y.reshape(-1,1).float())
        iteration_loss += loss
        iteration_accuracy += accuracy(y_pred, y)
    if(epoch % print_epoch == 0):
        print('Test: epoch: {0} - loss: {1:.5f}; acc: {2:.3f}'.format(epoch, iteration_loss/(i+1), iteration_accuracy/(i+1)))
```

- 에포크마다 훈련(`model.train()`) → 테스트(`model.eval()`) 손실·정확도를 구한다.
- 100번마다 출력한다.

**▼ 출력값**
```
Train: epoch: 0 - loss: 0.68347; acc: 61.889
Test: epoch: 0 - loss: 0.66168; acc: 68.750
Train: epoch: 100 - loss: 0.44345; acc: 77.667
Test: epoch: 100 - loss: 0.50527; acc: 74.500
Train: epoch: 200 - loss: 0.39210; acc: 79.111
Test: epoch: 200 - loss: 0.52259; acc: 75.250
...
Test: epoch: 1000 - loss: 0.55002; acc: 74.500
```

---
다음: [../chapter10/README.md](../chapter10/README.md)
