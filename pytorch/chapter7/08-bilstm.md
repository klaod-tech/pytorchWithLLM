# 08. 양방향 LSTM 구현 (스타벅스 주가 예측) (교재 7-7-2)

> 출처: 출판사 공식 예제 `chap07/python_7장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `# 7.6.2 양방향 LSTM`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (10초) — `⏱ 빨리 돌리기` 적용, 데이터·가중치 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter07
if not exist 07_08_bilstm.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 07_08_bilstm.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter07\07_08_bilstm.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter07` → `07_08_bilstm.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter07` 폴더를 먼저 만든다.

## 핵심 개념

- **양방향 RNN**: 앞 → 뒤로 읽는 층과 뒤 → 앞으로 읽는 층을 함께 써서, 양쪽 문맥을 모두 본다.
- 출력 크기가 `hidden_size * 2`가 되고, 은닉 상태도 `num_layers * 2`개가 필요하다.

## 준비

창 ②에서 (`chapter07` 폴더로 이동한 뒤 받는다. **7-5-3에서 이미 받았으면 건너뛴다**):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter07
curl -L -o SBUX.csv https://github.com/gilbutITbook/080289/raw/main/chap07/data/SBUX.csv
cd ..
```
- 데이터: 7-5-3과 같은 `SBUX.csv`. 경로는 `'SBUX.csv'`로 이미 바꿔 두었다.
- 추가 설치 없음.

---

## [셀 1] 라이브러리 불러오기

```python
import os
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch.autograd import Variable
from tqdm import tqdm_notebook
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split  

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
```

## [셀 2] 데이터 불러오기

```python
data=pd.read_csv('SBUX.csv')  # ★ 변경 (책: '../chap07/data/SBUX.csv')
print(data.dtypes)
```

**▼ 출력값**
```
Date          object
Open         float64
High         float64
Low          float64
Close        float64
Adj Close    float64
Volume         int64
dtype: object
```

## [셀 3] 날짜 인덱스

```python
data['Date'] = pd.to_datetime(data['Date'])
data.set_index('Date', inplace=True)
```

## [셀 4] 거래량 실수로

```python
data['Volume'] = data['Volume'].astype(float)
```

## [셀 5] 입력·출력 나누기

```python
X=data.iloc[:,:-1]
y=data.iloc[:,5:6]
print(X)
print(y)
```

**▼ 출력값**
```
                  Open        High         Low       Close   Adj Close
Date                                                                  
2019-12-11   86.260002   86.870003   85.849998   86.589996   84.145752
2019-12-12   88.000000   88.889999   87.540001   88.209999   85.720032
2019-12-13   88.019997   88.790001   87.580002   88.669998   86.167046
2019-12-16   89.139999   89.300003   88.430000   88.779999   86.273941
2019-12-17   88.870003   88.970001   87.470001   88.129997   85.642288
...                ...         ...         ...         ...         ...
2020-12-04  101.349998  102.940002  101.070000  102.279999  101.442787
2020-12-07  102.010002  102.220001  100.690002  101.410004  100.579918
2020-12-08  100.370003  101.570000  100.010002  101.209999  100.381554
2020-12-09  101.940002  102.209999  100.099998  100.400002   99.578186
...
[253 rows x 1 columns]
```

## [셀 6] 정규화와 분리

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler
ms = MinMaxScaler()
ss = StandardScaler()

X_ss = ss.fit_transform(X)
y_ms = ms.fit_transform(y) 

X_train = X_ss[:200, :]
X_test = X_ss[200:, :]

y_train = y_ms[:200, :]
y_test = y_ms[200:, :] 

print("Training Shape", X_train.shape, y_train.shape)
print("Testing Shape", X_test.shape, y_test.shape)
```

**▼ 출력값**
```
Training Shape (200, 5) (200, 1)
Testing Shape (53, 5) (53, 1)
```

## [셀 7] 텐서로 바꾸고 모양 맞추기

```python
X_train_tensors = Variable(torch.Tensor(X_train))
X_test_tensors = Variable(torch.Tensor(X_test))

y_train_tensors = Variable(torch.Tensor(y_train))
y_test_tensors = Variable(torch.Tensor(y_test))

X_train_tensors_f = torch.reshape(X_train_tensors,   (X_train_tensors.shape[0], 1, X_train_tensors.shape[1]))
X_test_tensors_f = torch.reshape(X_test_tensors,  (X_test_tensors.shape[0], 1, X_test_tensors.shape[1])) 

print("Training Shape", X_train_tensors_f.shape, y_train_tensors.shape)
print("Testing Shape", X_test_tensors_f.shape, y_test_tensors.shape)
```

**▼ 출력값**
```
Training Shape torch.Size([200, 1, 5]) torch.Size([200, 1])
Testing Shape torch.Size([53, 1, 5]) torch.Size([53, 1])
```

## [셀 8] 양방향 LSTM 모델 정의

```python
class biLSTM(nn.Module):
    def __init__(self, num_classes, input_size, hidden_size, num_layers, seq_length):
        super(biLSTM, self).__init__()
        self.num_classes = num_classes 
        self.num_layers = num_layers 
        self.input_size = input_size 
        self.hidden_size = hidden_size 
        self.seq_length = seq_length 

        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                          num_layers=num_layers, bidirectional=True, batch_first=True) 
        self.fc =  nn.Linear(hidden_size*2, num_classes) 
        self.relu = nn.ReLU()
    
    def forward(self,x):
        h_0 = Variable(torch.zeros(self.num_layers*2, x.size(0), self.hidden_size)) 
        c_0 = Variable(torch.zeros(self.num_layers*2, x.size(0), self.hidden_size))                 
        out, _ = self.lstm(x, (h_0, c_0)) 
        out = self.fc(out[:, -1, :])               
        out = self.relu(out)
        return out
```

- `bidirectional=True`: 양방향으로 읽는다.
- `h_0`, `c_0` 모양의 첫 값이 `num_layers*2`: 방향마다 하나씩.
- `nn.Linear(hidden_size*2, num_classes)`: 두 방향 출력을 이어 붙인 크기를 받는다.
- `out[:, -1, :]`: 마지막 시점 출력으로 예측한다.

## [셀 9] 설정값과 모델

```python
num_epochs = 200   # ⏱ 변경 (책: num_epochs = 1000)
learning_rate = 0.0001 

input_size = 5 
hidden_size = 2 
num_layers = 1 

num_classes = 1 
model = biLSTM(num_classes, input_size, hidden_size, num_layers, X_train_tensors_f.shape[1]) 

criterion = torch.nn.MSELoss()    
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
```

## [셀 10] 훈련

```python
for epoch in range(num_epochs):
    outputs = model.forward(X_train_tensors_f) 
    optimizer.zero_grad() 
 
    loss = criterion(outputs, y_train_tensors) 
    loss.backward()  
    optimizer.step() 
    if epoch % 100 == 0:
        print("Epoch: %d, loss: %1.5f" % (epoch, loss.item()))
```

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: [셀 9]의 `num_epochs = 1000` → `num_epochs = 200`로 바꿔 두었다. 원래도 몇 초면 끝난다. 정확도·손실·그래프는 책과 달라지지만 실습 확인에는 문제없다.

**▼ 출력값**
```
Epoch: 0, loss: 0.02142
Epoch: 100, loss: 0.02062
Epoch: 200, loss: 0.02005
Epoch: 300, loss: 0.01957
Epoch: 400, loss: 0.01917
Epoch: 500, loss: 0.01883
Epoch: 600, loss: 0.01854
Epoch: 700, loss: 0.01829
Epoch: 800, loss: 0.01806
Epoch: 900, loss: 0.01786
```

## [셀 11] 전체 데이터로 예측 준비

```python
df_x_ss = ss.transform(data.iloc[:, :-1]) 
df_y_ms = ms.transform(data.iloc[:, -1:]) 

df_x_ss = Variable(torch.Tensor(df_x_ss)) 
df_y_ms = Variable(torch.Tensor(df_y_ms))
df_x_ss = torch.reshape(df_x_ss, (df_x_ss.shape[0], 1, df_x_ss.shape[1]))
```

## [셀 12] 실제값과 예측값 그래프

```python
train_predict = model(df_x_ss)
predicted = train_predict.data.numpy() 
label_y = df_y_ms.data.numpy()

predicted = ms.inverse_transform(predicted) 
label_y = ms.inverse_transform(label_y)
plt.figure(figsize=(10,6)) 
plt.axvline(x=200, c='r', linestyle='--') 

plt.plot(label_y, label='Actual Data') 
plt.plot(predicted, label='Predicted Data') 
plt.title('Time-Series Prediction')
plt.legend()
plt.show()
```

실제값과 예측값 선 그래프가 나온다.

---
다음: [../chapter8/README.md](../chapter8/README.md)
