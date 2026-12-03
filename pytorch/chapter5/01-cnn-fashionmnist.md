# 01. 합성곱 신경망 맛보기 (FashionMNIST: DNN vs CNN) (교재 5-2)

> 출처: 출판사 공식 예제 `chap05/python_5장.ipynb` (코드는 노트북 그대로)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 약 3분 (189초) — `⏱ 빨리 돌리기` 적용, 데이터·가중치 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter05
if not exist 05_01_cnn_fashionmnist.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 05_01_cnn_fashionmnist.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter05\05_01_cnn_fashionmnist.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter05` → `05_01_cnn_fashionmnist.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter05` 폴더를 먼저 만든다.

## 핵심 개념

- 같은 데이터(FashionMNIST, 옷 사진 10종류)를 **완전연결 신경망(DNN)**과 **합성곱 신경망(CNN)**으로 각각 학습해서 정확도를 비교한다.
- CNN은 이미지의 공간 구조(가까운 픽셀끼리의 관계)를 살려서 학습하므로 DNN보다 정확도가 높게 나온다.

| 층 | 하는 일 |
|---|---|
| `Conv2d` | 필터를 밀어 가며 특징(선, 모서리 등)을 뽑는다. |
| `BatchNorm2d` | 층마다 값의 분포를 맞춰 학습을 안정시킨다. |
| `MaxPool2d` | 영역에서 가장 큰 값만 남겨 크기를 줄인다. |
| `Dropout` | 학습할 때 일부 값을 0으로 만들어 과적합을 줄인다. |

## 준비

- 추가 설치 없음
- 데이터: [셀 3]을 실행하면 FashionMNIST(약 30MB)를 **자동으로 내려받는다**(인터넷 필요). 노트북 옆 `data` 폴더에 저장된다(경로는 코드에 이미 반영).
- CPU에서 훈련 셀([셀 8], [셀 11])은 각각 몇 분 이상 걸린다.

---

## [셀 1] 라이브러리 불러오기

```python
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.nn.functional as F

import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
```

- `from torch.autograd import Variable`: 예전 방식의 텐서 포장 도구이다. 지금은 텐서만으로 충분하지만 책 코드에서 쓴다.
- `torchvision`, `transforms`: 이미지 데이터셋과 전처리 도구이다.

## [셀 2] 장치 선택

```python
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
```

GPU가 없으므로 CPU가 선택된다.

## [셀 3] FashionMNIST 내려받기

```python
train_dataset  = torchvision.datasets.FashionMNIST("data", download=True, transform=  # ★ 변경 (책: "../chap05/data")
                                                transforms.Compose([transforms.ToTensor()]))
test_dataset  = torchvision.datasets.FashionMNIST("data", download=True, train=False, transform=  # ★ 변경 (책: "../chap05/data")
                                               transforms.Compose([transforms.ToTensor()])) 
```

- `FashionMNIST("data", download=True, ...)`: 데이터가 없으면 내려받아 지정 폴더에 저장한다. 훈련용 6만 장이다.
- `train=False`: 테스트용 1만 장을 불러온다.
- `transforms.ToTensor()`: 이미지를 0~1 값의 텐서 (1, 28, 28)로 바꾼다.

## [셀 4] 데이터로더

```python
train_loader = torch.utils.data.DataLoader(train_dataset, 
                                           batch_size=100)
test_loader = torch.utils.data.DataLoader(test_dataset,
                                          batch_size=100)
```

데이터를 100장씩 묶어서 꺼낸다.

## [셀 5] 무작위로 20장 그려 보기

```python
labels_map = {0 : 'T-Shirt', 1 : 'Trouser', 2 : 'Pullover', 3 : 'Dress', 4 : 'Coat', 5 : 'Sandal', 6 : 'Shirt',
              7 : 'Sneaker', 8 : 'Bag', 9 : 'Ankle Boot'}

fig = plt.figure(figsize=(8,8));
columns = 4;
rows = 5;
for i in range(1, columns*rows +1):
    img_xy = np.random.randint(len(train_dataset));
    img = train_dataset[img_xy][0][0,:,:]
    fig.add_subplot(rows, columns, i)
    plt.title(labels_map[train_dataset[img_xy][1]])
    plt.axis('off')
    plt.imshow(img, cmap='gray')
plt.show()
```

- `labels_map`: 숫자 레이블(0~9)을 옷 이름으로 바꾸는 사전이다.
- `np.random.randint(len(train_dataset))`: 무작위 번호 하나를 고른다.
- `train_dataset[img_xy][0][0,:,:]`: (이미지, 레이블) 중 이미지의 첫 채널(28×28)을 꺼낸다.
- `fig.add_subplot(rows, columns, i)`: 5행 4열 중 i번째 칸에 그린다.

## [셀 6] DNN 모델 정의

```python
class FashionDNN(nn.Module):
    def __init__(self):
        super(FashionDNN,self).__init__()
        self.fc1 = nn.Linear(in_features=784,out_features=256)
        self.drop = nn.Dropout2d(0.25)
        self.fc2 = nn.Linear(in_features=256,out_features=128)
        self.fc3 = nn.Linear(in_features=128,out_features=10)

    def forward(self,input_data):
        out = input_data.view(-1, 784)
        out = F.relu(self.fc1(out))
        out = self.drop(out)
        out = F.relu(self.fc2(out))
        out = self.fc3(out)
        return out
```

- `nn.Linear(784, 256)`: 28×28=784개 픽셀을 받아 256개로 줄인다.
- `nn.Dropout2d(0.25)`: 25%를 0으로 만든다.
- `input_data.view(-1, 784)`: (배치, 1, 28, 28) 이미지를 (배치, 784)로 편다.
- `self.fc3(out)`: 마지막에 클래스 10개의 점수를 낸다.

## [셀 7] DNN 모델 생성, 손실 함수, 옵티마이저

```python
learning_rate = 0.001;
model = FashionDNN();
model.to(device)

criterion = nn.CrossEntropyLoss();
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate);
print(model)
```

**▼ 출력값**
```
FashionDNN(
  (fc1): Linear(in_features=784, out_features=256, bias=True)
  (drop): Dropout2d(p=0.25, inplace=False)
  (fc2): Linear(in_features=256, out_features=128, bias=True)
  (fc3): Linear(in_features=128, out_features=10, bias=True)
)
```

## [셀 8] DNN 훈련

```python
num_epochs = 1  # ⏱ 변경 (책: num_epochs = 5)
count = 0
loss_list = []
iteration_list = []
accuracy_list = []

predictions_list = []
labels_list = []

for epoch in range(num_epochs):
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
    
        train = Variable(images.view(100, 1, 28, 28))
        labels = Variable(labels)
        
        outputs = model(train)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        count += 1
    
        if not (count % 50):    
            total = 0
            correct = 0        
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                labels_list.append(labels)            
                test = Variable(images.view(100, 1, 28, 28))            
                outputs = model(test)            
                predictions = torch.max(outputs, 1)[1].to(device)
                predictions_list.append(predictions)
                correct += (predictions == labels).sum()            
                total += len(labels)
            
            accuracy = correct * 100 / total
            loss_list.append(loss.data)
            iteration_list.append(count)
            accuracy_list.append(accuracy)
        
        if not (count % 500):
            print("Iteration: {}, Loss: {}, Accuracy: {}%".format(count, loss.data, accuracy))
```

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: `num_epochs = 5` → `num_epochs = 1`로 바꿔 두었다. 학습 600번, 정확도 측정 12번으로 줄어든다. [셀 11]도 같이 바꿔 두었다. 정확도·손실·그래프는 책과 달라지지만 실습 확인에는 문제없다.

- `num_epochs = 5`: 전체 데이터를 5번 반복한다. 배치가 600개라 모두 3000번 학습한다.
- `images.view(100, 1, 28, 28)`: 배치 100장을 (100, 1, 28, 28) 모양으로 맞춘다.
- `zero_grad → backward → step`: 기울기 초기화 → 역전파 → 가중치 갱신이다.
- `if not (count % 50):`: 50번 학습할 때마다 테스트 데이터 전체로 정확도를 잰다.
- `torch.max(outputs, 1)[1]`: 점수가 가장 큰 클래스 번호(예측값)이다.
- `correct += (predictions == labels).sum()`: 맞힌 개수를 더한다.
- `if not (count % 500):`: 500번마다 손실과 정확도를 출력한다.

**▼ 출력값**
```
Iteration: 500, Loss: 0.5627565979957581, Accuracy: 82.70999908447266%
Iteration: 1000, Loss: 0.4662465751171112, Accuracy: 84.4000015258789%
...
Iteration: 2500, Loss: 0.28404906392097473, Accuracy: 86.26000213623047%
```

## [셀 9] CNN 모델 정의

```python
class FashionCNN(nn.Module):    
    def __init__(self):
        super(FashionCNN, self).__init__()        
        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )       
        self.layer2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )        
        self.fc1 = nn.Linear(in_features=64*6*6, out_features=600)
        self.drop = nn.Dropout2d(0.25)
        self.fc2 = nn.Linear(in_features=600, out_features=120)
        self.fc3 = nn.Linear(in_features=120, out_features=10)
        
    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.view(out.size(0), -1)
        out = self.fc1(out)
        out = self.drop(out)
        out = self.fc2(out)
        out = self.fc3(out)       
        return out
```

- `Conv2d(1, 32, kernel_size=3, padding=1)`: 흑백 1채널을 받아 특징 맵 32개를 만든다. `padding=1`이라 크기는 28×28 그대로이다.
- `MaxPool2d(kernel_size=2, stride=2)`: 28×28 → 14×14로 줄인다.
- `Conv2d(32, 64, kernel_size=3)`: 패딩이 없어서 14×14 → 12×12가 된다.
- `MaxPool2d(2)`: 12×12 → 6×6으로 줄인다.
- `nn.Linear(64*6*6, 600)`: 특징 맵 64개 × 6 × 6 = 2304개를 받는다.
- `out.view(out.size(0), -1)`: (배치, 64, 6, 6)을 (배치, 2304)로 편다.

## [셀 10] CNN 모델 생성

```python
learning_rate = 0.001;
model = FashionCNN();
model.to(device)

criterion = nn.CrossEntropyLoss();
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate);
print(model)
```

## [셀 11] CNN 훈련

[셀 8]과 **코드가 완전히 같다**. [셀 8]처럼 `num_epochs = 1`(`# ⏱ 변경`)도 그대로 적는다. [셀 8]을 그대로 다시 적어 실행하면 이번에는 CNN 모델이 학습된다(`model`이 CNN으로 바뀌었기 때문).

**▼ 출력값**
```
Iteration: 500, Loss: 0.43928107619285583, Accuracy: 87.87000274658203%
Iteration: 1000, Loss: 0.3258974850177765, Accuracy: 88.0999984741211%
...
Iteration: 2500, Loss: 0.13775354623794556, Accuracy: 89.56999969482422%
```

DNN(약 86%)보다 CNN(약 89%)이 더 높다.

---
다음: [02-transfer-learning.md](02-transfer-learning.md)
