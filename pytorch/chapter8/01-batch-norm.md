# 01. 배치 정규화 (교재 8-3-1)

> 출처: 출판사 공식 예제 `chap08/python_8장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#8.3.2 배치 정규화와 드롭아웃`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (58초) — `⏱ 빨리 돌리기` 적용, 데이터·가중치 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter08
if not exist 08_01_batch_norm.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 08_01_batch_norm.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter08\08_01_batch_norm.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter08` → `08_01_batch_norm.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter08` 폴더를 먼저 만든다.

## 핵심 개념

- **배치 정규화(BatchNorm)**: 층을 지날 때마다 값의 분포가 바뀌는 문제를 줄이려고, 미니 배치 단위로 평균 0·분산 1로 맞춘다. 학습이 빠르고 안정된다.
- 이 절: 같은 신경망을 배치 정규화 **없이(NormalNet)**, **있게(BNNet)** 만들어 FashionMNIST로 함께 학습하고 손실 그래프를 비교한다.

## 준비

- 데이터: FashionMNIST를 **코드가 자동으로 내려받는다**(약 30MB). 노트북 옆 `data` 폴더에 저장된다(경로는 코드에 이미 반영).
- 추가 설치 없음.

---

## [셀 1] 라이브러리 불러오기

```python
import torch
import matplotlib.pyplot as plt
import numpy as np

import torchvision
import torchvision.transforms as transforms

import torch.nn as nn
import torch.optim as optim
```

## [셀 2] FashionMNIST 내려받기

```python
trainset = torchvision.datasets.FashionMNIST(root='data/', train=True,   # ★ 변경 (책: '../chap08/data/')
                                        download=True, 
                                        transform=transforms.ToTensor())
```

- `train=True`: 훈련 6만 장.
- `transforms.ToTensor()`: 이미지를 0~1 텐서로 바꾼다.

**▼ 출력값**
```
Downloading http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/train-images-idx3-ubyte.gz to e:/torch/chap08/data/FashionMNIST\raw\train-images-idx3-...
Extracting e:/torch/chap08/data/FashionMNIST\raw\train-images-idx3-ubyte.gz to e:/torch/chap08/data/FashionMNIST\raw
Downloading http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/train-labels-idx1-ubyte.gz to e:/torch/chap08/data/FashionMNIST\raw\train-labels-idx1-...
Extracting e:/torch/chap08/data/FashionMNIST\raw\train-labels-idx1-ubyte.gz to e:/torch/chap08/data/FashionMNIST\raw
Downloading http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/t10k-images-idx3-ubyte.gz to e:/torch/chap08/data/FashionMNIST\raw\t10k-images-idx3-ub...
Extracting e:/torch/chap08/data/FashionMNIST\raw\t10k-images-idx3-ubyte.gz to e:/torch/chap08/data/FashionMNIST\raw
Downloading http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/t10k-labels-idx1-ubyte.gz to e:/torch/chap08/data/FashionMNIST\raw\t10k-labels-idx1-ub...
Extracting e:/torch/chap08/data/FashionMNIST\raw\t10k-labels-idx1-ubyte.gz to e:/torch/chap08/data/FashionMNIST\raw
Processing...
Done!
```

## [셀 3] 배치 크기

```python
batch_size = 4
```

## [셀 4] 데이터로더

```python
trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)
```

## [셀 5] 배치 하나 확인

```python
dataiter = iter(trainloader)
images, labels = dataiter.next()

print(images.shape)
print(images[0].shape)
print(labels[0].item())
```

- `dataiter.next()`: 배치 하나(4장)를 꺼낸다.
- 모양 (4, 1, 28, 28): 4장, 흑백 1채널, 28×28.

**▼ 출력값**
```
torch.Size([4, 1, 28, 28])
torch.Size([1, 28, 28])
4
```

## [셀 6] 이미지 보여 주는 함수

```python
def imshow(img, title):    
    plt.figure(figsize=(batch_size * 4, 4))
    plt.axis('off')
    plt.imshow(np.transpose(img, (1, 2, 0)))
    plt.title(title)
    plt.show()
```

- `np.transpose(img, (1, 2, 0))`: (채널, 높이, 너비) → (높이, 너비, 채널).

## [셀 7] 배치를 격자로 그리는 함수

```python
def show_batch_images(dataloader):
    images, labels = next(iter(dataloader))
    
    img = torchvision.utils.make_grid(images)
    imshow(img, title=[str(x.item()) for x in labels])
    
    return images, labels
```

- `torchvision.utils.make_grid(images)`: 여러 장을 한 장의 격자 이미지로 붙인다.
- 제목에 레이블 번호를 쓴다.

## [셀 8] 그리기

```python
images, labels = show_batch_images(trainloader)
```

4장의 옷 이미지와 레이블 번호가 나온다.

## [셀 9] 배치 정규화 없는 모델

```python
class NormalNet(nn.Module):
    def __init__(self): 
        super(NormalNet, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(784, 48),  # 28 x 28 = 784
            nn.ReLU(),
            nn.Linear(48, 24),
            nn.ReLU(),
            nn.Linear(24, 10)
        )
             
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
```

- 784 → 48 → 24 → 10 완전연결층과 ReLU.
- `x.view(x.size(0), -1)`: 28×28 이미지를 784개로 편다.

## [셀 10] 배치 정규화 있는 모델

```python
class BNNet(nn.Module):
    def __init__(self): 
        super(BNNet, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(784, 48),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.Linear(48, 24),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.Linear(24, 10)
        )
             
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
```

- `nn.BatchNorm1d(48)`, `nn.BatchNorm1d(24)`: 완전연결층 다음에 배치 정규화를 넣었다. 나머지는 [셀 10]과 같다.

## [셀 11] 모델 구조 확인 (BN 없음)

```python
model = NormalNet()
print(model)
```

**▼ 출력값**
```
NormalNet(
  (classifier): Sequential(
    (0): Linear(in_features=784, out_features=48, bias=True)
    (1): ReLU()
    (2): Linear(in_features=48, out_features=24, bias=True)
    (3): ReLU()
    (4): Linear(in_features=24, out_features=10, bias=True)
  )
)
```

## [셀 12] 모델 구조 확인 (BN 있음)

```python
model_bn = BNNet()
print(model_bn)
```

**▼ 출력값**
```
BNNet(
  (classifier): Sequential(
    (0): Linear(in_features=784, out_features=48, bias=True)
    (1): BatchNorm1d(48, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
    (2): ReLU()
    (3): Linear(in_features=48, out_features=24, bias=True)
    (4): BatchNorm1d(24, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
    (5): ReLU()
    (6): Linear(in_features=24, out_features=10, bias=True)
  )
)
```

## [셀 13] 배치 크기 다시 정하기

```python
batch_size = 512
```

- 학습은 512장씩 한다.

## [셀 14] 데이터로더 다시 만들기

```python
trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)
```

## [셀 15] 손실 함수와 옵티마이저 (모델마다 하나씩)

```python
loss_fn = nn.CrossEntropyLoss()
opt = optim.SGD(model.parameters(), lr=0.01)
opt_bn = optim.SGD(model_bn.parameters(), lr=0.01)
```

- `opt`, `opt_bn`: 두 모델을 따로 학습하므로 옵티마이저도 2개다.

## [셀 16] 두 모델 함께 학습하고 손실 비교

```python
loss_arr = []
loss_bn_arr = []
max_epochs = 1  # ⏱ 변경 (책: max_epochs = 20)

for epoch in range(max_epochs):
    for i, data in enumerate(trainloader, 0):
        inputs, labels = data
        opt.zero_grad()
        outputs = model(inputs)        
        loss = loss_fn(outputs, labels)
        loss.backward()
        opt.step()
        
        opt_bn.zero_grad()
        outputs_bn = model_bn(inputs)
        loss_bn = loss_fn(outputs_bn, labels)
        loss_bn.backward()
        opt_bn.step()
        
        loss_arr.append(loss.item())
        loss_bn_arr.append(loss_bn.item())
           
    plt.plot(loss_arr, 'yellow', label='Normal')
    plt.plot(loss_bn_arr, 'blue', label='BatchNorm')    
    plt.legend()
    plt.show()
```

- 같은 배치를 두 모델에 넣어 각각 학습한다.
- `loss_arr`, `loss_bn_arr`: 손실을 모아 둔다.
- 에포크마다 노랑(Normal)·파랑(BatchNorm) 손실 그래프를 그린다. 파랑이 더 빨리 내려가면 배치 정규화 효과다.

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: `max_epochs = 20` → `max_epochs = 1`로 바꿔 두었다. 에포크마다 그래프가 하나씩 나오므로 그래프도 1개로 준다. 정확도·손실·그래프는 책과 달라지지만 실습 확인에는 문제없다.

에포크마다 손실 그래프가 하나씩 나온다.

---
다음: [02-dropout.md](02-dropout.md)
