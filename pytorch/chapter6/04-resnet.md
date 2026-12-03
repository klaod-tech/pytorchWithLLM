# 04. ResNet (개·고양이 분류) (교재 6-1-5)

> 출처: 출판사 공식 예제 `chap06/python_6장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#6.1.6 ResNset`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 약 3분 (168초) — `⏱ 빨리 돌리기` 적용, 데이터·가중치 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter06
if not exist 06_04_resnet.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 06_04_resnet.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter06\06_04_resnet.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter06` → `06_04_resnet.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter06` 폴더를 먼저 만든다.

## 핵심 개념

- **ResNet**: 층을 아주 깊게 쌓아도 학습이 되도록 **잔차 연결(shortcut)**을 쓴 모델이다. 블록의 입력을 출력에 그대로 더한다(`x += i`).
- 블록 종류는 두 가지이다.

| 블록 | 구조 | 쓰는 모델 |
|---|---|---|
| `BasicBlock` | 3×3 합성곱 2개 | ResNet18, 34 |
| `Bottleneck` | 1×1 → 3×3 → 1×1 합성곱 3개 (채널을 4배로 늘림) | ResNet50, 101, 152 |

- 이 절에서는 **ResNet50을 처음부터** 만들어 개·고양이 사진 400장으로 학습한다.

## 준비

창 ②에서 (`chapter06` 폴더로 이동한 뒤 받는다. **6-1-1에서 이미 받았으면 건너뛴다**):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter06
curl -L -o dogs-vs-cats.zip https://github.com/gilbutITbook/080289/raw/main/chap06/data/dogs-vs-cats.zip
mkdir dogs-vs-cats
tar -xf dogs-vs-cats.zip -C dogs-vs-cats
cd ..
```
- 데이터: 6-1-1과 같은 `dogs-vs-cats` 폴더를 쓴다.
- 추가 설치: `cv2`를 불러온다. 6-1-1의 [셀 0]을 실행하지 않았다면 아래 [셀 0]을 먼저 실행한다.

| 셀 | 책 경로 | 이 문서 코드 (이미 바꿈) |
|---|---|---|
| [셀 4] | `r'../chap06/data/dogs-vs-cats/Cat/'` | `r'dogs-vs-cats/Cat/'` |
| [셀 4] | `r'../chap06/data/dogs-vs-cats/Dog/'` | `r'dogs-vs-cats/Dog/'` |
| [셀 23] | `'../chap06/data/ResNet-model.pt'` | `'ResNet-model.pt'` |
| [셀 24] | `'../chap06/data/ReNet.csv'` | `'ReNet.csv'` |

- **사전 학습 가중치**: [셀 15]가 ResNet50 가중치(약 100MB)를 내려받는다. 구조를 출력만 하므로 건너뛰어도 된다.
- **CPU 소요**: 공식 노트북 기준으로 에포크 하나에 약 4분 걸렸다(10에포크).

---

## [셀 0] 추가 설치 (책에 없음)

```python
%pip install "numpy<2" "opencv-python<4.12"
```

> 이 셀은 **주피터 노트북 셀에 입력한다**(Anaconda Prompt가 아님). 창 ②에서 하고 싶으면 `conda activate 가상환경이름` → `pip install "numpy<2" "opencv-python<4.12"` (앞의 `%`를 뺀다). 결과는 같다.

- `%pip install ...`: 이미지 처리 라이브러리 OpenCV(`cv2`)를 설치한다.
- `"numpy<2"`: 다른 라이브러리가 numpy를 2.x로 올려 파이토치 1.9.0이 깨지는 것을 막는다.

실행이 끝나면 **Kernel → Restart**를 누르고, 이 셀 맨 앞에 `#`을 붙여 막은 뒤 [셀 1]부터 실행한다.
같은 가상환경에서 이미 설치했다면(앞 절에서 실행했다면) 이 셀은 건너뛴다.

## [셀 1] 라이브러리 불러오기

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data as data
import torchvision
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models

import matplotlib.pyplot as plt
import numpy as np

import copy
from collections import namedtuple
import os
import random
import time

import cv2
from torch.utils.data import DataLoader, Dataset
from PIL import Image

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

이 절의 [셀 1]에는 필요한 라이브러리가 모두 들어 있어서 새 노트북에서도 바로 실행된다.

- `from collections import namedtuple`: 이름으로 값을 꺼낼 수 있는 튜플을 만든다([셀 12]).

## [셀 2] 이미지 전처리 클래스

6-1-1의 [셀 2] `ImageTransform`과 **똑같다**.

## [셀 3] 설정값

```python
size = 224
mean = (0.485, 0.456, 0.406)
std = (0.229, 0.224, 0.225)
batch_size = 32
```

## [셀 4] 이미지 경로 모으기

```python
cat_directory = r'dogs-vs-cats/Cat/'  # ★ 변경 (책: r'../chap06/data/dogs-vs-cats/Cat/')
dog_directory = r'dogs-vs-cats/Dog/'  # ★ 변경 (책: r'../chap06/data/dogs-vs-cats/Dog/')

cat_images_filepaths = sorted([os.path.join(cat_directory, f) for f in os.listdir(cat_directory)])   
dog_images_filepaths = sorted([os.path.join(dog_directory, f) for f in os.listdir(dog_directory)])
images_filepaths = [*cat_images_filepaths, *dog_images_filepaths]    
correct_images_filepaths = [i for i in images_filepaths if cv2.imread(i) is not None] 
```

## [셀 5] 섞고 나누기

```python
random.seed(42)    
random.shuffle(correct_images_filepaths)
#train_images_filepaths = correct_images_filepaths[:20000] #성능을 향상시키고 싶다면 훈련 데이터셋을 늘려서 테스트해보세요   
#val_images_filepaths = correct_images_filepaths[20000:-10] #훈련과 함께 검증도 늘려줘야 합니다
train_images_filepaths = correct_images_filepaths[:400]    
val_images_filepaths = correct_images_filepaths[400:-10]  
test_images_filepaths = correct_images_filepaths[-10:]    
print(len(train_images_filepaths), len(val_images_filepaths), len(test_images_filepaths))
```

6-1-1의 [셀 3]을 두 셀로 나눈 것이다. 결과는 `400 92 10`이다.

## [셀 6] 데이터셋 클래스

6-1-1의 [셀 6] `DogvsCatDataset`과 **똑같다**.

## [셀 7] 데이터셋 만들기

```python
train_dataset = DogvsCatDataset(train_images_filepaths, transform=ImageTransform(size, mean, std), phase='train')
val_dataset = DogvsCatDataset(val_images_filepaths, transform=ImageTransform(size, mean, std), phase='val')

index = 0
print(train_dataset.__getitem__(index)[0].size())
print(train_dataset.__getitem__(index)[1])
```

**▼ 출력값**
```
torch.Size([3, 224, 224])
0
```

## [셀 8] 데이터로더

```python
train_iterator  = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
valid_iterator = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
dataloader_dict = {'train': train_iterator, 'val': valid_iterator}

batch_iterator = iter(train_iterator)
inputs, label = next(batch_iterator)
print(inputs.size())
print(label)
```

**▼ 출력값**
```
torch.Size([32, 3, 224, 224])
tensor([0, 0, 1, 1, 1, 1, ...])
```

## [셀 9] BasicBlock 정의

```python
class BasicBlock(nn.Module):    
    expansion = 1
    
    def __init__(self, in_channels, out_channels, stride = 1, downsample = False):
        super().__init__()                
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size = 3, 
                               stride = stride, padding = 1, bias = False)
        self.bn1 = nn.BatchNorm2d(out_channels)        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size = 3, 
                               stride = 1, padding = 1, bias = False)
        self.bn2 = nn.BatchNorm2d(out_channels)        
        self.relu = nn.ReLU(inplace = True)
        
        if downsample:
            conv = nn.Conv2d(in_channels, out_channels, kernel_size = 1, 
                             stride = stride, bias = False)
            bn = nn.BatchNorm2d(out_channels)
            downsample = nn.Sequential(conv, bn)
        else:
            downsample = None        
        self.downsample = downsample
        
    def forward(self, x):       
        i = x       
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)        
        x = self.conv2(x)
        x = self.bn2(x)
        
        if self.downsample is not None:
            i = self.downsample(i)
                        
        x += i
        x = self.relu(x)
        
        return x
```

- `expansion = 1`: 블록 출력 채널이 `out_channels`의 1배라는 뜻이다.
- `conv1`, `conv2`: 3×3 합성곱 2개이다. `stride`가 2면 크기가 절반이 된다.
- `if downsample:`: 입력과 출력의 크기·채널이 다를 때, 입력을 1×1 합성곱으로 맞춰 준다.
- `i = x`: 블록에 들어온 입력을 따로 기억한다.
- `x += i`: **잔차 연결**: 합성곱을 지난 결과에 원래 입력을 더한다.

## [셀 10] Bottleneck 정의

```python
class Bottleneck(nn.Module):    
    expansion = 4
    
    def __init__(self, in_channels, out_channels, stride = 1, downsample = False):
        super().__init__()    
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size = 1, stride = 1, bias = False)
        self.bn1 = nn.BatchNorm2d(out_channels)        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size = 3, stride = stride, padding = 1, bias = False)
        self.bn2 = nn.BatchNorm2d(out_channels)        
        self.conv3 = nn.Conv2d(out_channels, self.expansion * out_channels, kernel_size = 1,
                               stride = 1, bias = False)
        self.bn3 = nn.BatchNorm2d(self.expansion * out_channels)        
        self.relu = nn.ReLU(inplace = True)
        
        if downsample:
            conv = nn.Conv2d(in_channels, self.expansion * out_channels, kernel_size = 1, 
                             stride = stride, bias = False)
            bn = nn.BatchNorm2d(self.expansion * out_channels)
            downsample = nn.Sequential(conv, bn)
        else:
            downsample = None            
        self.downsample = downsample
        
    def forward(self, x):        
        i = x        
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)        
        x = self.conv3(x)
        x = self.bn3(x)
                
        if self.downsample is not None:
            i = self.downsample(i)
            
        x += i
        x = self.relu(x)
    
        return x
```

- `expansion = 4`: 블록 출력 채널이 `out_channels`의 4배이다.
- `conv1` (1×1): 채널을 줄여 계산량을 줄인다.
- `conv2` (3×3): 실제 특징을 뽑는다.
- `conv3` (1×1): 채널을 4배로 다시 늘린다.
- `x += i`: 잔차 연결이다.

## [셀 11] ResNet 모델 정의

```python
class ResNet(nn.Module):
    def __init__(self, config, output_dim, zero_init_residual=False):
        super().__init__()
                
        block, n_blocks, channels = config
        self.in_channels = channels[0]            
        assert len(n_blocks) == len(channels) == 4
        
        self.conv1 = nn.Conv2d(3, self.in_channels, kernel_size = 7, stride = 2, padding = 3, bias = False)
        self.bn1 = nn.BatchNorm2d(self.in_channels)
        self.relu = nn.ReLU(inplace = True)
        self.maxpool = nn.MaxPool2d(kernel_size = 3, stride = 2, padding = 1)
        
        self.layer1 = self.get_resnet_layer(block, n_blocks[0], channels[0])
        self.layer2 = self.get_resnet_layer(block, n_blocks[1], channels[1], stride = 2)
        self.layer3 = self.get_resnet_layer(block, n_blocks[2], channels[2], stride = 2)
        self.layer4 = self.get_resnet_layer(block, n_blocks[3], channels[3], stride = 2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(self.in_channels, output_dim)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)
        
    def get_resnet_layer(self, block, n_blocks, channels, stride = 1):   
        layers = []        
        if self.in_channels != block.expansion * channels:
            downsample = True
        else:
            downsample = False
        
        layers.append(block(self.in_channels, channels, stride, downsample))
        
        for i in range(1, n_blocks):
            layers.append(block(block.expansion * channels, channels))

        self.in_channels = block.expansion * channels            
        return nn.Sequential(*layers)
        
    def forward(self, x):        
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)        
        x = self.avgpool(x)
        h = x.view(x.shape[0], -1)
        x = self.fc(h)        
        return x, h
```

- `block, n_blocks, channels = config`: 설정에서 블록 종류, 단계별 블록 개수, 단계별 채널 수를 꺼낸다.
- `conv1` (7×7, stride 2) + `maxpool`: 처음에 크기를 크게 줄인다(224 → 56).
- `layer1` ~ `layer4`: 블록 묶음 4단계이다. 2~4단계는 `stride = 2`로 크기를 절반씩 줄인다.
- `nn.AdaptiveAvgPool2d((1,1))`: 특성 맵을 1×1로 평균 낸다.
- `self.fc`: 마지막 분류층이다.
- `zero_init_residual`: True면 블록 마지막 배치 정규화 가중치를 0으로 시작한다(기본값 False라 쓰이지 않음).
- `get_resnet_layer(...)`: 블록 `n_blocks`개를 쌓아 한 단계를 만든다. 첫 블록만 크기·채널을 맞추는 `downsample`을 쓴다.
- `return x, h`: 점수와 특징을 함께 돌려준다.

## [셀 12] 설정을 담을 namedtuple

```python
ResNetConfig = namedtuple('ResNetConfig', ['block', 'n_blocks', 'channels'])
```

## [셀 13] ResNet18, 34 설정

```python
resnet18_config = ResNetConfig(block = BasicBlock,
                               n_blocks = [2,2,2,2],
                               channels = [64, 128, 256, 512])

resnet34_config = ResNetConfig(block = BasicBlock,
                               n_blocks = [3,4,6,3],
                               channels = [64, 128, 256, 512])
```

## [셀 14] ResNet50, 101, 152 설정

```python
resnet50_config = ResNetConfig(block = Bottleneck,
                               n_blocks = [3, 4, 6, 3],
                               channels = [64, 128, 256, 512])

resnet101_config = ResNetConfig(block = Bottleneck,
                                n_blocks = [3, 4, 23, 3],
                                channels = [64, 128, 256, 512])

resnet152_config = ResNetConfig(block = Bottleneck,
                                n_blocks = [3, 8, 36, 3],
                                channels = [64, 128, 256, 512])
```

| 모델 | 블록 | 단계별 블록 수 |
|---|---|---|
| ResNet18 | BasicBlock | 2, 2, 2, 2 |
| ResNet34 | BasicBlock | 3, 4, 6, 3 |
| ResNet50 | Bottleneck | 3, 4, 6, 3 |
| ResNet101 | Bottleneck | 3, 4, 23, 3 |
| ResNet152 | Bottleneck | 3, 8, 36, 3 |

## [셀 15] (참고) 사전 학습된 ResNet50 불러오기

```python
pretrained_model = models.resnet50(pretrained = True)
```

약 100MB를 내려받는다. 구조 비교용이라 건너뛰어도 된다.

## [셀 16] 구조 출력

```python
print(pretrained_model)
```

## [셀 17] ResNet50 모델 생성

```python
OUTPUT_DIM = 2
model = ResNet(resnet50_config, OUTPUT_DIM)
print(model)
```

## [셀 18] 옵티마이저와 손실 함수

```python
optimizer = optim.Adam(model.parameters(), lr=1e-7)
criterion = nn.CrossEntropyLoss()

model = model.to(device)
criterion = criterion.to(device)
```

## [셀 19] top-k 정확도 함수

```python
def calculate_topk_accuracy(y_pred, y, k = 2):
    with torch.no_grad():
        batch_size = y.shape[0]
        _, top_pred = y_pred.topk(k, 1)
        top_pred = top_pred.t()
        correct = top_pred.eq(y.view(1, -1).expand_as(top_pred))
        correct_1 = correct[:1].reshape(-1).float().sum(0, keepdim = True)
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim = True)
        acc_1 = correct_1 / batch_size
        acc_k = correct_k / batch_size
    return acc_1, acc_k
```

- `y_pred.topk(k, 1)`: 점수가 높은 순서로 클래스 k개를 고른다.
- `top_pred.t()`: (배치, k)를 (k, 배치)로 뒤집는다.
- `correct_1`: 1순위 예측이 맞은 개수이다(top-1).
- `correct_k`: k순위 안에 정답이 있는 개수이다(top-k).

## [셀 20] 훈련 함수

```python
def train(model, iterator, optimizer, criterion, device):    
    epoch_loss = 0
    epoch_acc_1 = 0
    epoch_acc_5 = 0
    
    model.train()    
    for (x, y) in iterator:        
        x = x.to(device)
        y = y.to(device)
            
        optimizer.zero_grad()                
        y_pred = model(x)  
        
        loss = criterion(y_pred[0], y) 
        
        acc_1, acc_5 = calculate_topk_accuracy(y_pred[0], y)        
        loss.backward()        
        optimizer.step()        
        
        epoch_loss += loss.item()
        epoch_acc_1 += acc_1.item()
        epoch_acc_5 += acc_5.item()
        
    epoch_loss /= len(iterator)
    epoch_acc_1 /= len(iterator)
    epoch_acc_5 /= len(iterator)        
    return epoch_loss, epoch_acc_1, epoch_acc_5
```

- `y_pred = model(x)`: (점수, 특징) 튜플을 받는다.
- `y_pred[0]`: 그중 점수만 쓴다.

## [셀 21] 평가 함수

```python
def evaluate(model, iterator, criterion, device):    
    epoch_loss = 0
    epoch_acc_1 = 0
    epoch_acc_5 = 0
    
    model.eval()    
    with torch.no_grad():        
        for (x, y) in iterator:
            x = x.to(device)
            y = y.to(device)
            y_pred = model(x)            
            loss = criterion(y_pred[0], y)
            acc_1, acc_5 = calculate_topk_accuracy(y_pred[0], y)

            epoch_loss += loss.item()
            epoch_acc_1 += acc_1.item()
            epoch_acc_5 += acc_5.item()
        
    epoch_loss /= len(iterator)
    epoch_acc_1 /= len(iterator)
    epoch_acc_5 /= len(iterator)        
    return epoch_loss, epoch_acc_1, epoch_acc_5
```

## [셀 22] 걸린 시간 계산 함수

```python
def epoch_time(start_time, end_time):
    elapsed_time = end_time - start_time
    elapsed_mins = int(elapsed_time / 60)
    elapsed_secs = int(elapsed_time - (elapsed_mins * 60))
    return elapsed_mins, elapsed_secs
```

## [셀 23] 훈련 실행

```python
best_valid_loss = float('inf')
EPOCHS = 1  # ⏱ 변경 (책: EPOCHS = 10)

for epoch in range(EPOCHS):    
    start_time = time.monotonic()
    
    train_loss, train_acc_1, train_acc_5 = train(model, train_iterator, optimizer, criterion, device)
    valid_loss, valid_acc_1, valid_acc_5 = evaluate(model, valid_iterator, criterion, device)
        
    if valid_loss < best_valid_loss:
        best_valid_loss = valid_loss
        torch.save(model.state_dict(), 'ResNet-model.pt')  # ★ 변경 (책: '../chap06/data/ResNet-model.pt')

    end_time = time.monotonic()
    epoch_mins, epoch_secs = epoch_time(start_time, end_time)
    
    print(f'Epoch: {epoch+1:02} | Epoch Time: {epoch_mins}m {epoch_secs}s')
    print(f'\tTrain Loss: {train_loss:.3f} | Train Acc @1: {train_acc_1*100:6.2f}% | ' \
          f'Train Acc @5: {train_acc_5*100:6.2f}%')
    print(f'\tValid Loss: {valid_loss:.3f} | Valid Acc @1: {valid_acc_1*100:6.2f}% | ' \
          f'Valid Acc @5: {valid_acc_5*100:6.2f}%')
```

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: `EPOCHS = 10` → `EPOCHS = 1`로 바꿔 두었다. 에포크 하나에 약 4분. 정확도·손실·그래프는 책과 달라지지만 실습 확인에는 문제없다.

**▼ 출력값**
```
Epoch: 01 | Epoch Time: 4m 4s
	Train Loss: 0.698 | Train Acc @1:  50.24% | Train Acc @5: 100.00%
	Valid Loss: 0.699 | Valid Acc @1:  51.19% | Valid Acc @5: 100.00%
...
```

## [셀 24] 테스트 이미지 예측해 CSV로 저장

```python
import pandas as pd
id_list = []
pred_list = []
_id=0
with torch.no_grad():
    for test_path in test_images_filepaths:
        img = Image.open(test_path)
        _id =test_path.split('/')[-1].split('.')[1]
        transform = ImageTransform(size, mean, std)
        img = transform(img, phase='val')
        img = img.unsqueeze(0)
        img = img.to(device)

        model.eval()
        outputs = model(img)
        preds = F.softmax(outputs[0], dim=1)[:, 1].tolist()        
        id_list.append(_id)
        pred_list.append(preds[0])
       
res = pd.DataFrame({
    'id': id_list,
    'label': pred_list
})

res.sort_values(by='id', inplace=True)
res.reset_index(drop=True, inplace=True)

res.to_csv('ReNet.csv', index=False)  # ★ 변경 (책: '../chap06/data/ReNet.csv')
res.head(10)
```

6-1-1의 [셀 18]과 거의 같고, 모델 출력이 튜플이라 `outputs[0]`을 쓰는 점이 다르다.

**▼ 출력값**
```
    id     label
0  109  0.499019
1  145  0.528704
...
```

## [셀 25] 격자 그리는 함수 정의 + 그리기

```python
class_ = classes = {0:'cat', 1:'dog'}
def display_image_grid(images_filepaths, predicted_labels=(), cols=5):
    rows = len(images_filepaths) // cols
    figure, ax = plt.subplots(nrows=rows, ncols=cols, figsize=(12, 6))
    for i, image_filepath in enumerate(images_filepaths):
        image = cv2.imread(image_filepath)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        a = random.choice(res['id'].values)    
        label = res.loc[res['id'] == a, 'label'].values[0]
        
        if label > 0.5:
            label = 1
        else:
            label = 0
        ax.ravel()[i].imshow(image)
        ax.ravel()[i].set_title(class_[label])
        ax.ravel()[i].set_axis_off()
    plt.tight_layout()
    plt.show()
display_image_grid(test_images_filepaths) 
```

6-1-1의 [셀 20]·[셀 21]을 한 셀로 합친 것이다.

---
다음: [../chapter7/README.md](../chapter7/README.md)
