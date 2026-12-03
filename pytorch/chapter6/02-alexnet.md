# 02. AlexNet (개·고양이 분류) (교재 6-1-2)

> 출처: 출판사 공식 예제 `chap06/python_6장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#6.1.3 AlexNet`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (44초) — `⏱ 빨리 돌리기` 적용, 데이터·가중치 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter06
if not exist 06_02_alexnet.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 06_02_alexnet.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter06\06_02_alexnet.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter06` → `06_02_alexnet.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter06` 폴더를 먼저 만든다.

## 핵심 개념

- **AlexNet**: 합성곱층 5개와 완전연결층 3개로 된 CNN이다. ReLU와 드롭아웃을 본격적으로 쓴 모델이다.
- 데이터 준비 과정은 LeNet(6-1-1)과 같고, **입력 크기(256)와 모델**만 다르다.

## 준비

창 ②에서 (`chapter06` 폴더로 이동한 뒤 받는다. **6-1-1에서 이미 받았으면 건너뛴다**):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter06
curl -L -o dogs-vs-cats.zip https://github.com/gilbutITbook/080289/raw/main/chap06/data/dogs-vs-cats.zip
mkdir dogs-vs-cats
tar -xf dogs-vs-cats.zip -C dogs-vs-cats
cd ..
```
- 추가 설치와 데이터는 6-1-1과 같다(`tqdm`, `opencv-python`, `torchsummary` / `dogs-vs-cats`). 6-1-1의 [셀 0]을 실행하지 않았다면 그 셀을 먼저 실행한다.
- 경로도 6-1-1과 같은 방식으로 바꾼다.
- 저장 경로는 `'alexnet.csv'`로 이미 바꿔 두었다(`# ★ 변경`).
- **같은 노트북에서 6-1-1에 이어서** 실행한다고 가정한 코드이다. 새 노트북이라면 아래 "헷갈리기 쉬운 점"을 본다.

---

## [셀 1] 라이브러리 불러오기

```python
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torch.autograd import Variable
from torch import optim
import torch.nn as nn
import torch.nn.functional as F
import os
import cv2
from PIL import Image
from tqdm import tqdm_notebook as tqdm
import random, time  # ★ 추가 (책에 없음: 새 노트북에서 필요)
from matplotlib import pyplot as plt  # ★ 추가 (책에 없음: 새 노트북에서 필요)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
```

6-1-1의 [셀 1]에서 `random`과 `pyplot`만 빠진 셀이다.

## [셀 2] 이미지 전처리 클래스

6-1-1의 [셀 2] `ImageTransform`과 **똑같다**.

## [셀 3] 이미지 경로 나누기

6-1-1의 [셀 3]과 **똑같다**. 결과도 `400 92 10`이다.

## [셀 4] 데이터셋 클래스

6-1-1의 [셀 6] `DogvsCatDataset`과 **똑같다**.

## [셀 5] 설정값

```python
size = 256
mean = (0.485, 0.456, 0.406)
std = (0.229, 0.224, 0.225)
batch_size = 32
```

LeNet(224)과 달리 입력 크기를 **256**으로 쓴다.

## [셀 6] 데이터셋 만들기

```python
train_dataset = DogvsCatDataset(train_images_filepaths, transform=ImageTransform(size, mean, std), phase='train')
val_dataset = DogvsCatDataset(val_images_filepaths, transform=ImageTransform(size, mean, std), phase='val')
test_dataset = DogvsCatDataset(val_images_filepaths, transform=ImageTransform(size, mean, std), phase='val')

index = 0
print(train_dataset.__getitem__(index)[0].size())
print(train_dataset.__getitem__(index)[1])
```

**▼ 출력값**
```
torch.Size([3, 256, 256])
1
```

## [셀 7] 데이터로더

```python
train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
dataloader_dict = {'train': train_dataloader, 'val': val_dataloader}

batch_iterator = iter(train_dataloader)
inputs, label = next(batch_iterator)
print(inputs.size())
print(label)
```

**▼ 출력값**
```
torch.Size([32, 3, 256, 256])
tensor([0, 1, 0, 1, 0, 0, ...])
```

## [셀 8] AlexNet 모델 정의

```python
class AlexNet(nn.Module):
    def __init__(self) -> None:
        super(AlexNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
```

- `Conv2d(3, 64, kernel_size=11, stride=4, padding=2)`: 큰 필터(11×11)를 4칸씩 건너뛰며 적용해 크기를 크게 줄인다(256 → 63).
- `Conv2d(64, 192, kernel_size=5, padding=2)` 등: 합성곱층을 5개 쌓는다.
- `nn.AdaptiveAvgPool2d((6, 6))`: 입력 크기와 상관없이 출력을 6×6으로 맞춘다.
- `nn.Dropout()`: 기본 비율 0.5로 드롭아웃한다.
- `nn.Linear(256 * 6 * 6, 4096)`: 256×6×6 = 9216개를 받는다.
- `torch.flatten(x, 1)`: 배치 차원은 두고 나머지를 1차원으로 편다.
- `-> torch.Tensor`: 반환 자료형을 적어 둔 표시(타입 힌트)이다. 동작에는 영향이 없다.

## [셀 9] 모델 생성

```python
model = AlexNet()
model.to(device)
```

## [셀 10] 옵티마이저와 손실 함수

```python
optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
criterion = nn.CrossEntropyLoss()
```

## [셀 11] 모델 요약표

```python
from torchsummary import summary
summary(model, input_size=(3, 256, 256))
```

**▼ 출력값**
```
            Conv2d-1           [-1, 64, 63, 63]          23,296
              ReLU-2           [-1, 64, 63, 63]               0
         MaxPool2d-3           [-1, 64, 31, 31]               0
...
```

## [셀 12] 훈련 함수 정의

```python
def train_model(model, dataloader_dict, criterion, optimizer, num_epoch):    
    since = time.time()
    best_acc = 0.0
    
    for epoch in range(num_epoch):
        print('Epoch {}/{}'.format(epoch + 1, num_epoch))
        print('-'*20)
        
        for phase in ['train', 'val']:            
            if phase == 'train':
                model.train()
            else:
                model.eval()
                
            epoch_loss = 0.0
            epoch_corrects = 0
            
            for inputs, labels in tqdm(dataloader_dict[phase]):
                inputs = inputs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()
                
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                        
                    epoch_loss += loss.item() * inputs.size(0)
                    epoch_corrects += torch.sum(preds == labels.data)
                    
            epoch_loss = epoch_loss / len(dataloader_dict[phase].dataset)
            epoch_acc = epoch_corrects.double() / len(dataloader_dict[phase].dataset)
            
            print('{} Loss: {:.4f} Acc: {:.4f}'.format(phase, epoch_loss, epoch_acc))
   
    time_elapsed = time.time() - since
    print('Training complete in {:.0f}m {:.0f}s'.format(
        time_elapsed // 60, time_elapsed % 60))
    return model
```

6-1-1의 [셀 16]에서 **최고 정확도를 기억하는 부분만 빠진** 함수이다. 줄별 설명은 6-1-1을 본다.

## [셀 13] 훈련 실행

```python
num_epoch = 1  # ⏱ 변경 (책: num_epoch = 10)
model = train_model(model, dataloader_dict, criterion, optimizer, num_epoch)
```

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: `num_epoch = 10` → `num_epoch = 1`로 바꿔 두었다. 약 1~2분. 정확도·손실·그래프는 책과 달라지지만 실습 확인에는 문제없다.

**▼ 출력값**
```
Epoch 1/10
--------------------
train Loss: 0.6933 Acc: 0.4850
val Loss: 0.6925 Acc: 0.5543
...
Epoch 10/10
--------------------
train Loss: 0.6932 Acc: 0.5200
val Loss: 0.6937 Acc: 0.4457
Training complete in 6m 21s
```

손실이 0.693 근처에서 거의 줄지 않는다. 2개 중 하나를 찍는 수준(50%)이다.

## [셀 14] 테스트 이미지 예측해 CSV로 저장

```python
import pandas as pd
id_list = []
pred_list = []
_id=0
with torch.no_grad():
    for test_path in tqdm(test_images_filepaths):
        img = Image.open(test_path)
        _id =test_path.split('/')[-1].split('.')[1]
        transform = ImageTransform(size, mean, std)
        img = transform(img, phase='val')
        img = img.unsqueeze(0)
        img = img.to(device)

        model.eval()
        outputs = model(img)
        preds = F.softmax(outputs, dim=1)[:, 1].tolist()
        
        id_list.append(_id)
        pred_list.append(preds[0])
       
res = pd.DataFrame({
    'id': id_list,
    'label': pred_list
})
res.to_csv('alexnet.csv', index=False)  # ★ 변경 (책: '../chap06/data/alexnet.csv')
```

6-1-1의 [셀 18]과 거의 같고, 정렬하지 않고 바로 `alexnet.csv`로 저장하는 점만 다르다.

## [셀 15] 결과 확인

```python
res.head(10)
```

**▼ 출력값**
```
    id     label
0  207  0.496089
1   99  0.497346
...
```

## [셀 16] 격자 그리는 함수

6-1-1의 [셀 20]과 **똑같다**.

## [셀 17] 그리기

```python
display_image_grid(test_images_filepaths) 
```

---
다음: [03-vggnet.md](03-vggnet.md)
