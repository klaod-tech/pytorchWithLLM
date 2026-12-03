# 02. 전이 학습: 특성 추출 기법 (ResNet18로 개·고양이 분류) (교재 5-3-1)

> 출처: 출판사 공식 예제 `chap05/python_5장.ipynb` (코드는 노트북 그대로)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 약 1분 (61초) — `⏱ 빨리 돌리기` 적용, 데이터·가중치 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter05
if not exist 05_02_transfer_learning.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 05_02_transfer_learning.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter05\05_02_transfer_learning.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter05` → `05_02_transfer_learning.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter05` 폴더를 먼저 만든다.

## 핵심 개념

- **전이 학습**: 큰 데이터(ImageNet)로 미리 학습된 모델을 가져와 내 문제에 다시 쓴다.
- **특성 추출 기법**: 미리 학습된 합성곱층은 **고정(학습 안 함)**하고, 마지막 분류층(`fc`)만 새로 만들어 학습한다.

| 기법 | 학습하는 부분 |
|---|---|
| 특성 추출 (이 절) | 마지막 분류층만 |
| 미세 조정 (5-3-2) | 분류층 + 합성곱층 일부 또는 전체 |

## 준비

**데이터 내려받기** (창 ②, `chapter05` 폴더로 이동한 뒤)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter05
curl -L -o catanddog.zip https://github.com/gilbutITbook/080289/raw/main/chap05/data/catanddog.zip
mkdir catanddog
tar -xf catanddog.zip -C catanddog
cd ..
```

- ZIP 안에 `train/`, `test/` 폴더가 바로 들어 있어서 `catanddog` 폴더를 먼저 만들고 그 안에 푼다.
- 코드의 경로는 이미 아래처럼 바꿔 두었다(`# ★ 변경`).

| 셀 | 책 경로 | 이 문서 코드 (이미 바꿈) |
|---|---|---|
| [셀 2] | `'../chap05/data/catanddog/train'` | `'catanddog/train'` |
| [셀 9] | `'../chap05/data/catanddog/'` | `'catanddog/'` |
| [셀 12] | `'../chap05/data/catanddog/test'` | `'catanddog/test'` |
| [셀 13] | `'../chap05/data/catanddog/'` | `'catanddog/'` |

**사전 학습 가중치**: [셀 4]에서 ResNet18 가중치(약 45MB)를 자동으로 내려받는다(인터넷 필요).

**추가 설치**: `cv2`를 불러오므로 아래 [셀 0]에서 `opencv-python`을 설치한다.

---

## [셀 0] 추가 설치 (책에 없음)

```python
%pip install "numpy<2" "opencv-python<4.12"
```

> 이 셀은 **주피터 노트북 셀에 입력한다**(Anaconda Prompt가 아님). 창 ②에서 하고 싶으면 `conda activate 가상환경이름` → `pip install "numpy<2" "opencv-python<4.12"` (앞의 `%`를 뺀다). 결과는 같다.

- `%pip install ...`: 이미지 처리 라이브러리 OpenCV(`cv2`)를 설치한다. 4.12부터는 numpy 2 이상을 요구해서 4.12 미만으로 제한한다.
- `"numpy<2"`: 다른 라이브러리가 numpy를 2.x로 올려 파이토치 1.9.0이 깨지는 것을 막는다.

실행이 끝나면 **Kernel → Restart**를 누르고, 이 셀 맨 앞에 `#`을 붙여 막은 뒤 [셀 1]부터 실행한다.
같은 가상환경에서 이미 설치했다면(앞 절에서 실행했다면) 이 셀은 건너뛴다.

## [셀 1] 라이브러리 불러오기

```python
import os
import numpy as np  # ★ 추가 (책에 없음: 새 노트북에서 필요)
import time
import copy
import glob
import cv2
import shutil

import torch
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
import torch.nn as nn
import torch.optim as optim

import matplotlib.pyplot as plt
```

- `glob`: 파일 이름 패턴(`*.pth`)으로 파일 목록을 찾는다.
- `torchvision.models`: ResNet 같은 유명 모델을 불러온다.

> 이 셀에는 `import numpy as np`가 없다. 5-2를 실행하지 않은 새 노트북이라면 이 셀에 `import numpy as np`를 추가한다(책에 없음).

## [셀 2] 훈련 데이터 불러오기

```python
data_path = 'catanddog/train'  # ★ 변경 (책: '../chap05/data/catanddog/train')
    
transform = transforms.Compose(
                [
                    transforms.Resize([256, 256]),
                    transforms.RandomResizedCrop(224),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                ])
train_dataset = torchvision.datasets.ImageFolder(
    data_path,
    transform=transform
)
train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=32,
    num_workers=8,
    shuffle=True
)

print(len(train_dataset))
```

- `transforms.Resize([256, 256])`: 이미지를 256×256으로 바꾼다.
- `RandomResizedCrop(224)`: 무작위 영역을 잘라 224×224로 만든다(데이터 늘리기 효과).
- `RandomHorizontalFlip()`: 50% 확률로 좌우를 뒤집는다.
- `ImageFolder(data_path, ...)`: 폴더 이름(`Cat`, `Dog`)을 레이블로 쓴다. 알파벳 순서라 Cat=0, Dog=1이다.
- `num_workers=8`: 데이터를 읽는 보조 프로세스 8개를 쓴다.

**▼ 출력값**
```
385
```

## [셀 3] 훈련 이미지 24장 보기

```python
samples, labels = iter(train_loader).next()
classes = {0:'cat', 1:'dog'}
fig = plt.figure(figsize=(16,24))
for i in range(24):
    a = fig.add_subplot(4,6,i+1)
    a.set_title(classes[labels[i].item()])
    a.axis('off')
    a.imshow(np.transpose(samples[i].numpy(), (1,2,0)))
plt.subplots_adjust(bottom=0.2, top=0.6, hspace=0)
```

- `iter(train_loader).next()`: 배치 하나(32장)를 꺼낸다.
- `np.transpose(..., (1,2,0))`: 텐서 (채널, 높이, 너비)를 그림용 (높이, 너비, 채널)로 바꾼다.

## [셀 4] 사전 학습된 ResNet18 불러오기

```python
resnet18 = models.resnet18(pretrained=True)
```

ImageNet으로 학습된 가중치까지 함께 불러온다.

## [셀 5] 합성곱층 고정

```python
def set_parameter_requires_grad(model, feature_extracting=True):
    if feature_extracting:
        for param in model.parameters():
            param.requires_grad = False
            
set_parameter_requires_grad(resnet18)
```

- `param.requires_grad = False`: 이 파라미터는 학습하지 않도록(기울기 계산 안 함) 고정한다.

## [셀 6] 분류층 교체

```python
resnet18.fc = nn.Linear(512, 2)
```

원래 1000개 클래스(ImageNet)를 내던 마지막 층을 2개 클래스(개, 고양이)용으로 새로 만든다. 새로 만든 층은 `requires_grad=True`이다.

## [셀 7] 학습할 파라미터 확인

```python
for name, param in resnet18.named_parameters():
    if param.requires_grad:
        print(name, param.data)
```

**▼ 출력값**
```
fc.weight tensor([[ 0.0290, -0.0368, -0.0243,  ...,  0.0268,  0.0337,  0.0388],
        [ 0.0173, -0.0082,  0.0215,  ..., -0.0272, -0.0227, -0.0236]])
fc.bias tensor([-0.0427, -0.0383])
```

`fc`층만 학습 대상인 것을 확인할 수 있다.

## [셀 8] 같은 방식으로 모델 하나 더 만들기

```python
model = models.resnet18(pretrained = True)

for param in model.parameters():
    param.requires_grad = False

model.fc = torch.nn.Linear(512, 2)
for param in model.fc.parameters():
    param.requires_grad = True

optimizer = torch.optim.Adam(model.fc.parameters())
cost = torch.nn.CrossEntropyLoss()
print(model)
```

- `model = models.resnet18(...)`: [셀 4]~[셀 6]과 같은 과정을 한 셀에서 한다. 이 `model`은 [셀 14]에서 쓰인다.
- `optim.Adam(model.fc.parameters())`: 분류층 파라미터만 옵티마이저에 넘긴다.

## [셀 9] 훈련 함수 정의

```python
def train_model(model, dataloaders, criterion, optimizer, device, num_epochs=1, is_train=True):  # ⏱ 변경 (책: num_epochs=13)
    since = time.time()    
    acc_history = []
    loss_history = []
    best_acc = 0.0
    
    for epoch in range(num_epochs):
        print('Epoch {}/{}'.format(epoch, num_epochs - 1))
        print('-' * 10)

        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in dataloaders:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            model.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / len(dataloaders.dataset)
        epoch_acc = running_corrects.double() / len(dataloaders.dataset)

        print('Loss: {:.4f} Acc: {:.4f}'.format(epoch_loss, epoch_acc))

        if epoch_acc > best_acc:
            best_acc = epoch_acc

        acc_history.append(epoch_acc.item())
        loss_history.append(epoch_loss)        
        torch.save(model.state_dict(), os.path.join('catanddog/', '{0:0=2d}.pth'.format(epoch)))  # ★ 변경 (책: '../chap05/data/catanddog/')
        print()

    time_elapsed = time.time() - since
    print('Training complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
    print('Best Acc: {:4f}'.format(best_acc))    
    return acc_history, loss_history
```

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: 첫 줄의 `num_epochs=13` → `num_epochs=1`로 바꿔 두었다. 저장되는 가중치 파일도 1개(`00.pth`)로 줄어 [셀 14] 평가도 빨라진다. 정확도·손실·그래프는 책과 달라지지만 실습 확인에는 문제없다.

- `num_epochs=13`: 기본으로 13번 반복한다.
- `running_loss += loss.item() * inputs.size(0)`: 배치 손실 × 배치 크기를 더해 전체 손실 합을 구한다.
- `running_corrects += torch.sum(preds == labels.data)`: 맞힌 개수를 더한다.
- `epoch_loss`, `epoch_acc`: 전체 데이터 수로 나눠 에포크 평균을 낸다.
- `torch.save(model.state_dict(), ...)`: 에포크마다 가중치를 `00.pth`, `01.pth` … 파일로 저장한다.

## [셀 10] 학습할 파라미터만 모아 옵티마이저 만들기

```python
params_to_update = []
for name,param in resnet18.named_parameters():
    if param.requires_grad == True:
        params_to_update.append(param)
        print("\t",name)
            
optimizer = optim.Adam(params_to_update)
```

**▼ 출력값**
```
	 fc.weight
	 fc.bias
```

## [셀 11] 훈련 실행

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.CrossEntropyLoss()
train_acc_hist, train_loss_hist = train_model(resnet18, train_loader, criterion, optimizer, device)
```

**▼ 출력값**
```
Epoch 0/12
----------
Loss: 0.5614 Acc: 0.7221

Epoch 1/12
----------
Loss: 0.4387 Acc: 0.7948
...
```

CPU에서는 에포크마다 시간이 꽤 걸린다.
- `Epoch 0/12` 아래 분홍색 `UserWarning: Named tensors ...`는 파이토치 1.9가 내는 **경고**이다. 오류가 아니므로 기다리면 Loss/Acc가 이어서 나온다.
- `Epoch 0/12`로 나오면 [셀 10] 첫 줄을 책대로(`num_epochs=13`) 적은 것이다. 13번 다 돌아도 되지만, 줄이려면 **Kernel → Interrupt** → [셀 10]을 `num_epochs=1`로 고쳐 다시 실행 → [셀 11]을 다시 실행한다(`Epoch 0/0`으로 나오면 맞다).

## [셀 12] 테스트 데이터 불러오기

```python
test_path = 'catanddog/test'  # ★ 변경 (책: '../chap05/data/catanddog/test')

transform = transforms.Compose(
                [
                    transforms.Resize(224),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                ])
test_dataset = torchvision.datasets.ImageFolder(
    root=test_path,
    transform=transform
)
test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=32,
    num_workers=1,
    shuffle=True
)

print(len(test_dataset))
```

- `Resize(224)` + `CenterCrop(224)`: 테스트할 때는 무작위 변형 없이 가운데를 잘라 224×224로 맞춘다.

**▼ 출력값**
```
98
```

## [셀 13] 평가 함수 정의

```python
def eval_model(model, dataloaders, device):
    since = time.time()    
    acc_history = []
    best_acc = 0.0

    saved_models = glob.glob('catanddog/' + '*.pth')  # ★ 변경 (책: '../chap05/data/catanddog/')
    saved_models.sort()
    print('saved_model', saved_models)

    for model_path in saved_models:
        print('Loading model', model_path)

        model.load_state_dict(torch.load(model_path))
        model.eval()
        model.to(device)
        running_corrects = 0

        for inputs, labels in dataloaders:
            inputs = inputs.to(device)
            labels = labels.to(device)

            with torch.no_grad():
                outputs = model(inputs)

            _, preds = torch.max(outputs.data, 1)           
            preds[preds >= 0.5] = 1
            preds[preds < 0.5] = 0
            running_corrects += preds.eq(labels.cpu()).int().sum()
            
        epoch_acc = running_corrects.double() / len(dataloaders.dataset)
        print('Acc: {:.4f}'.format(epoch_acc))
        
        if epoch_acc > best_acc:
            best_acc = epoch_acc

        acc_history.append(epoch_acc.item())
        print()

    time_elapsed = time.time() - since
    print('Validation complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
    print('Best Acc: {:4f}'.format(best_acc))
    
    return acc_history
```

- `glob.glob('...' + '*.pth')`: 훈련 중 저장한 `.pth` 파일을 모두 찾는다.
- `model.load_state_dict(torch.load(model_path))`: 저장한 가중치를 하나씩 불러온다.
- `model.eval()`: 평가 모드로 바꾼다.
- `torch.max(outputs.data, 1)`: 점수가 가장 큰 클래스를 예측값으로 고른다.
- `preds.eq(labels.cpu())`: 예측과 정답이 같은지 비교한다.

## [셀 14] 평가 실행

```python
val_acc_hist = eval_model(resnet18, test_loader, device)
```

저장된 13개 가중치 파일마다 테스트 정확도를 출력한다.

## [셀 15] 훈련·테스트 정확도 그래프

```python
plt.plot(train_acc_hist)
plt.plot(val_acc_hist)
plt.show()
```

## [셀 16] 훈련 손실 그래프

```python
plt.plot(train_loss_hist)
plt.show()
```

## [셀 17] 이미지 변환 함수

```python
def im_convert(tensor):  
    image=tensor.clone().detach().numpy()  
    image=image.transpose(1,2,0)  
    image=image*(np.array((0.5,0.5,0.5))+np.array((0.5,0.5,0.5)))  
    image=image.clip(0,1)  
    return image  
```

- `tensor.clone().detach().numpy()`: 텐서를 복사하고 기울기 추적을 끊은 뒤 넘파이로 바꾼다.
- `transpose(1,2,0)`: (채널, 높이, 너비) → (높이, 너비, 채널)로 바꾼다.
- `clip(0,1)`: 값을 0~1 범위로 자른다.

## [셀 18] 예측 결과 그려 보기

```python
classes = {0:'cat', 1:'dog'}

dataiter=iter(test_loader)  
images,labels=dataiter.next()  
output=model(images)  
_,preds=torch.max(output,1) 

fig=plt.figure(figsize=(25,4))  
for idx in np.arange(20):  
    ax=fig.add_subplot(2,10,idx+1,xticks=[],yticks=[])  
    plt.imshow(im_convert(images[idx]))  
    a.set_title(classes[labels[i].item()])
    ax.set_title("{}({})".format(str(classes[preds[idx].item()]),str(classes[labels[idx].item()])),color=("green" if preds[idx]==labels[idx] else "red"))  
plt.show()  
plt.subplots_adjust(bottom=0.2, top=0.6, hspace=0)
```

- `dataiter.next()`: 테스트 배치 하나를 꺼낸다.
- `output=model(images)`: [셀 8]에서 만든 `model`로 예측한다.
- `ax.set_title("예측(정답)", color=...)`: 맞히면 초록, 틀리면 빨강으로 제목을 쓴다.

---
다음: [03-feature-map.md](03-feature-map.md)
