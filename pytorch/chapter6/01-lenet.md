# 01. LeNet-5 (개·고양이 분류) (교재 6-1-1)

> 출처: 출판사 공식 예제 `chap06/python_6장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#6.1.1 LeNet`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (40초) — `⏱ 빨리 돌리기` 적용, 데이터·가중치 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter06
if not exist 06_01_lenet.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 06_01_lenet.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter06\06_01_lenet.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter06` → `06_01_lenet.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter06` 폴더를 먼저 만든다.

## 핵심 개념

- **LeNet-5**: 합성곱층 → 풀링층 → 합성곱층 → 풀링층 → 완전연결층 순서로 된, 가장 기본적인 CNN 구조이다.
- 이 절에서는 개·고양이 사진 400장으로 학습해서 구조를 익힌다. 데이터가 적어서 정확도는 60% 안팎이다.

## 준비

**추가 설치**: 아래 [셀 0]에서 `tqdm`, `opencv-python`, `torchsummary`를 설치한다.

**데이터 내려받기** (창 ②, `chapter06` 폴더로 이동한 뒤)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter06
curl -L -o dogs-vs-cats.zip https://github.com/gilbutITbook/080289/raw/main/chap06/data/dogs-vs-cats.zip
mkdir dogs-vs-cats
tar -xf dogs-vs-cats.zip -C dogs-vs-cats
cd ..
```

코드의 경로는 이미 아래처럼 바꿔 두었다(`# ★ 변경`). **슬래시(`/`)는 그대로** 둔다. [셀 6]이 `/`로 파일 이름을 잘라 레이블을 정하기 때문이다.

| 셀 | 책 경로 | 이 문서 코드 (이미 바꿈) |
|---|---|---|
| [셀 3] | `r'../chap06/data/dogs-vs-cats/Cat/'` | `r'dogs-vs-cats/Cat/'` |
| [셀 3] | `r'../chap06/data/dogs-vs-cats/Dog/'` | `r'dogs-vs-cats/Dog/'` |
| [셀 18] | `'../chap06/data/LesNet.csv'` | `'LesNet.csv'` |

---

## [셀 0] 추가 설치 (책에 없음)

```python
%pip install "numpy<2" tqdm "opencv-python<4.12" torchsummary
```

> 이 셀은 **주피터 노트북 셀에 입력한다**(Anaconda Prompt가 아님). 창 ②에서 하고 싶으면 `conda activate 가상환경이름` → `pip install "numpy<2" tqdm "opencv-python<4.12" torchsummary` (앞의 `%`를 뺀다). 결과는 같다.

- `%pip install ...`: 진행 막대(`tqdm`), 이미지 처리(`cv2`), 모델 요약표(`torchsummary`, [셀 12]에서 씀)를 설치한다.
- `"numpy<2"`: 다른 라이브러리가 numpy를 2.x로 올려 파이토치 1.9.0이 깨지는 것을 막는다.

실행이 끝나면 **Kernel → Restart**를 누르고, 이 셀 맨 앞에 `#`을 붙여 막은 뒤 [셀 1]부터 실행한다.
같은 가상환경에서 이미 설치했다면(앞 절에서 실행했다면) 이 셀은 건너뛴다.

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
import random
from matplotlib import pyplot as plt


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
```

- `from PIL import Image`: 이미지를 열 때 쓴다.
- `from tqdm import tqdm_notebook as tqdm`: 주피터에서 진행 막대를 보여 준다.
- `import random`: 데이터를 섞을 때 쓴다.

## [셀 2] 이미지 전처리 클래스

```python
class ImageTransform():    
    def __init__(self, resize, mean, std):
        self.data_transform = {
            'train': transforms.Compose([
                transforms.RandomResizedCrop(resize, scale=(0.5, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std)
            ]),
            'val': transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(resize),
                transforms.ToTensor(),
                transforms.Normalize(mean, std)
            ])
        }
        
    def __call__(self, img, phase):
        return self.data_transform[phase](img)
```

- `'train': ...`: 훈련용: 무작위로 자르고(원본의 50~100%) 좌우를 뒤집어 데이터를 늘린다.
- `'val': ...`: 검증용: 256으로 줄인 뒤 가운데를 잘라 크기만 맞춘다.
- `transforms.Normalize(mean, std)`: 채널별 평균·표준편차로 정규화한다.
- `__call__(self, img, phase)`: `transform(img, 'train')`처럼 함수처럼 부를 수 있게 한다.

## [셀 3] 이미지 경로 모으고 훈련/검증/테스트로 나누기

```python
cat_directory = r'dogs-vs-cats/Cat/'  # ★ 변경 (책: r'../chap06/data/dogs-vs-cats/Cat/')
dog_directory = r'dogs-vs-cats/Dog/'  # ★ 변경 (책: r'../chap06/data/dogs-vs-cats/Dog/')

cat_images_filepaths = sorted([os.path.join(cat_directory, f) for f in os.listdir(cat_directory)])   
dog_images_filepaths = sorted([os.path.join(dog_directory, f) for f in os.listdir(dog_directory)])
images_filepaths = [*cat_images_filepaths, *dog_images_filepaths]    
correct_images_filepaths = [i for i in images_filepaths if cv2.imread(i) is not None]    

random.seed(42)    
random.shuffle(correct_images_filepaths)
#train_images_filepaths = correct_images_filepaths[:20000] #성능을 향상시키고 싶다면 훈련 데이터셋을 늘려서 테스트해보세요   
#val_images_filepaths = correct_images_filepaths[20000:-10] #훈련과 함께 검증도 늘려줘야 합니다
train_images_filepaths = correct_images_filepaths[:400]    
val_images_filepaths = correct_images_filepaths[400:-10]  
test_images_filepaths = correct_images_filepaths[-10:]    
print(len(train_images_filepaths), len(val_images_filepaths), len(test_images_filepaths))
```

- `os.listdir(cat_directory)`: 폴더 안의 파일 이름을 모두 가져온다.
- `[*cat..., *dog...]`: 고양이·개 경로 목록을 하나로 합친다.
- `if cv2.imread(i) is not None`: 열리지 않는(깨진) 이미지를 뺀다.
- `random.seed(42)` + `random.shuffle(...)`: 정해진 방식으로 섞는다.
- `[:400]`, `[400:-10]`, `[-10:]`: 앞 400장은 훈련, 마지막 10장은 테스트, 나머지는 검증용이다.

**▼ 출력값**
```
400 92 10
```

## [셀 4] 이미지 격자로 보여 주는 함수

```python
def display_image_grid(images_filepaths, predicted_labels=(), cols=5):
    rows = len(images_filepaths) // cols
    figure, ax = plt.subplots(nrows=rows, ncols=cols, figsize=(12, 6))
    for i, image_filepath in enumerate(images_filepaths):
        image = cv2.imread(image_filepath)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        true_label = os.path.normpath(image_filepath).split(os.sep)[-2]
        predicted_label = predicted_labels[i] if predicted_labels else true_label
        color = "green" if true_label == predicted_label else "red"
        ax.ravel()[i].imshow(image)
        ax.ravel()[i].set_title(predicted_label, color=color)
        ax.ravel()[i].set_axis_off()
    plt.tight_layout()
    plt.show()
```

- `cv2.cvtColor(image, cv2.COLOR_BGR2RGB)`: OpenCV의 BGR 색 순서를 RGB로 바꾼다.
- `os.path.normpath(...).split(os.sep)[-2]`: 경로에서 바로 위 폴더 이름(`Cat`/`Dog`)을 정답으로 꺼낸다.
- `ax.ravel()[i]`: 2차원 칸 배열을 1줄로 펴서 i번째 칸을 고른다.

## [셀 5] 테스트 이미지 10장 보기

```python
display_image_grid(test_images_filepaths)
```

## [셀 6] 데이터셋 클래스

```python
class DogvsCatDataset(Dataset):    
    def __init__(self, file_list, transform=None, phase='train'):    
        self.file_list = file_list
        self.transform = transform
        self.phase = phase
        
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):       
        img_path = self.file_list[idx]
        img = Image.open(img_path)        
        img_transformed = self.transform(img, self.phase)
        
        label = img_path.split('/')[-1].split('.')[0]
        if label == 'dog':
            label = 1
        elif label == 'cat':
            label = 0
        return img_transformed, label
```

- `Image.open(img_path)`: 이미지를 연다.
- `self.transform(img, self.phase)`: 훈련용/검증용 전처리를 적용한다.
- `img_path.split('/')[-1].split('.')[0]`: `.../cat.0.jpg`에서 `cat`을 꺼낸다.
- `label = 1` / `label = 0`: 개는 1, 고양이는 0이다.

## [셀 7] 설정값

```python
size = 224
mean = (0.485, 0.456, 0.406)
std = (0.229, 0.224, 0.225)
batch_size = 32
```

`mean`, `std`는 ImageNet 데이터의 채널별 평균과 표준편차로, 흔히 쓰는 값이다.

## [셀 8] 데이터셋 만들고 확인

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
1
```

## [셀 9] 데이터로더 만들고 배치 하나 확인

```python
train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
dataloader_dict = {'train': train_dataloader, 'val': val_dataloader}

batch_iterator = iter(train_dataloader)
inputs, label = next(batch_iterator)
print(inputs.size())
print(label)
```

- `dataloader_dict`: 훈련용·검증용 로더를 사전에 담아 훈련 함수에 한 번에 넘긴다.
- `next(iter(...))`: 배치 하나를 꺼낸다.

**▼ 출력값**
```
torch.Size([32, 3, 224, 224])
tensor([0, 1, 1, 0, 1, 0, ...])
```

## [셀 10] LeNet 모델 정의

```python
class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()
        self.cnn1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=5, stride=1, padding=0) 
        self.relu1 = nn.ReLU() 
        self.maxpool1 = nn.MaxPool2d(kernel_size=2) 
        self.cnn2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=5, stride=1, padding=0) 
        self.relu2 = nn.ReLU() # activation
        self.maxpool2 = nn.MaxPool2d(kernel_size=2)         
        self.fc1 = nn.Linear(32*53*53, 512) 
        self.relu5 = nn.ReLU()         
        self.fc2 = nn.Linear(512, 2) 
        self.output = nn.Softmax(dim=1)        
    
    def forward(self, x):
        out = self.cnn1(x) 
        out = self.relu1(out)
        out = self.maxpool1(out)
        out = self.cnn2(out) 
        out = self.relu2(out) 
        out = self.maxpool2(out) 
        out = out.view(out.size(0), -1) 
        out = self.fc1(out) 
        out = self.fc2(out)                    
        out = self.output(out)
        return out
```

- `cnn1`: `Conv2d(3, 16, kernel_size=5)`: 224×224 → 220×220, 특성 맵 16개
- `maxpool1`: `MaxPool2d(2)`: 220 → 110
- `cnn2`: `Conv2d(16, 32, kernel_size=5)`: 110 → 106, 특성 맵 32개
- `maxpool2`: `MaxPool2d(2)`: 106 → 53
- `fc1`: `Linear(32*53*53, 512)`: 32×53×53 = 89,888개를 512개로 줄인다.
- `fc2`: `Linear(512, 2)`: 클래스 2개 점수를 낸다.
- `nn.Softmax(dim=1)`: 점수를 확률로 바꾼다.

## [셀 11] 모델 생성

```python
model = LeNet()
print(model)
```

## [셀 12] 모델 요약표

```python
#!pip install torchsummary
from torchsummary import summary
summary(model, input_size=(3, 224, 224))
```

- `summary(model, input_size=(3, 224, 224))`: 층마다 출력 크기와 파라미터 수를 표로 보여 준다.

**▼ 출력값**
```
        Layer (type)               Output Shape         Param #
================================================================
            Conv2d-1         [-1, 16, 220, 220]           1,216
              ReLU-2         [-1, 16, 220, 220]               0
         MaxPool2d-3         [-1, 16, 110, 110]               0
...
```

## [셀 13] 학습할 파라미터 수

```python
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f'The model has {count_parameters(model):,} trainable parameters')
```

**▼ 출력값**
```
The model has 46,038,242 trainable parameters
```

대부분이 `fc1`(89,888 × 512)에 있다.

## [셀 14] 옵티마이저와 손실 함수

```python
optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
criterion = nn.CrossEntropyLoss()
```

## [셀 15] 장치로 옮기기

```python
model = model.to(device)
criterion = criterion.to(device)
```

## [셀 16] 훈련 함수 정의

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
            
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = model.state_dict()
                
    time_elapsed = time.time() - since
    print('Training complete in {:.0f}m {:.0f}s'.format(
        time_elapsed // 60, time_elapsed % 60))
    print('Best val Acc: {:4f}'.format(best_acc))
    return model
```

- `for phase in ['train', 'val']:`: 에포크마다 훈련을 한 번 하고, 검증을 한 번 한다.
- `model.train()` / `model.eval()`: 훈련 모드 / 평가 모드로 바꾼다.
- `tqdm(dataloader_dict[phase])`: 진행 막대를 보여 주며 배치를 꺼낸다.
- `torch.set_grad_enabled(phase == 'train')`: 훈련일 때만 기울기를 계산한다.
- `if phase == 'train': loss.backward(); optimizer.step()`: 훈련일 때만 가중치를 고친다.
- `best_model_wts = model.state_dict()`: 검증 정확도가 가장 좋을 때의 가중치를 기억한다.

## [셀 17] 훈련 실행

```python
import time

num_epoch = 1  # ⏱ 변경 (책: num_epoch = 10)
model = train_model(model, dataloader_dict, criterion, optimizer, num_epoch)
```

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: `num_epoch = 10` → `num_epoch = 1`로 바꿔 두었다. 약 1분. 정확도·손실·그래프는 책과 달라지지만 실습 확인에는 문제없다.

**▼ 출력값**
```
Epoch 1/10
--------------------
train Loss: 0.6918 Acc: 0.5325
val Loss: 0.6833 Acc: 0.5761
...
Epoch 10/10
--------------------
train Loss: 0.6368 Acc: 0.6375
val Loss: 0.6494 Acc: 0.6196
Training complete in 4m 14s
Best val Acc: 0.641304
```

## [셀 18] 테스트 이미지 예측해 CSV로 저장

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

res.sort_values(by='id', inplace=True)
res.reset_index(drop=True, inplace=True)

res.to_csv('LesNet.csv', index=False)  # ★ 변경 (책: '../chap06/data/LesNet.csv')
```

- `test_path.split('/')[-1].split('.')[1]`: `cat.115.jpg`에서 번호 `115`를 꺼낸다.
- `img.unsqueeze(0)`: 이미지 한 장에 배치 차원을 붙인다.
- `F.softmax(outputs, dim=1)[:, 1]`: 개(1)일 확률을 꺼낸다.
- `pd.DataFrame(...)`: 번호와 개일 확률을 표로 만든다.
- `res.to_csv(...)`: CSV 파일로 저장한다.

## [셀 19] 결과 확인

```python
res.head(10)
```

**▼ 출력값**
```
    id     label
0  115  0.429972
1  116  0.387843
...
```

## [셀 20] 예측 결과로 격자 그리는 함수 (다시 정의)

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
```

- `random.choice(res['id'].values)`: 결과 표에서 번호 하나를 **무작위로** 고른다.
- `if label > 0.5: label = 1`: 개일 확률이 0.5보다 크면 개로 본다.

## [셀 21] 그리기

```python
display_image_grid(test_images_filepaths) 
```

---
다음: [02-alexnet.md](02-alexnet.md)
