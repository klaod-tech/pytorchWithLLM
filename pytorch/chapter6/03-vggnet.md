# 03. VGGNet (개·고양이 분류) (교재 6-1-3)

> 출처: 출판사 공식 예제 `chap06/python_6장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#6.1.4 VGGNet`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 약 3분 (187초) — `⏱ 빨리 돌리기` 적용, 데이터·가중치 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter06
if not exist 06_03_vggnet.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 06_03_vggnet.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter06\06_03_vggnet.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter06` → `06_03_vggnet.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter06` 폴더를 먼저 만든다.

## 핵심 개념

- **VGGNet**: 3×3 작은 필터의 합성곱층을 여러 개 쌓고, 풀링으로 크기를 줄이는 단순한 구조를 반복한다.
- 층 수에 따라 VGG11·13·16·19가 있다. 이 절에서는 **설정 리스트**로 층 구성을 정해 VGG11을 만든다.
- 이 절은 데이터를 `ImageFolder`로 불러온다(6-1-1, 6-1-2와 다름).

## 준비

**데이터 내려받기** (6장 노트북 폴더에서. 5장의 `catanddog`와 내용이 다르다.)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter06
curl -L -o catanddog.zip https://github.com/gilbutITbook/080289/raw/main/chap06/data/catanddog.zip
mkdir catanddog
tar -xf catanddog.zip -C catanddog
cd ..
```

| 셀 | 책 경로 | 이 문서 코드 (이미 바꿈) |
|---|---|---|
| [셀 9] | `'../chap06/data/catanddog/train'` | `'catanddog/train'` |
| [셀 9] | `'../chap06/data/catanddog/test'` | `'catanddog/test'` |
| [셀 19] | `'../chap06/data/VGG-model.pt'` | `'VGG-model.pt'` |
| [셀 20] | `'../chap06/data/VGG-model.pt'` | `'VGG-model.pt'` |

**사전 학습 가중치**: [셀 8]이 VGG11-BN 가중치를 내려받는다. **약 500MB**이고 구조를 출력만 하므로, 내려받기 부담스러우면 건너뛰어도 이후 셀에 영향이 없다.

**CPU 소요**: 공식 노트북 기준으로 에포크 하나에 7~8분 걸렸다(5에포크).

---

## [셀 1] 라이브러리 불러오기

```python
import copy
import time  # ★ 추가 (책에 없음: 새 노트북에서 필요)
import matplotlib.pyplot as plt  # ★ 추가 (책에 없음: 새 노트북에서 필요)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data as data
import torchvision
import torchvision.transforms as transforms
import torchvision.datasets as Datasets

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

- `import copy`: 객체를 통째로 복사할 때 쓴다([셀 11]).
- `torch.utils.data as data`: `random_split`, `DataLoader`를 `data.`으로 쓴다.

## [셀 2] VGG 모델 정의

```python
class VGG(nn.Module):
    def __init__(self, features, output_dim):
        super().__init__()        
        self.features = features        
        self.avgpool = nn.AdaptiveAvgPool2d(7)        
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace = True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace = True),
            nn.Dropout(0.5),
            nn.Linear(4096, output_dim),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        h = x.view(x.shape[0], -1)
        x = self.classifier(h)
        return x, h
```

- `self.features = features`: 합성곱 부분은 밖에서 만들어 넘겨받는다([셀 4]).
- `nn.AdaptiveAvgPool2d(7)`: 출력을 7×7로 맞춘다.
- `nn.Linear(512 * 7 * 7, 4096)`: 512×7×7 = 25,088개를 받는다.
- `return x, h`: 예측 점수 `x`와 펼친 특징 `h`를 **함께** 돌려준다. 그래서 뒤에서 `y_pred, _ = model(x)`처럼 받는다.

## [셀 3] VGG 종류별 설정

```python
vgg11_config = [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M']

vgg13_config = [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M']

vgg16_config = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 
                512, 'M']

vgg19_config = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 
                512, 512, 512, 512, 'M']
```

- 숫자 (예: `64`): 출력 채널이 그 숫자인 3×3 합성곱층 하나이다.
- `'M'`: 최대 풀링층 하나이다.
- `vgg11_config`: 숫자가 8개라 합성곱층 8개 + 완전연결층 3개 = 11층이다.

## [셀 4] 설정으로 합성곱 부분 만드는 함수

```python
def get_vgg_layers(config, batch_norm):    
    layers = []
    in_channels = 3
    
    for c in config:
        assert c == 'M' or isinstance(c, int)
        if c == 'M':
            layers += [nn.MaxPool2d(kernel_size = 2)]
        else:
            conv2d = nn.Conv2d(in_channels, c, kernel_size = 3, padding = 1)
            if batch_norm:
                layers += [conv2d, nn.BatchNorm2d(c), nn.ReLU(inplace = True)]
            else:
                layers += [conv2d, nn.ReLU(inplace = True)]
            in_channels = c
            
    return nn.Sequential(*layers)
```

- `in_channels = 3`: 첫 입력은 RGB 3채널이다.
- `assert c == 'M' or isinstance(c, int)`: 설정값이 `'M'`이나 정수가 아니면 바로 오류를 낸다.
- `if c == 'M':`: 풀링층을 추가한다.
- `nn.Conv2d(in_channels, c, kernel_size = 3, padding = 1)`: 크기는 유지하고 채널만 `c`로 바꾸는 합성곱층이다.
- `if batch_norm:`: 배치 정규화를 넣을지 정한다.
- `in_channels = c`: 다음 층의 입력 채널을 이번 출력 채널로 바꾼다.

## [셀 5] VGG11 합성곱 부분 만들기

```python
vgg11_layers = get_vgg_layers(vgg11_config, batch_norm = True)
```

## [셀 6] 구조 확인

```python
print(vgg11_layers)
```

## [셀 7] VGG11 모델 생성

```python
OUTPUT_DIM = 2
model = VGG(vgg11_layers, OUTPUT_DIM)
print(model)
```

출력 클래스는 2개(개, 고양이)이다.

## [셀 8] (참고) 사전 학습된 VGG11-BN 구조 보기

```python
import torchvision.models as models
pretrained_model = models.vgg11_bn(pretrained = True)
print(pretrained_model)
```

직접 만든 모델과 파이토치가 제공하는 모델의 구조가 같은지 비교하는 셀이다. **약 500MB를 내려받으므로** 건너뛰어도 된다.

## [셀 9] 데이터 전처리와 불러오기

```python
train_transforms = transforms.Compose([
                           transforms.Resize((256, 256)),
                           transforms.RandomRotation(5),
                           transforms.RandomHorizontalFlip(0.5),
                           transforms.ToTensor(),
                           transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])])

test_transforms = transforms.Compose([
                           transforms.Resize((256, 256)),
                           transforms.ToTensor(),
                           transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])])
```

- `RandomRotation(5)`: -5도~5도 사이로 무작위 회전한다.
- `RandomHorizontalFlip(0.5)`: 50% 확률로 좌우를 뒤집는다.
- `test_transforms`: 테스트용은 무작위 변형 없이 크기와 정규화만 한다.

> 노트북에서는 위 전처리와 아래 데이터 불러오기가 서로 다른 셀이지만, 이 문서에서는 [셀 9] 하나로 묶었다. 두 셀로 나눠 적어도 결과는 같다.

```python
train_path = 'catanddog/train'  # ★ 변경 (책: '../chap06/data/catanddog/train')
test_path = 'catanddog/test'  # ★ 변경 (책: '../chap06/data/catanddog/test')

train_dataset = torchvision.datasets.ImageFolder(
    train_path,
    transform=train_transforms
)

test_dataset = torchvision.datasets.ImageFolder(
    test_path,
    transform=test_transforms
)

print(len(train_dataset)), print(len(test_dataset))
```

**▼ 출력값**
```
529
12
```

## [셀 10] 훈련/검증 나누기

```python
VALID_RATIO = 0.9
n_train_examples = int(len(train_dataset) * VALID_RATIO)
n_valid_examples = len(train_dataset) - n_train_examples

train_data, valid_data = data.random_split(train_dataset, 
                                           [n_train_examples, n_valid_examples])
```

- `VALID_RATIO = 0.9`: 이름은 VALID지만 실제로는 **훈련 비율**(90%)이다.
- `data.random_split(...)`: 무작위로 476장(훈련)과 53장(검증)으로 나눈다.

## [셀 11] 검증 데이터에는 테스트용 전처리 적용

```python
valid_data = copy.deepcopy(valid_data)
valid_data.dataset.transform = test_transforms
```

- `copy.deepcopy(valid_data)`: 검증 데이터를 통째로 복사한다. 복사하지 않으면 훈련 데이터의 전처리까지 같이 바뀐다.
- `.dataset.transform = test_transforms`: 검증 데이터는 무작위 변형 없이 처리하도록 바꾼다.

## [셀 12] 개수 확인

```python
print(f'Number of training examples: {len(train_data)}')
print(f'Number of validation examples: {len(valid_data)}')
print(f'Number of testing examples: {len(test_dataset)}')
```

**▼ 출력값**
```
Number of training examples: 476
Number of validation examples: 53
Number of testing examples: 12
```

## [셀 13] 데이터로더

```python
BATCH_SIZE = 128
train_iterator = data.DataLoader(train_data, 
                                 shuffle = True, 
                                 batch_size = BATCH_SIZE)

valid_iterator = data.DataLoader(valid_data, 
                                 batch_size = BATCH_SIZE)

test_iterator = data.DataLoader(test_dataset, 
                                batch_size = BATCH_SIZE)
```

## [셀 14] 옵티마이저와 손실 함수

```python
optimizer = optim.Adam(model.parameters(), lr = 1e-7)
criterion = nn.CrossEntropyLoss()

model = model.to(device)
criterion = criterion.to(device)
```

학습률이 `1e-7`(0.0000001)로 매우 작다.

## [셀 15] 정확도 계산 함수

```python
def calculate_accuracy(y_pred, y):
    top_pred = y_pred.argmax(1, keepdim = True)
    correct = top_pred.eq(y.view_as(top_pred)).sum()
    acc = correct.float() / y.shape[0]
    return acc
```

- `y_pred.argmax(1, keepdim = True)`: 점수가 가장 큰 클래스를 (배치, 1) 모양으로 고른다.
- `y.view_as(top_pred)`: 정답을 예측과 같은 모양으로 맞춘다.
- `.eq(...).sum()`: 같은 것의 개수를 센다.

## [셀 16] 훈련 함수

```python
def train(model, iterator, optimizer, criterion, device):    
    epoch_loss = 0
    epoch_acc = 0
    
    model.train()    
    for (x, y) in iterator:        
        x = x.to(device)
        y = y.to(device)
        
        optimizer.zero_grad()                
        y_pred, _ = model(x)        
        loss = criterion(y_pred, y)       
        acc = calculate_accuracy(y_pred, y)        
        loss.backward()        
        optimizer.step()
        
        epoch_loss += loss.item()
        epoch_acc += acc.item()        
    return epoch_loss / len(iterator), epoch_acc / len(iterator)
```

- `y_pred, _ = model(x)`: 모델이 (점수, 특징)을 돌려주므로 점수만 받는다.
- `epoch_loss / len(iterator)`: 배치 평균 손실이다.

## [셀 17] 평가 함수

```python
def evaluate(model, iterator, criterion, device):    
    epoch_loss = 0
    epoch_acc = 0
    
    model.eval()    
    with torch.no_grad():        
        for (x, y) in iterator:
            x = x.to(device)
            y = y.to(device)
            y_pred, _ = model(x)
            loss = criterion(y_pred, y)
            acc = calculate_accuracy(y_pred, y)
            epoch_loss += loss.item()
            epoch_acc += acc.item()        
    return epoch_loss / len(iterator), epoch_acc / len(iterator)
```

[셀 16]과 같지만, 평가 모드와 `torch.no_grad()`로 가중치를 바꾸지 않는다.

## [셀 18] 걸린 시간 계산 함수

```python
def epoch_time(start_time, end_time):
    elapsed_time = end_time - start_time
    elapsed_mins = int(elapsed_time / 60)
    elapsed_secs = int(elapsed_time - (elapsed_mins * 60))
    return elapsed_mins, elapsed_secs
```

## [셀 19] 훈련 실행

```python
EPOCHS = 1  # ⏱ 변경 (책: EPOCHS = 5)
best_valid_loss = float('inf')
for epoch in range(EPOCHS):    
    start_time = time.monotonic()    
    train_loss, train_acc = train(model, train_iterator, optimizer, criterion, device)
    valid_loss, valid_acc = evaluate(model, valid_iterator, criterion, device)
        
    if valid_loss < best_valid_loss:
        best_valid_loss = valid_loss
        torch.save(model.state_dict(), 'VGG-model.pt')  # ★ 변경 (책: '../chap06/data/VGG-model.pt')

    end_time = time.monotonic()
    epoch_mins, epoch_secs = epoch_time(start_time, end_time)
    
    print(f'Epoch: {epoch+1:02} | Epoch Time: {epoch_mins}m {epoch_secs}s')
    print(f'\tTrain Loss: {train_loss:.3f} | Train Acc: {train_acc*100:.2f}%')
    print(f'\t Valid. Loss: {valid_loss:.3f} |  Valid. Acc: {valid_acc*100:.2f}%')
```

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: `EPOCHS = 5` → `EPOCHS = 1`로 바꿔 두었다. 그래도 에포크 하나에 몇 분 걸린다. 메모리가 부족하면 [셀 13]의 `BATCH_SIZE = 128`도 `32`로 줄인다. 정확도·손실·그래프는 책과 달라지지만 실습 확인에는 문제없다.

- `best_valid_loss = float('inf')`: 가장 좋은 검증 손실을 무한대로 시작한다.
- `time.monotonic()`: 걸린 시간을 재려고 현재 시각을 기록한다.
- `if valid_loss < best_valid_loss:`: 검증 손실이 가장 낮을 때만 가중치를 파일로 저장한다.

**▼ 출력값**
```
Epoch: 01 | Epoch Time: 8m 27s
	Train Loss: 0.691 | Train Acc: 54.48%
	 Valid. Loss: 0.693 |  Valid. Acc: 52.83%
...
```

## [셀 20] 테스트 정확도

```python
model.load_state_dict(torch.load('VGG-model.pt'))  # ★ 변경 (책: '../chap06/data/VGG-model.pt')
test_loss, test_acc = evaluate(model, test_iterator, criterion, device)
print(f'Test Loss: {test_loss:.3f} | Test Acc: {test_acc*100:.2f}%')
```

**▼ 출력값**
```
Test Loss: 0.693 | Test Acc: 50.00%
```

## [셀 21] 예측 결과 모으는 함수

```python
def get_predictions(model, iterator):
    model.eval()
    images = []
    labels = []
    probs = []
    
    with torch.no_grad():
        for (x, y) in iterator:
            x = x.to(device)
            y_pred, _ = model(x)
            y_prob = F.softmax(y_pred, dim = -1)
            top_pred = y_prob.argmax(1, keepdim = True)
            images.append(x.cpu())
            labels.append(y.cpu())
            probs.append(y_prob.cpu())

    images = torch.cat(images, dim = 0)
    labels = torch.cat(labels, dim = 0)
    probs = torch.cat(probs, dim = 0)
    return images, labels, probs
```

- `F.softmax(y_pred, dim = -1)`: 점수를 확률로 바꾼다.
- `images.append(x.cpu())`: 배치마다 이미지·정답·확률을 모은다.
- `torch.cat(..., dim = 0)`: 모은 배치들을 하나로 이어 붙인다.

## [셀 22] 맞힌 예제만 골라 확신이 큰 순서로 정렬

```python
images, labels, probs = get_predictions(model, test_iterator)
pred_labels = torch.argmax(probs, 1)
corrects = torch.eq(labels, pred_labels)
correct_examples = []

for image, label, prob, correct in zip(images, labels, probs, corrects):
    if correct:
        correct_examples.append((image, label, prob))

correct_examples.sort(reverse = True, key = lambda x: torch.max(x[2], dim = 0).values)
```

- `torch.eq(labels, pred_labels)`: 맞혔는지 True/False로 표시한다.
- `if correct:`: 맞힌 예제만 모은다.
- `sort(reverse = True, key = ...)`: 예측 확률이 높은(확신이 큰) 순서로 정렬한다.

## [셀 23] 이미지 정규화 함수

```python
def normalize_image(image):
    image_min = image.min()
    image_max = image.max()
    image.clamp_(min = image_min, max = image_max)
    image.add_(-image_min).div_(image_max - image_min + 1e-5)
    return image
```

정규화된 이미지 값을 그림으로 보기 좋게 0~1 범위로 되돌린다.

## [셀 24] 맞힌 예제 그리는 함수

```python
def plot_most_correct(correct, classes, n_images, normalize = True):
    rows = int(np.sqrt(n_images))
    cols = int(np.sqrt(n_images))
    fig = plt.figure(figsize = (25, 20))
    for i in range(rows*cols):
        ax = fig.add_subplot(rows, cols, i+1)        
        image, true_label, probs = correct[i]
        image = image.permute(1, 2, 0)
        true_prob = probs[true_label]
        correct_prob, correct_label = torch.max(probs, dim = 0)
        true_class = classes[true_label]
        correct_class = classes[correct_label]

        if normalize:
            image = normalize_image(image)

        ax.imshow(image.cpu().numpy())
        ax.set_title(f'true label: {true_class} ({true_prob:.3f})\n' \
                     f'pred label: {correct_class} ({correct_prob:.3f})')
        ax.axis('off')
        
    fig.subplots_adjust(hspace = 0.4)
```

- `rows = int(np.sqrt(n_images))`: 5장이면 2×2 = 4장을 그린다.
- `image.permute(1, 2, 0)`: (채널, 높이, 너비) → (높이, 너비, 채널)로 바꾼다.
- `ax.set_title(...)`: 실제 레이블과 예측 레이블, 각 확률을 쓴다.

## [셀 25] 그리기

```python
classes = test_dataset.classes
N_IMAGES = 5
plot_most_correct(correct_examples, classes, N_IMAGES)
```

`test_dataset.classes`는 폴더 이름 목록 `['Cat', 'Dog']`이다.

---
다음: [04-resnet.md](04-resnet.md)
