# 03. 조기 종료 (교재 8-3-3)

> 출처: 출판사 공식 예제 `chap08/es-python_8장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `# 8.3.3 조기종료`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 약 7분 (409초) — `⏱ 빨리 돌리기` 적용, 데이터·가중치 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter08
if not exist 08_03_early_stopping.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 08_03_early_stopping.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter08\08_03_early_stopping.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter08` → `08_03_early_stopping.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter08` 폴더를 먼저 만든다.

## 핵심 개념

- **조기 종료(Early Stopping)**: 검증 손실이 몇 번(`patience`) 연속 좋아지지 않으면 학습을 멈춘다. 과적합을 막고 시간을 아낀다.
- **학습률 스케줄러(ReduceLROnPlateau)**: 검증 손실이 좋아지지 않으면 학습률을 줄인다.
- 이 절: 사전 학습된 ResNet50으로 **핫도그 / 핫도그 아님** 사진을 분류하며 두 기능을 쓴다.

## 준비

창 ②에서 (`chapter08` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter08
curl -L -o archive.zip https://github.com/gilbutITbook/080289/raw/main/chap08/data/archive.zip
mkdir archive
tar -xf archive.zip -C archive
mkdir img
cd ..
```
- `archive.zip`(약 46MB) 안에 `train/`, `test/`가 바로 들어 있어서 `archive` 폴더를 먼저 만든다. 훈련 498장, 테스트 500장.
- `img` 폴더: 마지막 셀이 그래프와 모델을 여기에 저장한다.
- ResNet50 사전 학습 가중치(약 100MB)는 코드가 자동으로 내려받는다.

| 셀 | 책 경로 | 이 문서 코드 (이미 바꿈) |
|---|---|---|
| [셀 4] | `r'../chap08/data/archive/train'`, `r'../chap08/data/archive/test'` | `r'archive/train'`, `r'archive/test'` |
| [셀 7] | `path='../chap08/data/checkpoint.pt'` | `path='checkpoint.pt'` |
| [셀 16] | `"../chap08/img/..."` (3곳) | `"img/..."` |

- 추가 설치: `tqdm`(아래 [셀 0]. 5·6장에서 설치했으면 건너뛴다).

---

## [셀 0] 추가 설치 (책에 없음)

```python
%pip install "numpy<2" tqdm
```

> 이 셀은 **주피터 노트북 셀에 입력한다**(Anaconda Prompt가 아님). 창 ②에서 하고 싶으면 `conda activate 가상환경이름` → `pip install "numpy<2" tqdm` (앞의 `%`를 뺀다). 결과는 같다.

- `%pip install ...`: 진행 막대 라이브러리 tqdm을 설치한다.
- `"numpy<2"`: 다른 라이브러리가 numpy를 2.x로 올려 파이토치 1.9.0이 깨지는 것을 막는다.

실행이 끝나면 **Kernel → Restart**를 누르고, 이 셀 맨 앞에 `#`을 붙여 막은 뒤 [셀 1]부터 실행한다.
같은 가상환경에서 이미 설치했다면(앞 문서에서 실행했다면) 이 셀은 건너뛴다.

## [셀 1] 라이브러리 불러오기

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torchvision import transforms, datasets

import matplotlib
import matplotlib.pyplot as plt
import time
import argparse
from tqdm import tqdm
matplotlib.style.use('ggplot')
```

- `argparse`: 명령줄 옵션(`--early-stopping` 등)을 읽는다.
- `from tqdm import tqdm`: 진행 막대.

## [셀 2] 장치

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

## [셀 3] 전처리

```python
train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
```

- 훈련용: 224×224로 바꾸고 좌우·상하 무작위 뒤집기 후 정규화.
- 검증용: 크기만 맞추고 정규화.

## [셀 4] 데이터셋과 데이터로더

```python
train_dataset = datasets.ImageFolder(
    root=r'archive/train',  # ★ 변경 (책: r'../chap08/data/archive/train')
    transform=train_transform
)
train_dataloader = torch.utils.data.DataLoader(
    train_dataset, batch_size=32, shuffle=True,
)
val_dataset = datasets.ImageFolder(
    root=r'archive/test',  # ★ 변경 (책: r'../chap08/data/archive/test')
    transform=val_transform
)
val_dataloader = torch.utils.data.DataLoader(
    val_dataset, batch_size=32, shuffle=False,
)
```

- `ImageFolder`: `hot_dog`, `not_hot_dog` 폴더 이름이 레이블이 된다(0, 1).
- 32장씩 꺼낸다.

## [셀 5] (참고) ResNet50 만드는 함수

```python
def resnet50(pretrained=True):
    model = models.resnet50(progress=True, pretrained=pretrained)
    if requires_grad == False:
        for param in model.parameters():
            param.requires_grad = False
    elif requires_grad == True:
        for param in model.parameters():
            param.requires_grad = True
    model.fc = nn.Linear(2048, 2)
    return model
```

- 층을 고정할지(`requires_grad`) 정하고 마지막 층을 2개 클래스로 바꾸는 함수다. **이 노트북에서는 쓰이지 않는다**(책 코드 그대로).

## [셀 6] 학습률 스케줄러 클래스

```python
class LRScheduler():
    def __init__(
        self, optimizer, patience=5, min_lr=1e-6, factor=0.5
    ):
        self.optimizer = optimizer
        self.patience = patience
        self.min_lr = min_lr
        self.factor = factor
        self.lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau( 
                self.optimizer,
                mode='min',
                patience=self.patience,
                factor=self.factor,
                min_lr=self.min_lr,
                verbose=True
            )
    def __call__(self, val_loss):
        self.lr_scheduler.step(val_loss)
```

- `ReduceLROnPlateau(mode='min', patience=5, factor=0.5, min_lr=1e-6)`: 검증 손실이 5번 좋아지지 않으면 학습률을 절반으로 줄인다(최소 1e-6).
- `__call__(val_loss)`: 에포크마다 검증 손실을 넘겨 호출한다.

## [셀 7] 조기 종료 클래스

```python
class EarlyStopping():
    def __init__(self, patience=5, verbose=False, delta=0, path='checkpoint.pt'):  # ★ 변경 (책: '../chap08/data/checkpoint.pt')
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.delta = delta
        self.path = path
        
    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss
```

- `patience=5`: 5번 연속 좋아지지 않으면 멈춘다.
- `score = -val_loss`: 손실이 작을수록 점수가 크다.
- 좋아지면 `save_checkpoint`로 모델을 저장하고 `counter`를 0으로, 아니면 `counter`를 1 올린다.
- `counter >= patience`이면 `early_stop = True`.

## [셀 8] 옵션 읽기 (argparse)

```python
parser = argparse.ArgumentParser()
parser.add_argument('--lr-scheduler', dest='lr_scheduler', action='store_true')
parser.add_argument('--early-stopping', dest='early_stopping', action='store_true')
parser.add_argument("-f", "--fff", help="a dummy argument to fool ipython", default="1") #주피터 노트북에서 실행할때 필요합니다
args = vars(parser.parse_args())
```

- `--lr-scheduler`, `--early-stopping`: 스크립트로 실행할 때 붙이는 옵션이다.
- `-f` 인자: 주피터가 넘기는 값을 받아 오류를 막는 용도다.
- 주피터에서는 옵션을 줄 수 없어서 둘 다 `False`가 된다. 아래 안내를 본다.

> 💡 **조기 종료를 실제로 켜려면 (책에 없음)**: 이 셀 아래에 `args['early_stopping'] = True` 한 줄을 추가로 실행한다. 학습률 스케줄러도 보려면 `args['lr_scheduler'] = True`.

## [셀 9] 모델과 파라미터 수

```python
#!pip install ipywidgets 혹은
#anaconda prompt에서 conda install -c conda-forge ipywidgets 실행
print(f"Computation device: {device}\n")
model = models.resnet50(pretrained=True).to(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"{total_params:,} total parameters.")
total_trainable_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad)
print(f"{total_trainable_params:,} training parameters.")
```

- `models.resnet50(pretrained=True)`: 사전 학습된 ResNet50을 불러온다(약 100MB 내려받기).
- `p.numel()`: 파라미터 개수. 약 2550만 개이고 모두 학습 대상이다.

**▼ 출력값**
```
Computation device: cpu

25,557,032 total parameters.
25,557,032 training parameters.
```

## [셀 10] 학습률, 에포크, 옵티마이저

```python
lr = 0.001
epochs = 1  # ⏱ 변경 (책: epochs = 100)
optimizer = optim.Adam(model.parameters(), lr=lr)
criterion = nn.CrossEntropyLoss()
```

- `epochs = 100`: 최대 100번. 조기 종료가 켜져 있으면 그 전에 멈춘다.

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: `epochs = 100` → `epochs = 1`로 바꿔 두었다. CPU에서 에포크 하나에 약 6분 걸린다(공식 노트북 기준). 정확도·손실·그래프는 책과 달라지지만 실습 확인에는 문제없다.

## [셀 11] 그래프·모델 파일 이름

```python
loss_plot_name = 'loss'
acc_plot_name = 'accuracy'
model_name = 'model'
```

## [셀 12] 옵션에 따라 스케줄러·조기 종료 만들기

```python
if args['lr_scheduler']:
    print('INFO: Initializing learning rate scheduler')
    lr_scheduler = LRScheduler(optimizer)
    loss_plot_name = 'lrs_loss'
    acc_plot_name = 'lrs_accuracy'
    model_name = 'lrs_model'
if args['early_stopping']:
    print('INFO: Initializing early stopping')
    early_stopping = EarlyStopping()
    loss_plot_name = 'es_loss'
    acc_plot_name = 'es_accuracy'
    model_name = 'es_model'
```

- `args['lr_scheduler']`가 True면 스케줄러를, `args['early_stopping']`이 True면 조기 종료 객체를 만들고 파일 이름 앞에 `lrs_`, `es_`를 붙인다.
- [셀 8]에서 켜지 않았다면 아무것도 출력되지 않는다.

## [셀 13] 훈련 함수

```python
def training(model, train_dataloader, train_dataset, optimizer, criterion):
    print('Training')
    model.train()
    train_running_loss = 0.0
    train_running_correct = 0
    counter = 0
    total = 0
    prog_bar = tqdm(enumerate(train_dataloader), total=int(len(train_dataset)/train_dataloader.batch_size))
    for i, data in prog_bar:
        counter += 1
        data, target = data[0].to(device), data[1].to(device)
        total += target.size(0)
        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, target)
        train_running_loss += loss.item()
        _, preds = torch.max(outputs.data, 1)
        train_running_correct += (preds == target).sum().item()
        loss.backward()
        optimizer.step()
        
    train_loss = train_running_loss / counter
    train_accuracy = 100. * train_running_correct / total
    return train_loss, train_accuracy
```

- `tqdm(enumerate(...), total=...)`: 진행 막대를 보여 주며 배치를 꺼낸다.
- 손실과 정확도(%)를 돌려준다.

## [셀 14] 검증 함수

```python
def validate(model, test_dataloader, val_dataset, criterion):
    print('Validating')
    model.eval()
    val_running_loss = 0.0
    val_running_correct = 0
    counter = 0
    total = 0
    prog_bar = tqdm(enumerate(test_dataloader), total=int(len(val_dataset)/test_dataloader.batch_size))
    with torch.no_grad():
        for i, data in prog_bar:
            counter += 1
            data, target = data[0].to(device), data[1].to(device)
            total += target.size(0)
            outputs = model(data)
            loss = criterion(outputs, target)
            
            val_running_loss += loss.item()
            _, preds = torch.max(outputs.data, 1)
            val_running_correct += (preds == target).sum().item()
        
        val_loss = val_running_loss / counter
        val_accuracy = 100. * val_running_correct / total
        return val_loss, val_accuracy
```

- `torch.no_grad()`로 가중치를 바꾸지 않고 손실과 정확도만 잰다.

## [셀 15] 학습 실행

```python
train_loss, train_accuracy = [], []
val_loss, val_accuracy = [], []
start = time.time()
for epoch in range(epochs):
    print(f"Epoch {epoch+1} of {epochs}")
    train_epoch_loss, train_epoch_accuracy = training(
        model, train_dataloader, train_dataset, optimizer, criterion
    )
    val_epoch_loss, val_epoch_accuracy = validate(
        model, val_dataloader, val_dataset, criterion
    )
    train_loss.append(train_epoch_loss)
    train_accuracy.append(train_epoch_accuracy)
    val_loss.append(val_epoch_loss)
    val_accuracy.append(val_epoch_accuracy)
    if args['lr_scheduler']:
        lr_scheduler(val_epoch_loss)
    if args['early_stopping']:
        early_stopping(val_epoch_loss, model)
        if early_stopping.early_stop:
            break
    print(f"Train Loss: {train_epoch_loss:.4f}, Train Acc: {train_epoch_accuracy:.2f}")
    print(f'Val Loss: {val_epoch_loss:.4f}, Val Acc: {val_epoch_accuracy:.2f}')
end = time.time()
print(f"Training time: {(end-start)/60:.3f} minutes")
```

- 에포크마다 훈련 → 검증을 하고 결과를 모은다.
- 켜져 있으면 `lr_scheduler(val_epoch_loss)`, `early_stopping(val_epoch_loss, model)`을 호출한다.
- `early_stopping.early_stop`이 True면 `break`로 멈춘다.

**▼ 출력값**
```
Epoch 1 of 100
Training
Validating
Train Loss: 2.2000, Train Acc: 62.05
Val Loss: 29.7545, Val Acc: 42.00
Epoch 2 of 100
Training
Validating
...
Training time: 586.703 minutes
```

## [셀 16] 정확도·손실 그래프 저장, 모델 저장

```python
plt.figure(figsize=(10, 7))
plt.plot(train_accuracy, color='green', label='train accuracy')
plt.plot(val_accuracy, color='blue', label='validation accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig(f"img/{acc_plot_name}.png")  # ★ 변경 (책: "../chap08/img/{acc_plot_name}.png")
plt.show()

plt.figure(figsize=(10, 7))
plt.plot(train_loss, color='orange', label='train loss')
plt.plot(val_loss, color='red', label='validation loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.savefig(f"img/{loss_plot_name}.png")  # ★ 변경 (책: "../chap08/img/{loss_plot_name}.png")
plt.show()
    
print('Saving model...')
torch.save(model.state_dict(), f"img/{model_name}.pth")  # ★ 변경 (책: "../chap08/img/{model_name}.pth")
print('TRAINING COMPLETE')
```

- `plt.savefig(...)`: 그래프를 png로 저장한다. **`img` 폴더가 있어야 한다.**
- `torch.save(model.state_dict(), ...)`: 마지막 모델을 저장한다.

**▼ 출력값**
```
Saving model...
TRAINING COMPLETE
```

실행하면 그래프(그림)가 나온다.

---
다음: [../chapter9/README.md](../chapter9/README.md)
