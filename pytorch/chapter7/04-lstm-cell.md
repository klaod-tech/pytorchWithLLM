# 04. LSTM 셀 구현 (MNIST) (교재 7-5-2)

> 출처: 출판사 공식 예제 `chap07/python_7장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `# 7.3.2 LSTMCell`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 약 1분 (75초) — `⏱ 빨리 돌리기` 적용, 데이터·가중치 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter07
if not exist 07_04_lstm_cell.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 07_04_lstm_cell.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter07\07_04_lstm_cell.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter07` → `07_04_lstm_cell.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter07` 폴더를 먼저 만든다.

## 핵심 개념

- **LSTM**: RNN의 기울기 소멸 문제를 줄이려고 **게이트 3개(입력·망각·출력)**와 **셀 상태**를 둔 구조다.
- 이 절: LSTM 셀을 직접 만들어 MNIST 손글씨(28×28)를 **한 줄(28픽셀)씩 28번** 읽게 해서 분류한다.

## 준비

- 데이터: MNIST를 **코드가 자동으로 내려받는다**(약 12MB). 노트북 옆 `MNIST_DATASET` 폴더에 저장된다(경로는 코드에 이미 반영).
- 추가 설치 없음.

---

## [셀 1] 라이브러리, 장치, 시드

```python
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as dataset
from torch.autograd import Variable
from torch.nn import Parameter
from torch import Tensor
import torch.nn.functional as F
from torch.utils.data import DataLoader
import math

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
cuda = True if torch.cuda.is_available() else False
    
Tensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor    

torch.manual_seed(125)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(125)
```

- `Tensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor`: GPU가 없으므로 CPU 텐서를 쓴다.
- `torch.manual_seed(125)`: 무작위 값을 고정해 결과를 재현한다.

## [셀 2] 전처리

```python
import torchvision.transforms as transforms

mnist_transform = transforms.Compose([
    transforms.ToTensor(), 
    transforms.Normalize((0.5,), (1.0,))
])
```

- `Normalize((0.5,), (1.0,))`: 픽셀 값에서 0.5를 빼서 -0.5~0.5 범위로 만든다.

## [셀 3] MNIST 내려받기

```python
from torchvision.datasets import MNIST

download_root = 'MNIST_DATASET'  # ★ 변경 (책: '../chap07/MNIST_DATASET')

train_dataset = MNIST(download_root, transform=mnist_transform, train=True, download=True)
valid_dataset = MNIST(download_root, transform=mnist_transform, train=False, download=True)
test_dataset = MNIST(download_root, transform=mnist_transform, train=False, download=True)
```

- `MNIST(download_root, ..., train=True, download=True)`: 훈련 6만 장. `train=False`는 테스트 1만 장이다.

**▼ 출력값**
```
Downloading http://yann.lecun.com/exdb/mnist/train-images-idx3-ubyte.gz to e:/torch/chap07/MNIST_DATASET\MNIST\raw\train-images-idx3-ubyte.gz
Extracting e:/torch/chap07/MNIST_DATASET\MNIST\raw\train-images-idx3-ubyte.gz to e:/torch/chap07/MNIST_DATASET\MNIST\raw
Downloading http://yann.lecun.com/exdb/mnist/train-labels-idx1-ubyte.gz to e:/torch/chap07/MNIST_DATASET\MNIST\raw\train-labels-idx1-ubyte.gz
Extracting e:/torch/chap07/MNIST_DATASET\MNIST\raw\train-labels-idx1-ubyte.gz to e:/torch/chap07/MNIST_DATASET\MNIST\raw
Downloading http://yann.lecun.com/exdb/mnist/t10k-images-idx3-ubyte.gz to e:/torch/chap07/MNIST_DATASET\MNIST\raw\t10k-images-idx3-ubyte.gz
Extracting e:/torch/chap07/MNIST_DATASET\MNIST\raw\t10k-images-idx3-ubyte.gz to e:/torch/chap07/MNIST_DATASET\MNIST\raw
Downloading http://yann.lecun.com/exdb/mnist/t10k-labels-idx1-ubyte.gz to e:/torch/chap07/MNIST_DATASET\MNIST\raw\t10k-labels-idx1-ubyte.gz
Extracting e:/torch/chap07/MNIST_DATASET\MNIST\raw\t10k-labels-idx1-ubyte.gz to e:/torch/chap07/MNIST_DATASET\MNIST\raw
Processing...
Done!
```

## [셀 4] 데이터로더

```python
batch_size = 64
train_loader = DataLoader(dataset=train_dataset, 
                         batch_size=batch_size,
                         shuffle=True)
valid_loader = DataLoader(dataset=test_dataset, 
                         batch_size=batch_size,
                         shuffle=True)
test_loader = DataLoader(dataset=test_dataset, 
                         batch_size=batch_size,
                         shuffle=True)
```

- 64장씩 꺼낸다. 검증용·테스트용 모두 테스트 데이터를 쓴다.

## [셀 5] 에포크 수 계산

```python
batch_size = 100
n_iters = 600  # ⏱ 변경 (책: n_iters = 6000)
num_epochs = n_iters / (len(train_dataset) / batch_size)
num_epochs = int(num_epochs)
```

- `n_iters = 6000`: 총 학습 횟수.
- `num_epochs = 6000 / (60000 / 100)` = 10 에포크.

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: `n_iters = 6000` → `n_iters = 600`로 바꿔 두었다. 1에포크만 돈다. 정확도·손실·그래프는 책과 달라지지만 실습 확인에는 문제없다.

## [셀 6] LSTM 셀 정의

```python
class LSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size, bias=True):
        super(LSTMCell, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.bias = bias
        self.x2h = nn.Linear(input_size, 4 * hidden_size, bias=bias)
        self.h2h = nn.Linear(hidden_size, 4 * hidden_size, bias=bias)
        self.reset_parameters()

    def reset_parameters(self):
        std = 1.0 / math.sqrt(self.hidden_size)
        for w in self.parameters():
            w.data.uniform_(-std, std)
    
    def forward(self, x, hidden):        
        hx, cx = hidden        
        x = x.view(-1, x.size(1))
        
        gates = self.x2h(x) + self.h2h(hx)    
        gates = gates.squeeze()        
        ingate, forgetgate, cellgate, outgate = gates.chunk(4, 1)
        
        ingate = F.sigmoid(ingate)
        forgetgate = F.sigmoid(forgetgate)
        cellgate = F.tanh(cellgate)
        outgate = F.sigmoid(outgate)
        
        cy = torch.mul(cx, forgetgate) +  torch.mul(ingate, cellgate)        
        hy = torch.mul(outgate, F.tanh(cy))        
        return (hy, cy)
```

- `x2h`, `h2h`: 입력과 이전 은닉 상태를 각각 `4 * hidden_size`로 바꾼다(게이트 4개분).
- `reset_parameters()`: 가중치를 -1/√h ~ 1/√h 범위의 균등 분포로 초기화한다.
- `gates.chunk(4, 1)`: 4등분해 입력·망각·셀·출력 게이트로 쓴다.
- `cy = cx * forgetgate + ingate * cellgate`: 이전 셀 상태 중 잊을 것은 잊고 새 정보를 더한다.
- `hy = outgate * tanh(cy)`: 새 은닉 상태다.

## [셀 7] LSTM 모델 정의

```python
class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, layer_dim, output_dim, bias=True):
        super(LSTMModel, self).__init__()
        self.hidden_dim = hidden_dim
         
        self.layer_dim = layer_dim               
        self.lstm = LSTMCell(input_dim, hidden_dim, layer_dim)          
        self.fc = nn.Linear(hidden_dim, output_dim)
         
    def forward(self, x):        
        if torch.cuda.is_available():
            h0 = Variable(torch.zeros(self.layer_dim, x.size(0), self.hidden_dim).cuda())
        else:
            h0 = Variable(torch.zeros(self.layer_dim, x.size(0), self.hidden_dim))

        if torch.cuda.is_available():
            c0 = Variable(torch.zeros(self.layer_dim, x.size(0), self.hidden_dim).cuda())
        else:
            c0 = Variable(torch.zeros(self.layer_dim, x.size(0), hidden_dim))
                           
        outs = []        
        cn = c0[0,:,:]
        hn = h0[0,:,:]

        for seq in range(x.size(1)):
            hn, cn = self.lstm(x[:,seq,:], (hn,cn)) 
            outs.append(hn)
                
        out = outs[-1].squeeze()        
        out = self.fc(out) 
        return out
```

- `h0`, `c0`: 은닉 상태와 셀 상태를 0으로 시작한다.
- `for seq in range(x.size(1))`: 28줄을 차례로 셀에 넣는다.
- `outs[-1]`: 마지막 줄까지 읽은 은닉 상태로 `fc`가 10개 숫자를 분류한다.

## [셀 8] 모델, 손실 함수, 옵티마이저

```python
input_dim = 28
hidden_dim = 128
layer_dim = 1  
output_dim = 10
 
model = LSTMModel(input_dim, hidden_dim, layer_dim, output_dim)
if torch.cuda.is_available():
    model.cuda()
criterion = nn.CrossEntropyLoss()
learning_rate = 0.1 
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
```

- 입력 28(한 줄의 픽셀), 은닉 128, 출력 10.
- `SGD(..., lr=0.1)`.

## [셀 9] 훈련 실행

```python
seq_dim = 28 
loss_list = []
iter = 0
for epoch in range(num_epochs):
    for i, (images, labels) in enumerate(train_loader):          
        if torch.cuda.is_available():
            images = Variable(images.view(-1, seq_dim, input_dim).cuda())
            labels = Variable(labels.cuda())
        else:
            images = Variable(images.view(-1, seq_dim, input_dim))
            labels = Variable(labels)
          
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        if torch.cuda.is_available():
            loss.cuda()

        loss.backward()
        optimizer.step()        
        loss_list.append(loss.item())
        iter += 1
         
        if iter % 500 == 0:         
            correct = 0
            total = 0
            for images, labels in valid_loader:
                if torch.cuda.is_available():
                    images = Variable(images.view(-1, seq_dim, input_dim).cuda())
                else:
                    images = Variable(images.view(-1 , seq_dim, input_dim))
                
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                 
                total += labels.size(0)
                if torch.cuda.is_available():
                    correct += (predicted.cpu() == labels.cpu()).sum()
                else:
                    correct += (predicted == labels).sum()
             
            accuracy = 100 * correct / total
            print('Iteration: {}. Loss: {}. Accuracy: {}'.format(iter, loss.item(), accuracy))
```

- `images.view(-1, seq_dim, input_dim)`: (배치, 28줄, 28픽셀)로 바꾼다.
- `if iter % 500 == 0`: 500번마다 검증 정확도를 출력한다.

**▼ 출력값**
```
Iteration: 500. Loss: 2.237457513809204. Accuracy: 21.420000076293945
Iteration: 1000. Loss: 0.8156253695487976. Accuracy: 75.58000183105469
Iteration: 1500. Loss: 0.4442233443260193. Accuracy: 89.0199966430664
Iteration: 2000. Loss: 0.2941139340400696. Accuracy: 92.5199966430664
Iteration: 2500. Loss: 0.10072824358940125. Accuracy: 94.36000061035156
Iteration: 3000. Loss: 0.07324947416782379. Accuracy: 96.41000366210938
Iteration: 3500. Loss: 0.07463668286800385. Accuracy: 96.52999877929688
Iteration: 4000. Loss: 0.02473960630595684. Accuracy: 97.38999938964844
Iteration: 4500. Loss: 0.05208646133542061. Accuracy: 97.23999786376953
Iteration: 5000. Loss: 0.08925972133874893. Accuracy: 97.2300033569336
Iteration: 5500. Loss: 0.16396191716194153. Accuracy: 96.95999908447266
Iteration: 6000. Loss: 0.03904556855559349. Accuracy: 97.61000061035156
...
Iteration: 9000. Loss: 0.03081698529422283. Accuracy: 97.87999725341797
```

## [셀 10] 평가 함수

```python
def evaluate(model, val_iter):    
    corrects, total, total_loss = 0, 0, 0
    model.eval()
    for images, labels in val_iter:
        if torch.cuda.is_available():
            images = Variable(images.view(-1, seq_dim, input_dim).cuda())
        else:
            images = Variable(images.view(-1 , seq_dim, input_dim)).to(device)
                
        logit = model(images).to(device)
        loss = F.cross_entropy(logit, labels, reduction = "sum")
        _, predicted = torch.max(logit.data, 1)
        total += labels.size(0)
        total_loss += loss.item()
        corrects += (predicted == labels).sum()

    avg_loss = total_loss / len(val_iter.dataset)
    avg_accuracy = corrects / total
    return avg_loss, avg_accuracy
```

## [셀 11] 테스트

```python
test_loss, test_acc = evaluate(model,test_loader)
print("Test Loss: %5.2f | Test Accuracy: %5.2f" % (test_loss, test_acc))
```

**▼ 출력값**
```
Test Loss:  0.06 | Test Accuracy:  0.98
```

---
다음: [05-lstm.md](05-lstm.md)
