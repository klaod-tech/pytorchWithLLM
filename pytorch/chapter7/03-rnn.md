# 03. RNN 계층 구현 (nn.RNN, IMDB 감성 분류) (교재 7-4-2)

> 출처: 출판사 공식 예제 `chap07/python_7장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `# 7.2.2. RNN`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 약 9분 (529초) — `⏱ 빨리 돌리기` 적용, 데이터·가중치 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter07
if not exist 07_03_rnn.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 07_03_rnn.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter07\07_03_rnn.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter07` → `07_03_rnn.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter07` 폴더를 먼저 만든다.

## 핵심 개념

- **nn.RNN (계층)**: 문장 전체를 한 번에 넣으면 시점마다의 반복을 알아서 해 준다(7-4-1의 RNNCell은 `for`문을 직접 썼다).
- 출력 `x[:, -1, :]`: 마지막 시점의 은닉 상태로 문장을 분류한다.

## 준비

- 데이터: IMDB 영화 리뷰(긍정/부정)를 **코드가 자동으로 내려받는다**(약 84MB, 압축 풀기까지 몇 분). 노트북 폴더 아래 `.data` 폴더에 저장된다.
- 추가 설치: `torchtext` 0.10.0 (파이토치 1.9.0과 짝이 맞는 버전, 아래 [셀 0]).
- 7-4-1에서 [셀 0]을 실행했다면 다시 설치하지 않는다.

---

## [셀 0] 추가 설치 (책에 없음)

```python
%pip install "numpy<2" torchtext==0.10.0
```

> 이 셀은 **주피터 노트북 셀에 입력한다**(Anaconda Prompt가 아님). 창 ②에서 하고 싶으면 `conda activate 가상환경이름` → `pip install "numpy<2" torchtext==0.10.0` (앞의 `%`를 뺀다). 결과는 같다.

- `%pip install ...`: 텍스트 데이터 도구 torchtext를 설치한다.
- `"numpy<2"`: 다른 라이브러리가 numpy를 2.x로 올려 파이토치 1.9.0이 깨지는 것을 막는다.

실행이 끝나면 **Kernel → Restart**를 누르고, 이 셀 맨 앞에 `#`을 붙여 막은 뒤 [셀 1]부터 실행한다.
같은 가상환경에서 이미 설치했다면(앞 문서에서 실행했다면) 이 셀은 건너뛴다.

## [셀 1] 라이브러리 불러오기

```python
import torch
import torchtext
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import time
```

## [셀 2] 데이터 준비 (필드, IMDB, 나누기, 사전)

```python
start=time.time()

TEXT = torchtext.legacy.data.Field(sequential = True, batch_first = True, lower = True)
LABEL = torchtext.legacy.data.Field(sequential = False, batch_first = True) 

from torchtext.legacy import datasets
train_data, test_data = datasets.IMDB.splits(TEXT, LABEL)
train_data, valid_data = train_data.split(split_ratio = 0.8)

TEXT.build_vocab(train_data, max_size=10000, min_freq=10, vectors=None)
LABEL.build_vocab(train_data)

BATCH_SIZE = 100
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
```

- `Field(sequential=True, batch_first=True, lower=True)`: 이번에는 길이를 고정하지 않고, 배치 차원을 앞에 둔다.
- `train_data.split(split_ratio=0.8)`: 훈련 8 : 검증 2.
- `build_vocab(..., max_size=10000, min_freq=10)`: 단어 사전을 만든다.

> 💡 **멈춘 것처럼 보여도 기다린다.** `downloading aclImdb_v1.tar.gz ... 100%` 분홍 막대(오류 아님)가 나온 뒤에도 압축을 풀고 리뷰 파일 5만 개를 읽느라 **몇 분** 동안 아무 출력 없이 `[*]`로 있다. **Interrupt·Restart를 누르지 않는다**(처음부터 다시 읽는다). 이 셀 번호가 숫자로 바뀌면 끝난 것이다.
> 7-2에서 이미 받았어도 이 노트북에서 파일을 다시 읽으므로 몇 분 걸린다(`.data` 폴더는 노트북 폴더에 하나만 있으면 다시 내려받지는 않는다).
- `BATCH_SIZE = 100`.

## [셀 3] 반복자

```python
train_iterator, valid_iterator, test_iterator = torchtext.legacy.data.BucketIterator.splits(
    (train_data, valid_data, test_data), 
    batch_size = BATCH_SIZE,
    device = device)
```

- 길이가 비슷한 문장끼리 100개씩 묶는다.

## [셀 4] 사전 크기, 클래스 수

```python
vocab_size = len(TEXT.vocab)
n_classes = 2
```

- `n_classes = 2`: 긍정/부정 2개다.

## [셀 5] BasicRNN 모델 정의

```python
class BasicRNN(nn.Module):
    def __init__(self, n_layers, hidden_dim, n_vocab, embed_dim, n_classes, dropout_p = 0.2):
        super(BasicRNN, self).__init__()
        self.n_layers = n_layers 
        self.embed = nn.Embedding(n_vocab, embed_dim) 
        self.hidden_dim = hidden_dim
        self.dropout = nn.Dropout(dropout_p)
        self.rnn = nn.RNN(embed_dim, self.hidden_dim, num_layers = self.n_layers, batch_first = True) 
        self.out = nn.Linear(self.hidden_dim, n_classes) 

    def forward(self, x):
        x = self.embed(x) 
        h_0 = self._init_state(batch_size = x.size(0)) 
        x, _ = self.rnn(x, h_0) 
        h_t = x[:, -1, :] 
        self.dropout(h_t)
        logit = torch.sigmoid(self.out(h_t))
        return logit

    def _init_state(self, batch_size = 1):
        weight = next(self.parameters()).data 
        return weight.new(self.n_layers, batch_size, self.hidden_dim).zero_()
```

- `nn.RNN(embed_dim, hidden_dim, num_layers=..., batch_first=True)`: RNN 계층. (배치, 단어 수, 벡터) 모양을 받는다.
- `_init_state(...)`: 은닉 상태를 0으로 만든다. 모양은 (층 수, 배치, 은닉 크기).
- `x, _ = self.rnn(x, h_0)`: 모든 시점의 출력이 `x`에 담긴다.
- `h_t = x[:, -1, :]`: 마지막 시점만 꺼낸다.
- `torch.sigmoid(self.out(h_t))`: 2개 점수를 0~1로 바꾼다.

## [셀 6] 모델, 손실 함수, 옵티마이저

```python
model = BasicRNN(n_layers = 1, hidden_dim = 256, n_vocab = vocab_size, embed_dim = 128, n_classes = n_classes, dropout_p = 0.5)
model.to(device)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
```

- 층 1개, 은닉 256, 단어 벡터 128, 드롭아웃 0.5.

## [셀 7] 훈련 함수

```python
def train(model, optimizer, train_iter):
    model.train()
    for b, batch in enumerate(train_iter):
        x, y = batch.text.to(device), batch.label.to(device)
        y.data.sub_(1)
        optimizer.zero_grad()

        logit = model(x)
        loss = F.cross_entropy(logit, y)
        loss.backward()
        optimizer.step()

        if b % 50 == 0:
            print("Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}".format(e,
                                                                           b * len(x),
                                                                           len(train_iter.dataset),
                                                                           100. * b / len(train_iter),
                                                                           loss.item()))
```

- `y.data.sub_(1)`: 레이블 번호 1·2를 0·1로 바꾼다(`<unk>`이 0번을 차지하므로).
- `if b % 50 == 0`: 50배치마다 진행률과 손실을 출력한다.
- 출력에 쓰는 `e`는 [셀 9]의 반복 변수다(함수 밖 변수).

## [셀 8] 평가 함수

```python
def evaluate(model, val_iter):
    model.eval()
    corrects, total, total_loss = 0, 0, 0

    for batch in val_iter:
        x, y = batch.text.to(device), batch.label.to(device)
        y.data.sub_(1) 
        logit = model(x)
        loss = F.cross_entropy(logit, y, reduction = "sum")
        total += y.size(0)
        total_loss += loss.item()
        corrects += (logit.max(1)[1].view(y.size()).data == y.data).sum()
        
    avg_loss = total_loss / len(val_iter.dataset)
    avg_accuracy = corrects / total
    return avg_loss, avg_accuracy
```

- `reduction="sum"`: 손실을 평균 대신 합으로 구해 나중에 전체 개수로 나눈다.
- `logit.max(1)[1]`: 점수가 큰 쪽의 번호가 예측이다.

## [셀 9] 훈련 실행

```python
BATCH_SIZE = 100
LR = 0.001
EPOCHS = 1  # ⏱ 변경 (책: EPOCHS = 5)
for e in range(1, EPOCHS + 1):
    train(model, optimizer, train_iterator)
    val_loss, val_accuracy = evaluate(model, valid_iterator)
    print("[EPOCH: %d], Validation Loss: %5.2f | Validation Accuracy: %5.2f" % (e, val_loss, val_accuracy))
```

- `EPOCHS = 5`: 에포크마다 검증 손실·정확도를 출력한다.

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: `EPOCHS = 5` → `EPOCHS = 1`로 바꿔 두었다. 1회로 줄여도 약 9분 걸린다(이 PC에서 측정). 정확도·손실·그래프는 책과 달라지지만 실습 확인에는 문제없다.

**▼ 출력값**
```
Train Epoch: 1 [0/20000 (0%)]	Loss: 0.695734
Train Epoch: 1 [5000/20000 (25%)]	Loss: 0.697002
Train Epoch: 1 [10000/20000 (50%)]	Loss: 0.700943
Train Epoch: 1 [15000/20000 (75%)]	Loss: 0.691708
[EPOCH: 1], Validation Loss:  0.69 | Validation Accuracy:  0.51
Train Epoch: 2 [0/20000 (0%)]	Loss: 0.692522
Train Epoch: 2 [5000/20000 (25%)]	Loss: 0.689648
Train Epoch: 2 [10000/20000 (50%)]	Loss: 0.693150
Train Epoch: 2 [15000/20000 (75%)]	Loss: 0.691025
[EPOCH: 2], Validation Loss:  0.69 | Validation Accuracy:  0.50
Train Epoch: 3 [0/20000 (0%)]	Loss: 0.694444
Train Epoch: 3 [5000/20000 (25%)]	Loss: 0.693492
...
[EPOCH: 5], Validation Loss:  0.69 | Validation Accuracy:  0.50
```

## [셀 10] 테스트

```python
test_loss, test_acc = evaluate(model,test_iterator)
print("Test Loss: %5.2f | Test Accuracy: %5.2f" % (test_loss, test_acc))
```

**▼ 출력값**
```
Test Loss:  0.69 | Test Accuracy:  0.56
```

---
다음: [04-lstm-cell.md](04-lstm-cell.md)
