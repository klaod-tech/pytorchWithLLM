# 02. RNN 셀 구현 (RNNCell, IMDB 감성 분류) (교재 7-4-1)

> 출처: 출판사 공식 예제 `chap07/python_7장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `# 7.2.1 RNNCell`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 약 4분 (243초) — `⏱ 빨리 돌리기` 적용, 데이터·가중치 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter07
if not exist 07_02_rnn_cell.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 07_02_rnn_cell.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter07\07_02_rnn_cell.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter07` → `07_02_rnn_cell.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter07` 폴더를 먼저 만든다.

## 핵심 개념

- **RNN**: 앞 단어의 정보를 은닉 상태(`ht`)에 담아 다음 단어로 넘기며 문장을 읽는 신경망이다.
- **RNNCell**: 한 시점(단어 하나)만 처리하는 셀이다. 문장 길이만큼 `for`문으로 직접 반복해야 한다(7-4-2의 `nn.RNN`은 반복까지 해 준다).
- 이 절: IMDB 영화 리뷰를 긍정/부정으로 분류한다.

## 준비

- 데이터: IMDB 영화 리뷰(긍정/부정)를 **코드가 자동으로 내려받는다**(약 84MB, 압축 풀기까지 몇 분). 노트북 폴더 아래 `.data` 폴더에 저장된다.
- 추가 설치: `torchtext` 0.10.0 (파이토치 1.9.0과 짝이 맞는 버전, 아래 [셀 0]).

---

## [셀 0] 추가 설치 (책에 없음)

```python
%pip install "numpy<2" torchtext==0.10.0
```

> 이 셀은 **주피터 노트북 셀에 입력한다**(Anaconda Prompt가 아님). 창 ②에서 하고 싶으면 `conda activate 가상환경이름` → `pip install "numpy<2" torchtext==0.10.0` (앞의 `%`를 뺀다). 결과는 같다.

- `%pip install ...`: 텍스트 데이터 도구 torchtext를 설치한다. 0.10.0이 파이토치 1.9.0과 짝이 맞고, 책이 쓰는 `torchtext.legacy`가 들어 있다.
- `"numpy<2"`: 다른 라이브러리가 numpy를 2.x로 올려 파이토치 1.9.0이 깨지는 것을 막는다.

실행이 끝나면 **Kernel → Restart**를 누르고, 이 셀 맨 앞에 `#`을 붙여 막은 뒤 [셀 1]부터 실행한다.

## [셀 1] 라이브러리 불러오기

```python
import torch
import torchtext
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import time
```

- `torchtext`: 텍스트 데이터셋과 전처리 도구다.
- `time`: 걸린 시간을 잰다.

## [셀 2] 필드 정의

```python
start=time.time()
TEXT = torchtext.legacy.data.Field(lower=True, fix_length=200, batch_first=False)
LABEL = torchtext.legacy.data.Field(sequential=False)
```

- `start=time.time()`: 시작 시각을 기록한다.
- `Field(lower=True, fix_length=200, batch_first=False)`: 리뷰 글을 소문자로 바꾸고 길이를 200 단어로 맞춘다.
- `Field(sequential=False)`: 레이블(pos/neg)은 순서가 없는 값이다.

## [셀 3] IMDB 내려받기

```python
from torchtext.legacy import datasets
train_data, test_data = datasets.IMDB.splits(TEXT, LABEL)
```

- `datasets.IMDB.splits(TEXT, LABEL)`: 훈련 25000개, 테스트 25000개를 내려받아 나눈다. 처음 실행은 몇 분 걸린다.

> 💡 **멈춘 것처럼 보여도 기다린다.** `downloading aclImdb_v1.tar.gz ... 100%` 분홍 막대(오류 아님)가 나온 뒤에도 압축을 풀고 리뷰 파일 5만 개를 읽느라 **5~10분** 동안 아무 출력 없이 `[*]`로 있다. 아래 셀들도 `[*]`로 줄을 서 있다. **Interrupt·Restart를 누르지 않는다**(처음부터 다시 읽는다). 이 셀 번호가 숫자로 바뀌면 끝난 것이다.

## [셀 4] 첫 번째 리뷰 보기

```python
print(vars(train_data.examples[0]))
```

- `vars(train_data.examples[0])`: 첫 리뷰의 단어 목록(`text`)과 레이블(`label`)을 사전으로 본다.

**▼ 출력값**
```
{'text': ['bromwell', 'high', 'is', 'a', 'cartoon', 'comedy.', 'it', 'ran', 'at', 'the', 'same', 'time', 'as', 'some', 'other', 'programs', 'about', 'school'...
```

## [셀 5] 전처리: 소문자, `<br` 제거, 구두점 제거

```python
import string

for example in train_data.examples:
    text = [x.lower() for x in vars(example)['text']] 
    text = [x.replace("<br","") for x in text] 
    text = [''.join(c for c in s if c not in string.punctuation) for s in text] 
    text = [s for s in text if s] 
    vars(example)['text'] = text
    
for example in test_data.examples:
    text = [x.lower() for x in vars(example)['text']]
    text = [x.replace("<br","") for x in text]
    text = [''.join(c for c in s if c not in string.punctuation) for s in text]
    text = [s for s in text if s]
    vars(example)['text'] = text
```

- `x.replace("<br","")`: HTML 줄바꿈 표시를 지운다.
- `c not in string.punctuation`: 구두점(`.`, `,` 등)을 뺀다.
- `[s for s in text if s]`: 빈 문자열을 뺀다.

## [셀 6] 훈련/검증 나누기

```python
import random
train_data, valid_data = train_data.split(random_state = random.seed(0), split_ratio=0.8)
```

- `split(..., split_ratio=0.8)`: 훈련 데이터를 8:2로 나눠 검증 데이터를 만든다.

## [셀 7] 개수 확인

```python
print(f'Number of training examples: {len(train_data)}')
print(f'Number of validation examples: {len(valid_data)}')
print(f'Number of testing examples: {len(test_data)}')
```

**▼ 출력값**
```
Number of training examples: 20000
Number of validation examples: 5000
Number of testing examples: 25000
```

## [셀 8] 단어 사전 만들기

```python
TEXT.build_vocab(train_data, max_size=10000, min_freq=10, vectors=None)
LABEL.build_vocab(train_data)

print(f"Unique tokens in TEXT vocabulary: {len(TEXT.vocab)}")
print(f"Unique tokens in LABEL vocabulary: {len(LABEL.vocab)}")
```

- `build_vocab(train_data, max_size=10000, min_freq=10)`: 10번 이상 나온 단어 중 상위 1만 개로 사전을 만든다. `<unk>`, `<pad>`가 더해져 10002개가 된다.
- `LABEL.build_vocab`: 레이블 사전(`<unk>`, `pos`, `neg`)을 만든다.

**▼ 출력값**
```
Unique tokens in TEXT vocabulary: 10002
Unique tokens in LABEL vocabulary: 3
```

## [셀 9] 레이블 번호 확인

```python
print(LABEL.vocab.stoi)
```

- `LABEL.vocab.stoi`: 레이블 → 번호. `pos`=1, `neg`=2다.

**▼ 출력값**
```
defaultdict(<bound method Vocab._default_unk_index of <torchtext.legacy.vocab.Vocab object at 0x0000025F87AFED60>>, {'<unk>': 0, 'pos': 1, 'neg': 2})
```

## [셀 10] 설정값과 반복자

```python
BATCH_SIZE = 64
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

embeding_dim = 100
hidden_size = 300

train_iterator, valid_iterator, test_iterator = torchtext.legacy.data.BucketIterator.splits(
    (train_data, valid_data, test_data), 
    batch_size = BATCH_SIZE,
    device = device)
```

- `embeding_dim = 100`, `hidden_size = 300`: 단어 벡터 크기, 은닉 상태 크기다.
- `BucketIterator.splits(...)`: 길이가 비슷한 문장끼리 64개씩 묶어 꺼낸다.

## [셀 11] RNNCell 인코더와 모델 정의

```python
class RNNCell_Encoder(nn.Module):
    def __init__(self, input_dim, hidden_size):
        super(RNNCell_Encoder, self).__init__()
        self.rnn = nn.RNNCell(input_dim, hidden_size)

    def forward(self, inputs):
        bz = inputs.shape[1]
        ht = torch.zeros((bz, hidden_size)).to(device)

        for word in inputs:
            ht = self.rnn(word, ht)
        return ht

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.em = nn.Embedding(len(TEXT.vocab.stoi), embeding_dim)
        self.rnn = RNNCell_Encoder(embeding_dim, hidden_size)
        self.fc1 = nn.Linear(hidden_size, 256)
        self.fc2 = nn.Linear(256, 3)

    def forward(self, x):
        x = self.em(x)
        x = self.rnn(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
```

- `nn.RNNCell(input_dim, hidden_size)`: 한 시점만 처리하는 RNN 셀이다.
- `ht = torch.zeros((bz, hidden_size))`: 은닉 상태를 0으로 시작한다.
- `for word in inputs: ht = self.rnn(word, ht)`: 단어를 하나씩 넣으며 은닉 상태를 갱신한다. 마지막 `ht`가 문장 전체 요약이다.
- `nn.Embedding(len(TEXT.vocab.stoi), embeding_dim)`: 단어 번호를 100차원 벡터로 바꾼다.
- `fc1`, `fc2`: 300 → 256 → 3(레이블 개수)으로 분류한다.

## [셀 12] 모델, 손실 함수, 옵티마이저

```python
model = Net()
model.to(device)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
```

- `nn.CrossEntropyLoss()`: 다중 분류 손실 함수다.
- `Adam(..., lr=0.0001)`: 학습률 0.0001.

## [셀 13] 훈련 함수 정의

```python
def training(epoch, model, trainloader, validloader):
    correct = 0
    total = 0
    running_loss = 0

    model.train()
    for b in trainloader:
        x, y = b.text, b.label
        x, y = x.to(device), y.to(device)
        y_pred = model(x)
        loss = loss_fn(y_pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            y_pred = torch.argmax(y_pred, dim=1)
            correct += (y_pred == y).sum().item()
            total += y.size(0)
            running_loss += loss.item()
    epoch_loss = running_loss / len(trainloader.dataset)
    epoch_acc = correct / total

    valid_correct = 0
    valid_total = 0
    valid_running_loss = 0

    model.eval()
    with torch.no_grad():
        for b in validloader:
            x, y = b.text, b.label
            x, y = x.to(device), y.to(device)
            y_pred = model(x)
            loss = loss_fn(y_pred, y)
            y_pred = torch.argmax(y_pred, dim=1)
            valid_correct += (y_pred == y).sum().item()
            valid_total += y.size(0)
            valid_running_loss += loss.item()

    epoch_valid_loss = valid_running_loss / len(validloader.dataset)
    epoch_valid_acc = valid_correct / valid_total

    print('epoch: ', epoch,
          'loss： ', round(epoch_loss, 3),
          'accuracy:', round(epoch_acc, 3),
          'valid_loss： ', round(epoch_valid_loss, 3),
          'valid_accuracy:', round(epoch_valid_acc, 3)
          )
    return epoch_loss, epoch_acc, epoch_valid_loss, epoch_valid_acc
```

- `x, y = b.text, b.label`: 배치에서 리뷰(단어 번호)와 레이블을 꺼낸다.
- `torch.argmax(y_pred, dim=1)`: 점수가 가장 큰 레이블을 예측으로 쓴다.
- 앞 절반은 훈련(가중치 갱신), 뒤 절반(`model.eval()`)은 검증 데이터로 손실·정확도만 잰다.

## [셀 14] 훈련 실행

```python
epochs = 1  # ⏱ 변경 (책: epochs = 5)
train_loss = []
train_acc = []
valid_loss = []
valid_acc = []

for epoch in range(epochs):
    epoch_loss, epoch_acc, epoch_valid_loss, epoch_valid_acc = training(epoch,
                                                                 model,                                                                 train_iterator,                                                                 valid_iterator)
    train_loss.append(epoch_loss)
    train_acc.append(epoch_acc)
    valid_loss.append(epoch_valid_loss)
    valid_acc.append(epoch_valid_acc)

end = time.time()
print(end-start)
```

- `epochs = 5`: 5번 반복한다. 마지막에 처음부터 걸린 초를 출력한다.

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: `epochs = 5` → `epochs = 1`로 바꿔 두었다. CPU에서 5회는 거의 1시간 걸린다(공식 노트북 3315초). 1회로 줄이면 IMDB 내려받기 포함 약 4분(이 PC에서 측정). 정확도·손실·그래프는 책과 달라지지만 실습 확인에는 문제없다.

**▼ 출력값**
```
epoch:  0 loss：  0.011 accuracy: 0.498 valid_loss：  0.011 valid_accuracy: 0.508
epoch:  1 loss：  0.011 accuracy: 0.502 valid_loss：  0.011 valid_accuracy: 0.496
epoch:  2 loss：  0.011 accuracy: 0.514 valid_loss：  0.011 valid_accuracy: 0.497
epoch:  3 loss：  0.011 accuracy: 0.515 valid_loss：  0.011 valid_accuracy: 0.495
epoch:  4 loss：  0.011 accuracy: 0.524 valid_loss：  0.011 valid_accuracy: 0.515
3079.2938101291656
```

## [셀 15] 테스트 평가 함수

```python
def evaluate(epoch, model, testloader):    
    test_correct = 0
    test_total = 0
    test_running_loss = 0
    
    model.eval()
    with torch.no_grad():
        for b in testloader:
            x, y = b.text, b.label
            x, y = x.to(device), y.to(device)
            y_pred = model(x)
            loss = loss_fn(y_pred, y)
            y_pred = torch.argmax(y_pred, dim=1)
            test_correct += (y_pred == y).sum().item()
            test_total += y.size(0)
            test_running_loss += loss.item()

    epoch_test_loss = test_running_loss / len(testloader.dataset)
    epoch_test_acc = test_correct / test_total

    print('epoch: ', epoch,
          'test_loss： ', round(epoch_test_loss, 3),
          'test_accuracy:', round(epoch_test_acc, 3)
          )
    return epoch_test_loss, epoch_test_acc
```

- `evaluate(...)`: 테스트 데이터로 손실과 정확도를 잰다. 가중치는 바꾸지 않는다.

## [셀 16] 테스트 실행

```python
epochs = 1  # ⏱ 변경 (책: epochs = 5)
test_loss = []
test_acc = []

for epoch in range(epochs):
    epoch_test_loss, epoch_test_acc = evaluate(epoch,
                                               model,
                                               test_iterator)
    test_loss.append(epoch_test_loss)
    test_acc.append(epoch_test_acc)

end = time.time()
print(end-start)
```

- 같은 모델을 5번 평가하므로 결과가 5번 똑같이 나온다.

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: `epochs = 5` → `epochs = 1`로 바꿔 두었다. 같은 평가를 반복할 뿐이라 1번이면 충분하다. 정확도·손실·그래프는 책과 달라지지만 실습 확인에는 문제없다.

**▼ 출력값**
```
epoch:  0 test_loss：  0.011 test_accuracy: 0.504
epoch:  1 test_loss：  0.011 test_accuracy: 0.504
epoch:  2 test_loss：  0.011 test_accuracy: 0.504
epoch:  3 test_loss：  0.011 test_accuracy: 0.504
epoch:  4 test_loss：  0.011 test_accuracy: 0.504
3315.3576958179474
```

---
다음: [03-rnn.md](03-rnn.md)
