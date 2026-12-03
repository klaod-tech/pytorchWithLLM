# 06. BERT (영화 리뷰 감성 분류) (교재 10-2-2)

> 출처: 출판사 공식 예제 `chap10/python_10장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#10.2.1 Bert`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 약 19분 (1163초) — `⏱ 빨리 돌리기` 적용, 데이터·가중치 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter10
if not exist 10_06_bert.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 10_06_bert.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter10\10_06_bert.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter10` → `10_06_bert.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter10` 폴더를 먼저 만든다.

## 핵심 개념

- **BERT**: 트랜스포머 인코더를 쌓아 대량의 글로 미리 학습한 모델. 내 데이터로 조금 더 학습(미세 조정)해 분류 등에 쓴다.
- 이 절: `pytorch_transformers` 라이브러리의 `BertForSequenceClassification`으로 네이버 영화 리뷰(긍정 1 / 부정 0)를 분류한다.
- 책은 **영어용** `bert-base-uncased`를 한국어 리뷰에 쓴다. 그래서 정확도가 50% 근처다(책 결과도 같음).

## 준비

창 ②에서 (`chapter10` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter10
curl -L -o training.txt https://github.com/gilbutITbook/080289/raw/main/chap10/data/training.txt
curl -L -o validing.txt https://github.com/gilbutITbook/080289/raw/main/chap10/data/validing.txt
curl -L -o testing.txt https://github.com/gilbutITbook/080289/raw/main/chap10/data/testing.txt
cd ..
```
- 탭으로 나뉜 `id, document, label` 파일이다(약 2만 줄씩).

| 셀 | 책 경로 | 이 문서 코드 (이미 바꿈) |
|---|---|---|
| [셀 2] | `'../chap10/data/training.txt'` 등 3곳 | `'training.txt'` 등 |
| [셀 8] | `'../chap10/data/model.pt'`, `'../chap10/data/metrics.pt'` (3곳) | `'model.pt'`, `'metrics.pt'` |
| [셀 10] | `'../chap10/data/metrics.pt'` | `'metrics.pt'` |
| [셀 12] | `'../chap10/data/model.pt'` | `'model.pt'` |

- [셀 6]에서 BERT 가중치(약 440MB)를 자동으로 내려받는다.
- 추가 설치: `pytorch-transformers`(아래 [셀 0]).

---

## [셀 0] 추가 설치 (책에 없음)

```python
%pip install "numpy<2" pytorch-transformers
```

> 이 셀은 **주피터 노트북 셀에 입력한다**(Anaconda Prompt가 아님). 창 ②에서 하고 싶으면 `conda activate 가상환경이름` → `pip install "numpy<2" pytorch-transformers` (앞의 `%`를 뺀다). 결과는 같다.

- `%pip install ...`: 책이 쓰는 옛 BERT 라이브러리 `pytorch_transformers`를 설치한다(지금의 `transformers` 이전 이름).
- `"numpy<2"`: 다른 라이브러리가 numpy를 2.x로 올려 파이토치 1.9.0이 깨지는 것을 막는다.

실행이 끝나면 **Kernel → Restart**를 누르고, 이 셀 맨 앞에 `#`을 붙여 막은 뒤 [셀 1]부터 실행한다.

## [셀 1] 라이브러리 불러오기

```python
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from pytorch_transformers import BertTokenizer, BertForSequenceClassification
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

- `BertTokenizer`: BERT용 토큰화 도구.
- `BertForSequenceClassification`: BERT 위에 분류층을 붙인 모델.

## [셀 2] 데이터 불러오기

```python
train_df = pd.read_csv('training.txt', sep='\t')  # ★ 변경 (책: '../chap10/data/training.txt')
valid_df = pd.read_csv('validing.txt', sep='\t')  # ★ 변경 (책: '../chap10/data/validing.txt')
test_df = pd.read_csv('testing.txt', sep='\t')  # ★ 변경 (책: '../chap10/data/testing.txt')
```

- `sep='\t'`: 탭으로 나뉜 파일.

## [셀 3] 10%만 쓰기

```python
train_df = train_df.sample(frac=0.01, random_state=500)  # ⏱ 변경 (책: frac=0.1)
valid_df = valid_df.sample(frac=0.01, random_state=500)  # ⏱ 변경 (책: frac=0.1)
test_df = test_df.sample(frac=0.01, random_state=500)  # ⏱ 변경 (책: frac=0.1)
```

- `sample(frac=0.1, random_state=500)`: 각 데이터의 10%만 무작위로 뽑는다(정해진 방식).

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: `frac=0.1` → `frac=0.01` (3줄 모두)로 바꿔 두었다. CPU에서 BERT 학습은 매우 느리다. 1%면 훈련 약 200개. 정확도·손실·그래프는 책과 달라지지만 실습 확인에는 문제없다.

## [셀 4] 데이터셋 클래스

```python
class Datasets(Dataset):
    def __init__(self, df):
        self.df = df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        text = self.df.iloc[idx, 1]
        label = self.df.iloc[idx, 2]
        return text, label
```

- `iloc[idx, 1]`: 리뷰 글, `iloc[idx, 2]`: 레이블.

## [셀 5] 데이터로더

```python
train_dataset = Datasets(train_df)
train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0)

valid_dataset = Datasets(valid_df)
valid_loader = DataLoader(valid_dataset, batch_size=2, shuffle=True, num_workers=0)

test_dataset = Datasets(test_df)
test_loader = DataLoader(test_dataset, batch_size=2, shuffle=True, num_workers=0)
```

- 2개씩 꺼낸다(BERT가 무거워서 작게).

## [셀 6] 토크나이저와 BERT 모델 불러오기

```python
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForSequenceClassification.from_pretrained('bert-base-uncased')
model.to(device)
```

- `from_pretrained('bert-base-uncased')`: 사전 학습된 영어 BERT를 내려받아 불러온다(약 440MB).

**▼ 출력값**
```
BertForSequenceClassification(
  (bert): BertModel(
    (embeddings): BertEmbeddings(
      (word_embeddings): Embedding(30522, 768, padding_idx=0)
...
)
```

## [셀 7] 저장·불러오기 함수

```python
def save_checkpoint(save_path, model, valid_loss):
    if save_path == None:
        return    
    state_dict = {'model_state_dict': model.state_dict(),
                  'valid_loss': valid_loss}
    
    torch.save(state_dict, save_path)
    print(f'Model saved to ==> {save_path}')

def load_checkpoint(load_path, model):    
    if load_path==None:
        return    
    state_dict = torch.load(load_path, map_location=device)
    print(f'Model loaded from <== {load_path}')
    
    model.load_state_dict(state_dict['model_state_dict'])
    return state_dict['valid_loss']

def save_metrics(save_path, train_loss_list, valid_loss_list, global_steps_list):
    if save_path == None:
        return    
    state_dict = {'train_loss_list': train_loss_list,
                  'valid_loss_list': valid_loss_list,
                  'global_steps_list': global_steps_list}    
    torch.save(state_dict, save_path)
    print(f'Model saved to ==> {save_path}')

def load_metrics(load_path):
    if load_path==None:
        return    
    state_dict = torch.load(load_path, map_location=device)
    print(f'Model loaded from <== {load_path}')    
    return state_dict['train_loss_list'], state_dict['valid_loss_list'], state_dict['global_steps_list']
```

- `save_checkpoint` / `load_checkpoint`: 모델 가중치와 검증 손실을 저장하고 불러온다.
- `save_metrics` / `load_metrics`: 손실 기록을 저장하고 불러온다.

## [셀 8] 학습 함수

```python
def train(model,
          optimizer,
          criterion = nn.BCELoss(),
          num_epochs = 5,
          eval_every = len(train_loader) // 2,
          best_valid_loss = float("Inf")):
    
    total_correct = 0.0
    total_len = 0.0
    running_loss = 0.0
    valid_running_loss = 0.0
    global_step = 0
    train_loss_list = []
    valid_loss_list = []
    global_steps_list = []

    model.train()
    for epoch in range(num_epochs):
        for text, label in train_loader:
            optimizer.zero_grad()        
            encoded_list = [tokenizer.encode(t, add_special_tokens=True) for t in text]
            padded_list =  [e + [0] * (512-len(e)) for e in encoded_list]
        
            sample = torch.tensor(padded_list)
            sample, label = sample.to(device), label.to(device)
            labels = torch.tensor(label)
            outputs = model(sample, labels=labels)
            loss, logits = outputs

            pred = torch.argmax(F.softmax(logits), dim=1)
            correct = pred.eq(labels)
            total_correct += correct.sum().item()
            total_len += len(labels)
            running_loss += loss.item()
            loss.backward()
            optimizer.step()        
            global_step += 1

            if global_step % eval_every == 0:
                model.eval()
                with torch.no_grad():                    
                    for text, label in valid_loader:
                        encoded_list = [tokenizer.encode(t, add_special_tokens=True) for t in text]
                        padded_list =  [e + [0] * (512-len(e)) for e in encoded_list]        
                        sample = torch.tensor(padded_list)
                        sample, label = sample.to(device), label.to(device)
                        labels = torch.tensor(label)
                        outputs = model(sample, labels=labels)
                        loss, logits = outputs                        
                        valid_running_loss += loss.item()

                average_train_loss = running_loss / eval_every
                average_valid_loss = valid_running_loss / len(valid_loader)
                train_loss_list.append(average_train_loss)
                valid_loss_list.append(average_valid_loss)
                global_steps_list.append(global_step)

                running_loss = 0.0                
                valid_running_loss = 0.0
                model.train()

                print('Epoch [{}/{}], Step [{}/{}], Train Loss: {:.4f}, Valid Loss: {:.4f}'
                      .format(epoch+1, num_epochs, global_step, num_epochs*len(train_loader),
                              average_train_loss, average_valid_loss))
                
                if best_valid_loss > average_valid_loss:
                    best_valid_loss = average_valid_loss
                    save_checkpoint('model.pt', model, best_valid_loss)  # ★ 변경 (책: '../chap10/data/model.pt')
                    save_metrics('metrics.pt', train_loss_list, valid_loss_list, global_steps_list)  # ★ 변경 (책: '../chap10/data/metrics.pt')
    
    save_metrics('metrics.pt', train_loss_list, valid_loss_list, global_steps_list)  # ★ 변경 (책: '../chap10/data/metrics.pt')
    print('훈련 종료!')
```

- `tokenizer.encode(t, add_special_tokens=True)`: 글을 BERT 토큰 번호로 바꾸고 `[CLS]`, `[SEP]`을 붙인다.
- `e + [0] * (512-len(e))`: 길이 512가 될 때까지 0으로 채운다.
- `model(sample, labels=labels)`: 손실과 점수(logits)를 함께 돌려준다.
- `eval_every`(에포크의 절반)마다 검증 손실을 재고, 가장 좋으면 모델을 저장한다.

## [셀 9] 학습 실행

```python
optimizer = optim.Adam(model.parameters(), lr=2e-5)
train(model=model, optimizer=optimizer, num_epochs=1)  # ⏱ 변경 (책: train(model=model, optimizer=optimizer))
```

- `Adam(..., lr=2e-5)`: BERT 미세 조정에 흔히 쓰는 작은 학습률.
- 기본 `num_epochs = 5`.

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: `train(model=model, optimizer=optimizer)` → `train(model=model, optimizer=optimizer, num_epochs=1)`로 바꿔 두었다. [셀 3]의 1%와 함께 쓰면 수 분~십여 분 걸린다. 정확도·손실·그래프는 책과 달라지지만 실습 확인에는 문제없다.

**▼ 출력값**
```
Epoch [1/5], Step [510/5100], Train Loss: 0.7124, Valid Loss: 0.6968
Model saved to ==> e:/torch/chap10/data/model.pt
Model saved to ==> e:/torch/chap10/data/metrics.pt
Epoch [1/5], Step [1020/5100], Train Loss: 0.7127, Valid Loss: 0.6970
Epoch [2/5], Step [1530/5100], Train Loss: 0.7067, Valid Loss: 0.6943
Model saved to ==> e:/torch/chap10/data/model.pt
...
훈련 종료!
```

## [셀 10] 손실 그래프

```python
train_loss_list, valid_loss_list, global_steps_list = load_metrics('metrics.pt')  # ★ 변경 (책: '../chap10/data/metrics.pt')
plt.plot(global_steps_list, train_loss_list, label='Train')
plt.plot(global_steps_list, valid_loss_list, label='Valid')
plt.xlabel('Global Steps')
plt.ylabel('Loss')
plt.legend()
plt.show()
```

**▼ 출력값**
```
Model loaded from <== e:/torch/chap10/data/metrics.pt
```

훈련·검증 손실 그래프가 나온다.

## [셀 11] 평가 함수

```python
def evaluate(model, test_loader):
    y_pred = []
    y_true = []

    model.eval()
    with torch.no_grad():
        for text, label in test_loader:
            encoded_list = [tokenizer.encode(t, add_special_tokens=True) for t in text]
            padded_list =  [e + [0] * (512-len(e)) for e in encoded_list]
        
            sample = torch.tensor(padded_list)
            sample, label = sample.to(device), label.to(device)
            labels = torch.tensor(label)
            output = model(sample, labels=labels)
            
            _, output = output
            y_pred.extend(torch.argmax(output, 1).tolist())
            y_true.extend(labels.tolist())
                    
    print('Classification 결과:')
    print(classification_report(y_true, y_pred, labels=[1,0], digits=4))
    
    cm = confusion_matrix(y_true, y_pred, labels=[1,0])
    ax= plt.subplot()
    sns.heatmap(cm, annot=True, ax = ax, cmap='Blues', fmt="d")
    
    ax.set_title('Confusion Matrix')
    ax.set_xlabel('Predicted Labels')
    ax.set_ylabel('True Labels')
    ax.xaxis.set_ticklabels(['0', '1'])
    ax.yaxis.set_ticklabels(['0', '1'])
```

- `classification_report`: 클래스별 정밀도·재현율·F1.
- `confusion_matrix` → `sns.heatmap`: 혼동 행렬 그림.

## [셀 12] 가장 좋은 모델로 평가

```python
best_model = model.to(device)
load_checkpoint('model.pt', best_model)  # ★ 변경 (책: '../chap10/data/model.pt')
evaluate(best_model, test_loader)
```

- 저장한 `model.pt`를 불러와 테스트 데이터로 평가한다.

**▼ 출력값**
```
Model loaded from <== e:/torch/chap10/data/model.pt
Classification 결과:
              precision    recall  f1-score   support

           1     0.5091    1.0000    0.6747       558
           0     0.0000    0.0000    0.0000       538

    accuracy                         0.5091      1096
   macro avg     0.2546    0.5000    0.3374      1096
weighted avg     0.2592    0.5091    0.3435      1096
```

실행하면 그래프(그림)가 나온다.

---
다음: [07-korean-bert.md](07-korean-bert.md)
