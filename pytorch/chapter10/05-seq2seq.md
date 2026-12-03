# 05. seq2seq와 어텐션 (영어 → 프랑스어 번역) (교재 10-2-1)

> 출처: 출판사 공식 예제 `chap10/python_10장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#10.2.1 Seq2seq`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 약 1시간 14분 (4434초) — `⏱ 빨리 돌리기` 적용, 데이터·가중치 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter10
if not exist 10_05_seq2seq.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 10_05_seq2seq.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter10\10_05_seq2seq.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter10` → `10_05_seq2seq.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter10` 폴더를 먼저 만든다.

## 핵심 개념

- **seq2seq**: **인코더**가 입력 문장을 읽어 은닉 상태(문맥 벡터)로 압축하고, **디코더**가 그것으로 출력 문장을 한 단어씩 만든다.
- **티처 포싱**: 학습할 때 디코더에 자기 예측 대신 **정답 단어**를 일정 확률(0.5)로 넣어 학습을 돕는다.
- **어텐션**: 디코더가 단어를 만들 때마다 인코더의 어느 단어를 볼지 가중치를 둔다.

## 준비

창 ②에서 (`chapter10` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter10
curl -L -o eng-fra.txt https://github.com/gilbutITbook/080289/raw/main/chap10/data/eng-fra.txt
cd ..
```
- 영어-프랑스어 문장 쌍(약 9.5MB).

| 셀 | 책 경로 | 이 문서 코드 (이미 바꿈) |
|---|---|---|
| [셀 3] | `'../chap10/data/%s-%s.txt'` | `'%s-%s.txt'` |
| [셀 9] | `'../chap10/data/mytraining.pt'` | `'mytraining.pt'` |

- 추가 설치 없음.

---

## [셀 1] 라이브러리 불러오기

```python
from __future__ import unicode_literals, print_function, division
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

import numpy as np
import pandas as pd

import os
import re
import random
import time  # ★ 추가 (책에 없음: 새 노트북에서 필요)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

- `from __future__ import ...`: 파이썬 2 호환용 줄이다. 파이썬 3에서는 아무 일도 하지 않는다.

## [셀 2] 단어 사전 클래스

```python
SOS_token = 0
EOS_token = 1
MAX_LENGTH = 20

class Lang:
    def __init__(self):
        self.word2index = {}
        self.word2count = {}
        self.index2word = {0: "SOS", 1: "EOS"}
        self.n_words = 2  

    def addSentence(self, sentence):
        for word in sentence.split(' '):
            self.addWord(word)

    def addWord(self, word):
        if word not in self.word2index:
            self.word2index[word] = self.n_words
            self.word2count[word] = 1
            self.index2word[self.n_words] = word
            self.n_words += 1
        else:
            self.word2count[word] += 1
```

- `SOS_token = 0`, `EOS_token = 1`: 문장 시작·끝 표시.
- `MAX_LENGTH = 20`: 20단어 미만 문장만 쓴다.
- `Lang`: 단어 → 번호(`word2index`), 번호 → 단어(`index2word`), 단어 개수를 관리한다.

## [셀 3] 데이터 읽고 정리하기

```python
def normalizeString(df, lang):
    sentence = df[lang].str.lower()
    sentence = sentence.str.replace('[^A-Za-z\s]+', '')
    sentence = sentence.str.normalize('NFD')
    sentence = sentence.str.encode('ascii', errors='ignore').str.decode('utf-8')
    return sentence

def read_sentence(df, lang1, lang2):
    sentence1 = normalizeString(df, lang1)
    sentence2 = normalizeString(df, lang2)
    return sentence1, sentence2

def read_file(loc, lang1, lang2):
    df = pd.read_csv(loc, delimiter='\t', header=None, names=[lang1, lang2])
    return df

def process_data(lang1,lang2):
    df = read_file('%s-%s.txt' % (lang1, lang2), lang1, lang2)  # ★ 변경 (책: '../chap10/data/%s-%s.txt')
    sentence1, sentence2 = read_sentence(df, lang1, lang2)

    input_lang = Lang()
    output_lang = Lang()
    pairs = []
    for i in range(len(df)):
        if len(sentence1[i].split(' ')) < MAX_LENGTH and len(sentence2[i].split(' ')) < MAX_LENGTH:
            full = [sentence1[i], sentence2[i]]
            input_lang.addSentence(sentence1[i])
            output_lang.addSentence(sentence2[i])
            pairs.append(full)

    return input_lang, output_lang, pairs
```

- `normalizeString`: 소문자로 바꾸고, 알파벳·공백 외 문자를 지우고, 악센트를 없앤다.
- `read_file`: 탭으로 나뉜 파일을 `[영어, 프랑스어]` 두 열로 읽는다.
- `process_data`: 20단어 미만 문장 쌍만 골라 사전에 단어를 넣는다.

## [셀 4] 문장 → 텐서

```python
def indexesFromSentence(lang, sentence):
    return [lang.word2index[word] for word in sentence.split(' ')]

def tensorFromSentence(lang, sentence):
    indexes = indexesFromSentence(lang, sentence)
    indexes.append(EOS_token)
    return torch.tensor(indexes, dtype=torch.long, device=device).view(-1, 1)

def tensorsFromPair(input_lang, output_lang, pair):
    input_tensor = tensorFromSentence(input_lang, pair[0])
    target_tensor = tensorFromSentence(output_lang, pair[1])
    return (input_tensor, target_tensor)
```

- 단어를 번호로 바꾸고 끝에 `EOS`를 붙여 (단어 수, 1) 텐서로 만든다.

## [셀 5] 인코더

```python
class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, embbed_dim, num_layers):
        super(Encoder, self).__init__()       
        self.input_dim = input_dim
        self.embbed_dim = embbed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.embedding = nn.Embedding(input_dim, self.embbed_dim)
        self.gru = nn.GRU(self.embbed_dim, self.hidden_dim, num_layers=self.num_layers)
              
    def forward(self, src):      
        embedded = self.embedding(src).view(1,1,-1)
        outputs, hidden = self.gru(embedded)
        return outputs, hidden
```

- `nn.Embedding` → `nn.GRU`. 단어 하나씩 받아 은닉 상태를 돌려준다.

## [셀 6] 디코더

```python
class Decoder(nn.Module):
    def __init__(self, output_dim, hidden_dim, embbed_dim, num_layers):
        super(Decoder, self).__init__()

        self.embbed_dim = embbed_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(output_dim, self.embbed_dim)
        self.gru = nn.GRU(self.embbed_dim, self.hidden_dim, num_layers=self.num_layers)
        self.out = nn.Linear(self.hidden_dim, output_dim)
        self.softmax = nn.LogSoftmax(dim=1)
      
    def forward(self, input, hidden):
        input = input.view(1, -1)
        embedded = F.relu(self.embedding(input))
        output, hidden = self.gru(embedded, hidden)       
        prediction = self.softmax(self.out(output[0]))      
        return prediction, hidden
```

- `nn.Embedding` → ReLU → `nn.GRU` → `nn.Linear`(출력 단어 수) → `LogSoftmax`.

## [셀 7] seq2seq 모델

```python
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device, MAX_LENGTH=MAX_LENGTH):
        super().__init__()
      
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
     
    def forward(self, input_lang, output_lang, teacher_forcing_ratio=0.5):

        input_length = input_lang.size(0)
        batch_size = output_lang.shape[1] 
        target_length = output_lang.shape[0]
        vocab_size = self.decoder.output_dim      
        outputs = torch.zeros(target_length, batch_size, vocab_size).to(self.device)

        for i in range(input_length):
            encoder_output, encoder_hidden = self.encoder(input_lang[i])

        decoder_hidden = encoder_hidden.to(device)  
        decoder_input = torch.tensor([SOS_token], device=device)  

        for t in range(target_length):   
            decoder_output, decoder_hidden = self.decoder(decoder_input, decoder_hidden)
            outputs[t] = decoder_output
            teacher_force = random.random() < teacher_forcing_ratio
            topv, topi = decoder_output.topk(1)
            input = (output_lang[t] if teacher_force else topi)
            if(teacher_force == False and input.item() == EOS_token):
                break
        return outputs
```

- 입력 문장을 인코더에 단어 하나씩 넣고, 마지막 은닉 상태를 디코더에 넘긴다.
- 디코더는 `SOS`부터 시작해 단어를 하나씩 만든다. 티처 포싱이면 정답 단어를, 아니면 자기 예측(`topi`)을 다음 입력으로 쓴다.
- 예측이 `EOS`면 멈춘다.

## [셀 8] 한 문장 학습 함수

```python
teacher_forcing_ratio = 0.5

def Model(model, input_tensor, target_tensor, model_optimizer, criterion):
    model_optimizer.zero_grad()
    input_length = input_tensor.size(0)
    loss = 0
    epoch_loss = 0
    output = model(input_tensor, target_tensor)
    num_iter = output.size(0)

    for ot in range(num_iter):
        loss += criterion(output[ot], target_tensor[ot])

    loss.backward()
    model_optimizer.step()
    epoch_loss = loss.item() / num_iter
    return epoch_loss
```

- 단어마다 손실을 더해 `backward` → `step`.
- 평균 손실(`loss / num_iter`)을 돌려준다.

## [셀 9] 전체 학습 함수

```python
def trainModel(model, input_lang, output_lang, pairs, num_iteration=20000):
    model.train()
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.NLLLoss()
    total_loss_iterations = 0

    training_pairs = [tensorsFromPair(input_lang, output_lang, random.choice(pairs))
                      for i in range(num_iteration)]
  
    for iter in range(1, num_iteration+1):
        training_pair = training_pairs[iter - 1]
        input_tensor = training_pair[0]
        target_tensor = training_pair[1]
        loss = Model(model, input_tensor, target_tensor, optimizer, criterion)
        total_loss_iterations += loss

        if iter % 5000 == 0:
            average_loss= total_loss_iterations / 5000
            total_loss_iterations = 0
            print('%d %.4f' % (iter, average_loss))
          
    torch.save(model.state_dict(), 'mytraining.pt')  # ★ 변경 (책: '../chap10/data/mytraining.pt')
    return model
```

- `random.choice(pairs)`로 문장 쌍을 `num_iteration`개 뽑아 하나씩 학습한다.
- `NLLLoss()`: `LogSoftmax` 출력에 맞는 손실 함수.
- 5000번마다 평균 손실을 출력하고, 끝나면 모델을 저장한다.

## [셀 10] 평가 함수

```python
def evaluate(model, input_lang, output_lang, sentences, max_length=MAX_LENGTH):
    with torch.no_grad():
        input_tensor = tensorFromSentence(input_lang, sentences[0])
        output_tensor = tensorFromSentence(output_lang, sentences[1])  
        decoded_words = []  
        output = model(input_tensor, output_tensor)
  
        for ot in range(output.size(0)):
            topv, topi = output[ot].topk(1)

            if topi[0].item() == EOS_token:
                decoded_words.append('<EOS>')
                break
            else:
                decoded_words.append(output_lang.index2word[topi[0].item()])
    return decoded_words

def evaluateRandomly(model, input_lang, output_lang, pairs, n=10):
    for i in range(n):
        pair = random.choice(pairs)
        print('input {}'.format(pair[0]))
        print('output {}'.format(pair[1]))
        output_words = evaluate(model, input_lang, output_lang, pair)
        output_sentence = ' '.join(output_words)
        print('predicted {}'.format(output_sentence))
```

- `evaluate`: 문장 하나를 번역해 단어 목록을 만든다.
- `evaluateRandomly`: 무작위 문장 10개의 입력·정답·예측을 출력한다.

## [셀 11] 데이터 준비, 모델 생성, 학습

```python
lang1 = 'eng'
lang2 = 'fra'
input_lang, output_lang, pairs = process_data(lang1, lang2)

randomize = random.choice(pairs)
print('random sentence {}'.format(randomize))

input_size = input_lang.n_words
output_size = output_lang.n_words
print('Input : {} Output : {}'.format(input_size, output_size))

embed_size = 256
hidden_size = 512
num_layers = 1
num_iteration = 5000  # ⏱ 변경 (책: num_iteration = 75000)

encoder = Encoder(input_size, hidden_size, embed_size, num_layers)
decoder = Decoder(output_size, hidden_size, embed_size, num_layers)

model = Seq2Seq(encoder, decoder, device).to(device)
 
print(encoder)
print(decoder)

model = trainModel(model, input_lang, output_lang, pairs, num_iteration)
```

- 단어 사전 크기: 영어 13366, 프랑스어 25937.
- 임베딩 256, 은닉 512, 층 1.
- `num_iteration = 75000`: 문장 7만 5천 개로 학습한다.

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: `num_iteration = 75000` → `num_iteration = 5000`로 바꿔 두었다. CPU에서 7만 5천 번은 몇 시간 걸린다. 5000이면 손실이 한 번 출력된다. 정확도·손실·그래프는 책과 달라지지만 실습 확인에는 문제없다.

**▼ 출력값**
```
random sentence ['how could i forget', 'comment pourraisje oublier ']
Input : 13366 Output : 25937
Encoder(
  (embedding): Embedding(13366, 256)
  (gru): GRU(256, 512)
)
Decoder(
  (embedding): Embedding(25937, 256)
  (gru): GRU(256, 512)
  (out): Linear(in_features=512, out_features=25937, bias=True)
  (softmax): LogSoftmax(dim=1)
)
5000 4.8727
10000 4.6251
15000 4.5742
20000 4.5565
...
75000 4.4197
```

## [셀 12] 무작위 문장 번역해 보기

```python
evaluateRandomly(model, input_lang, output_lang, pairs)
```

- 학습이 부족해 대부분 비슷한 문장(`je ne pas`)만 나온다. 책 결과도 같다.

**▼ 출력값**
```
input what would we do instead
output que ferionsnous  la place 
predicted je ne pas  <EOS>
input he is eight
output il a huit ans
predicted je ne pas  <EOS>
input what time is your plane due to take off
...
predicted je ne pas  <EOS>
```

## [셀 13] 어텐션 디코더

```python
class AttnDecoderRNN(nn.Module):
    def __init__(self, hidden_size, output_size, dropout_p=0.1, max_length=MAX_LENGTH):
        super(AttnDecoderRNN, self).__init__()
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.dropout_p = dropout_p
        self.max_length = max_length

        self.embedding = nn.Embedding(self.output_size, self.hidden_size)
        self.attn = nn.Linear(self.hidden_size * 2, self.max_length)
        self.attn_combine = nn.Linear(self.hidden_size * 2, self.hidden_size)
        self.dropout = nn.Dropout(self.dropout_p)
        self.gru = nn.GRU(self.hidden_size, self.hidden_size)
        self.out = nn.Linear(self.hidden_size, self.output_size)

    def forward(self, input, hidden, encoder_outputs):
        embedded = self.embedding(input).view(1, 1, -1)
        embedded = self.dropout(embedded)

        attn_weights = F.softmax(
            self.attn(torch.cat((embedded[0], hidden[0]), 1)), dim=1)
        attn_applied = torch.bmm(attn_weights.unsqueeze(0),
                                 encoder_outputs.unsqueeze(0))

        output = torch.cat((embedded[0], attn_applied[0]), 1)
        output = self.attn_combine(output).unsqueeze(0)

        output = F.relu(output)
        output, hidden = self.gru(output, hidden)

        output = F.log_softmax(self.out(output[0]), dim=1)
        return output, hidden, attn_weights
```

- `self.attn`: 현재 단어 임베딩과 은닉 상태를 이어 붙여 `max_length`(20)개 가중치를 만든다.
- `torch.bmm(attn_weights, encoder_outputs)`: 가중치로 인코더 출력을 섞는다(어디를 볼지).
- `attn_combine` → ReLU → GRU → 출력층.

## [셀 14] 어텐션 학습 함수

```python
def trainIters(encoder, decoder, n_iters, print_every=1000, plot_every=100, learning_rate=0.01):
    start = time.time()
    plot_losses = []
    print_loss_total = 0  
    plot_loss_total = 0  

    encoder_optimizer = optim.SGD(encoder.parameters(), lr=learning_rate)
    decoder_optimizer = optim.SGD(decoder.parameters(), lr=learning_rate)
    training_pairs = [tensorsFromPair(input_lang, output_lang, random.choice(pairs))
                      for i in range(n_iters)]
    criterion = nn.NLLLoss()

    for iter in range(1, n_iters + 1):
        training_pair = training_pairs[iter - 1]
        input_tensor = training_pair[0]
        target_tensor = training_pair[1]
        loss = Model(model, input_tensor, target_tensor, decoder_optimizer, criterion)
        print_loss_total += loss
        plot_loss_total += loss

        if iter % 5000 == 0:
            print_loss_avg = print_loss_total / 5000
            print_loss_total = 0
            print('%d,  %.4f' % (iter, print_loss_avg))
```

- `start = time.time()`: `time`을 불러오지 않아 오류가 날 수 있다(아래 오류 대처).
- 책 코드는 `Model(model, ...)`로 **[셀 11]의 seq2seq 모델**을 다시 학습한다. 어텐션 디코더는 실제로 쓰이지 않는다(책 코드 그대로).

## [셀 15] 어텐션 모델 생성과 학습

```python
embed_size = 256
hidden_size = 512
num_layers = 1
input_size = input_lang.n_words
output_size = output_lang.n_words

encoder1 = Encoder(input_size, hidden_size, embed_size, num_layers)
attn_decoder1 = AttnDecoderRNN(hidden_size, output_size, dropout_p=0.1).to(device)

print(encoder1)
print(attn_decoder1)

attn_model = trainIters(encoder1, attn_decoder1, 5000, print_every=5000, plot_every=100, learning_rate=0.01)  # ⏱ 변경 (책: 75000)
```

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: `trainIters(encoder1, attn_decoder1, 75000, ...)`의 `75000` → `5000`로 바꿔 두었다. 위와 같은 이유. 정확도·손실·그래프는 책과 달라지지만 실습 확인에는 문제없다.

**▼ 출력값**
```
Encoder(
  (embedding): Embedding(13366, 256)
  (gru): GRU(256, 512)
)
AttnDecoderRNN(
  (embedding): Embedding(25937, 512)
  (attn): Linear(in_features=1024, out_features=20, bias=True)
  (attn_combine): Linear(in_features=1024, out_features=512, bias=True)
  (dropout): Dropout(p=0.1, inplace=False)
  (gru): GRU(512, 512)
  (out): Linear(in_features=512, out_features=25937, bias=True)
)
...
75000,  4.6895
```

---
다음: [06-bert.md](06-bert.md)
