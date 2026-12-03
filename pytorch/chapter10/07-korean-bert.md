# 07. 한국어 임베딩 (다국어 BERT) (교재 10-3)

> 출처: 출판사 공식 예제 `chap10/python_10장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#10.3 한국어 임베딩`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (32초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter10
if not exist 10_07_korean_bert.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 10_07_korean_bert.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter10\10_07_korean_bert.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter10` → `10_07_korean_bert.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter10` 폴더를 먼저 만든다.

## 핵심 개념

- `bert-base-multilingual-cased`: 104개 언어로 학습한 BERT. 한국어 문장을 토큰(`##`은 앞 토큰에 붙는 조각)으로 나누고 단어 벡터를 만든다.
- 이 절: "사과"가 과일(과수원의 사과, 독이 든 사과)과 사죄(사과했다)로 다르게 쓰인 문장에서, BERT 벡터가 **문맥에 따라 달라지는지** 코사인 유사도로 본다.

## 준비

- 추가 설치: `transformers`(아래 [셀 0]).
- [셀 1], [셀 6]에서 다국어 BERT(약 680MB)를 자동으로 내려받는다.

---

## [셀 0] 추가 설치 (책에 없음)

```python
%pip install "numpy<2" "transformers==4.30.2"
```

> 이 셀은 **주피터 노트북 셀에 입력한다**(Anaconda Prompt가 아님). 창 ②에서 하고 싶으면 `conda activate 가상환경이름` → `pip install "numpy<2" "transformers==4.30.2"` (앞의 `%`를 뺀다). 결과는 같다.

- `%pip install ...`: 허깅페이스 `transformers`를 설치한다. 파이토치 1.9.0과 맞추려고 4.30.2로 고정했다(확인 필요: 설치 중 torch를 새 버전으로 바꾸려 하면 멈추고 버전을 낮춘다).
- `"numpy<2"`: 다른 라이브러리가 numpy를 2.x로 올려 파이토치 1.9.0이 깨지는 것을 막는다.

실행이 끝나면 **Kernel → Restart**를 누르고, 이 셀 맨 앞에 `#`을 붙여 막은 뒤 [셀 1]부터 실행한다.

## [셀 1] 토크나이저 불러오기

```python
import torch
from transformers import BertTokenizer, BertModel
tokenizer = BertTokenizer.from_pretrained('bert-base-multilingual-cased')
```

- `BertTokenizer.from_pretrained('bert-base-multilingual-cased')`: 다국어 BERT용 토큰화 도구를 내려받는다.

## [셀 2] 문장 토큰화

```python
text = "나는 파이토치를 이용한 딥러닝을 학습중이다."
marked_text = "[CLS] " + text + " [SEP]"
tokenized_text = tokenizer.tokenize(marked_text)
print(tokenized_text)
```

- `[CLS]`(문장 시작), `[SEP]`(문장 끝)을 붙인다.
- `파이토치를` → `파`, `##이`, `##토`, `##치를`처럼 조각으로 나뉜다.

**▼ 출력값**
```
['[CLS]', '나는', '파', '##이', '##토', '##치를', '이', '##용한', '딥', '##러', '##닝', '##을', '학', '##습', '##중', '##이다', '.', '[SEP]']
```

## [셀 3] 토큰과 번호

```python
text = "과수원에 사과가 많았다." \
       "친구가 나에게 사과했다."\
       "백설공주는 독이 든 사과를 먹었다."

marked_text = "[CLS] " + text + " [SEP]"
tokenized_text = tokenizer.tokenize(marked_text)
indexed_tokens = tokenizer.convert_tokens_to_ids(tokenized_text)

for tup in zip(tokenized_text, indexed_tokens):
    print('{:<12} {:>6,}'.format(tup[0], tup[1]))
```

- `convert_tokens_to_ids`: 토큰을 사전 번호로 바꾼다.
- 세 문장의 `사`, `##과`가 같은 번호(9405, 11882)인 것을 볼 수 있다.

**▼ 출력값**
```
[CLS]           101
과             8,898
##수          15,891
##원에         108,280
사             9,405
##과          11,882
##가          11,287
많             9,249
...
[SEP]           102
```

## [셀 4] 문장 구분 번호

```python
segments_ids = [1] * len(tokenized_text)
print (segments_ids)
```

- `segments_ids`: 모든 토큰이 한 문장이라는 표시(전부 1).

**▼ 출력값**
```
[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
```

## [셀 5] 텐서로 바꾸기

```python
tokens_tensor = torch.tensor([indexed_tokens])
segments_tensors = torch.tensor([segments_ids])
```

## [셀 6] BERT 모델 불러오기

```python
model = BertModel.from_pretrained('bert-base-multilingual-cased',
                                  output_hidden_states = True,)

model.eval()
```

- `output_hidden_states = True`: 모든 층의 은닉 상태를 돌려받는다.
- `model.eval()`: 평가 모드.

## [셀 7] 은닉 상태 구하기

```python
with torch.no_grad():
    outputs = model(tokens_tensor, segments_tensors)
    hidden_states = outputs[2]
```

- `outputs[2]`: 13개 층(임베딩 + BERT 12층)의 은닉 상태.

## [셀 8] 은닉 상태 크기 확인

```python
print ("계층 수:", len(hidden_states), "  (initial embeddings + 12 BERT layers)")
layer_i = 0

print ("배치 수:", len(hidden_states[layer_i]))
batch_i = 0

print ("토큰 수:", len(hidden_states[layer_i][batch_i]))
token_i = 0

print ("은닉층 유닛 수:", len(hidden_states[layer_i][batch_i][token_i]))
```

- 층 13, 배치 1, 토큰 33, 벡터 768.

**▼ 출력값**
```
계층 수: 13   (initial embeddings + 12 BERT layers)
배치 수: 1
토큰 수: 33
은닉층 유닛 수: 768
```

## [셀 9] 자료형과 텐서 모양

```python
print('은닉 상태의 유형: ', type(hidden_states))
print('각 계층에서의 텐서 형태: ', hidden_states[0].size())
```

**▼ 출력값**
```
은닉 상태의 유형:  <class 'tuple'>
각 계층에서의 텐서 형태:  torch.Size([1, 33, 768])
```

## [셀 10] 층을 하나로 쌓기

```python
token_embeddings = torch.stack(hidden_states, dim=0)
token_embeddings.size()
```

- `torch.stack(hidden_states, dim=0)`: (13, 1, 33, 768).

**▼ 출력값**
```
torch.Size([13, 1, 33, 768])
```

## [셀 11] 배치 차원 없애기

```python
token_embeddings = torch.squeeze(token_embeddings, dim=1)
token_embeddings.size()
```

- `squeeze(dim=1)`: (13, 33, 768).

**▼ 출력값**
```
torch.Size([13, 33, 768])
```

## [셀 12] 토큰을 앞으로

```python
token_embeddings = token_embeddings.permute(1,0,2)
token_embeddings.size()
```

- `permute(1,0,2)`: (토큰 33, 층 13, 768).

**▼ 출력값**
```
torch.Size([33, 13, 768])
```

## [셀 13] 마지막 4개 층 이어 붙이기

```python
token_vecs_cat = []
for token in token_embeddings:
    cat_vec = torch.cat((token[-1], token[-2], token[-3], token[-4]), dim=0)
    token_vecs_cat.append(cat_vec)
print ('형태는: %d x %d' % (len(token_vecs_cat), len(token_vecs_cat[0])))
```

- `torch.cat(...)`: 토큰마다 마지막 4개 층을 이어 3072차원으로 만든다.

**▼ 출력값**
```
형태는: 33 x 3072
```

## [셀 14] 마지막 4개 층 더하기

```python
token_vecs_sum = []
for token in token_embeddings:
    sum_vec = torch.sum(token[-4:], dim=0)
    token_vecs_sum.append(sum_vec)
print ('형태는: %d x %d' % (len(token_vecs_sum), len(token_vecs_sum[0])))
```

- `torch.sum(token[-4:], dim=0)`: 4개 층을 더해 768차원으로 만든다. 아래에서 이 벡터를 쓴다.

**▼ 출력값**
```
형태는: 33 x 768
```

## [셀 15] 문장 벡터

```python
token_vecs = hidden_states[-2][0]
sentence_embedding = torch.mean(token_vecs, dim=0)
print ("최종 임베딩 벡터의 형태:", sentence_embedding.size())
```

- 끝에서 두 번째 층의 토큰 벡터를 평균 내 문장 하나를 768차원으로 나타낸다.

**▼ 출력값**
```
최종 임베딩 벡터의 형태: torch.Size([768])
```

## [셀 16] 토큰 번호 확인

```python
for i, token_str in enumerate(tokenized_text):
    print (i, token_str)
```

- 5번·16번·27번이 `##과`다(과수원 사과, 사과했다, 사과를).

**▼ 출력값**
```
0 [CLS]
1 과
2 ##수
3 ##원에
4 사
5 ##과
...
32 [SEP]
```

## [셀 17] 세 '사과'의 벡터 앞부분

```python
print("사과가 많았다", str(token_vecs_sum[6][:5]))
print("나에게 사과했다", str(token_vecs_sum[10][:5]))
print("사과를 먹었다", str(token_vecs_sum[19][:5]))
```

- 같은 글자라도 문장에 따라 벡터가 다르다.

**▼ 출력값**
```
사과가 많았다 tensor([-0.5844, -4.0836,  0.4906,  0.8915, -1.8054])
나에게 사과했다 tensor([-0.8631, -3.4047, -0.7351,  0.9805, -2.6700])
사과를 먹었다 tensor([ 0.6756, -0.3618,  0.0586,  2.2050, -2.4193])
```

## [셀 18] 코사인 유사도 비교

```python
from scipy.spatial.distance import cosine
diff_apple = 1 - cosine(token_vecs_sum[5], token_vecs_sum[27])
same_apple = 1 - cosine(token_vecs_sum[5], token_vecs_sum[16])
print('*유사한* 의미에 대한 벡터 유사성:  %.2f' % same_apple)
print('*다른* 의미에 대한 벡터 유사성:  %.2f' % diff_apple)
```

- `1 - cosine(a, b)`: 코사인 유사도.
- 책 결과는 다른 뜻(과수원 사과 vs 독 사과)끼리가 0.91, 같은 뜻(과수원 사과 vs 사과했다)끼리가 0.86이다. **변수 이름과 비교 대상이 서로 바뀌어 있다**(5번과 27번은 둘 다 과일). 책 코드 그대로다.

**▼ 출력값**
```
*유사한* 의미에 대한 벡터 유사성:  0.86
*다른* 의미에 대한 벡터 유사성:  0.91
```

---
다음: [../chapter11/README.md](../chapter11/README.md)
