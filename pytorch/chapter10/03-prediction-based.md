# 03. 예측 기반 임베딩 (Word2Vec, FastText) (교재 10-1-3)

> 출처: 출판사 공식 예제 `chap10/python_10장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#10.1.3 예측기반 임베딩`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> 📓 **새 노트북**: 주피터 **New → 가상환경이름** → 위쪽 `Untitled`를 눌러 제목을 `10_03_prediction_based`으로 바꾼다. 이 문서의 셀은 모두 이 노트북에 적는다.
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (9초) — 데이터 내려받기 포함. [셀 9]~[셀 11](한국어 FastText, 외부 파일) 제외. 2026-12-02 측정.

## 핵심 개념

| 방법 | 학습 방식 |
|---|---|
| Word2Vec **CBOW** (`sg=0`) | 주변 단어들로 가운데 단어를 맞힌다 |
| Word2Vec **Skip-gram** (`sg=1`) | 가운데 단어로 주변 단어들을 맞힌다 |
| **FastText** | 단어를 글자 조각(n-gram)으로 나눠 학습한다. 처음 보는 단어도 벡터를 만들 수 있다 |

- 결과는 **코사인 유사도**(1에 가까울수록 비슷한 단어)로 비교한다.

## 준비

창 ②에서 `cd /d 작업폴더` 후:
```
curl -L -o peter.txt https://github.com/gilbutITbook/080289/raw/main/chap10/data/peter.txt
```
- 피터 팬 이야기 짧은 글이다. 경로: [셀 1], [셀 6]의 `"../chap10/data/peter.txt"` → `"peter.txt"`
- **[셀 9]~[셀 11] (한국어 FastText)은 `wiki.ko.vec` 파일이 필요하다.** 공식 저장소에 없고, 페이스북이 공개한 사전 학습 파일이라 **용량이 매우 크다**(1GB 이상으로 알려짐, 확인 필요). 받으려면 `curl -L -o wiki.ko.vec https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.ko.vec`. 시간이 없으면 [셀 9]~[셀 11]은 건너뛴다.
- 추가 설치: NLTK, Gensim(아래 [셀 0]. 9장에서 설치했으면 건너뛴다).

---

## [셀 0] 추가 설치 (책에 없음)

```python
%pip install "numpy<2" "nltk==3.8.1" gensim
```

> 이 셀은 **주피터 노트북 셀에 입력한다**(Anaconda Prompt가 아님). 창 ②에서 하고 싶으면 `conda activate 가상환경이름` → `pip install "numpy<2" "nltk==3.8.1" gensim` (앞의 `%`를 뺀다). 결과는 같다.

- `%pip install ...`: 문장 나누기용 NLTK와 단어 임베딩용 Gensim을 설치한다.
- `"numpy<2"`: 다른 라이브러리가 numpy를 2.x로 올려 파이토치 1.9.0이 깨지는 것을 막는다.

실행이 끝나면 **Kernel → Restart**를 누르고, 이 셀 맨 앞에 `#`을 붙여 막은 뒤 [셀 1]부터 실행한다.
같은 가상환경에서 이미 설치했다면(앞 문서에서 실행했다면) 이 셀은 건너뛴다.

## [셀 1] 글 읽고 문장·단어로 나누기

```python
from nltk.tokenize import sent_tokenize, word_tokenize 
import warnings 
warnings.filterwarnings(action = 'ignore') 
import gensim 
from gensim.models import Word2Vec
  
sample = open("../chap10/data/peter.txt", "r", encoding='UTF8')
s = sample.read() 
  
f = s.replace("\n", " ")
data = [] 
  
for i in sent_tokenize(f):
    temp = [] 
    for j in word_tokenize(i):
        temp.append(j.lower())
    data.append(temp) 

data
```

- `warnings.filterwarnings(action='ignore')`: 경고를 숨긴다.
- `s.replace("\n", " ")`: 줄바꿈을 띄어쓰기로 바꾼다.
- `sent_tokenize` → `word_tokenize`: 문장으로 나누고 다시 단어로 나눠 소문자로 바꾼다. `data`는 [문장별 단어 목록]이다.
- `punkt` 자료가 없다는 오류가 나면 `nltk.download('punkt')`를 먼저 실행한다.

**▼ 출력값**
```
[['once',
  'upon',
  'a',
  'time',
  'in',
  'london',
...
  '.']]
```

## [셀 2] CBOW 학습과 유사도

```python
model1 = gensim.models.Word2Vec(data, min_count = 1,  
                              vector_size = 100, window = 5, sg=0)
print("Cosine similarity between 'peter' " +
                 "wendy' - CBOW : ", 
      model1.wv.similarity('wendy', 'wendy'))
```

- `Word2Vec(data, min_count=1, vector_size=100, window=5, sg=0)`: 한 번 이상 나온 단어 모두, 100차원, 앞뒤 5단어, CBOW.
- `model1.wv.similarity('wendy', 'wendy')`: 같은 단어라 1.0이다(책 코드 그대로).

**▼ 출력값**
```
Cosine similarity between 'peter' wendy' - CBOW :  1.0
```

## [셀 3] CBOW: peter와 hook

```python
print("Cosine similarity between 'peter' " +
                 "hook' - CBOW : ", 
      model1.wv.similarity('peter', 'hook'))
```

- 값은 실행할 때마다 조금 다르다(데이터가 작고 무작위로 시작).

**▼ 출력값**
```
Cosine similarity between 'peter' hook' - CBOW :  0.027709894
```

## [셀 4] Skip-gram 학습과 유사도

```python
model2 = gensim.models.Word2Vec(data, min_count = 1, vector_size = 100, 
                                             window = 5, sg = 1)
print("Cosine similarity between 'peter' " +
          "wendy' - Skip Gram : ", 
    model2.wv.similarity('peter', 'wendy'))
```

- `sg=1`: Skip-gram 방식.

**▼ 출력값**
```
Cosine similarity between 'peter' wendy' - Skip Gram :  0.40088683
```

## [셀 5] Skip-gram: peter와 hook

```python
print("Cosine similarity between 'peter' " +
            "hook' - Skip Gram : ", 
      model2.wv.similarity('peter', 'hook'))
```

**▼ 출력값**
```
Cosine similarity between 'peter' hook' - Skip Gram :  0.52016735
```

## [셀 6] FastText 학습

```python
from gensim.test.utils import common_texts
from gensim.models import FastText

model = FastText('../chap10/data/peter.txt', vector_size=4, window=3, min_count=1, epochs=10)
```

- `FastText('../chap10/data/peter.txt', vector_size=4, window=3, min_count=1, epochs=10)`: 4차원 벡터, 앞뒤 3단어, 10번 반복.

## [셀 7] FastText: peter와 wendy

```python
sim_score = model.wv.similarity('peter', 'wendy')
print(sim_score)
```

**▼ 출력값**
```
0.45924556
```

## [셀 8] FastText: peter와 hook

```python
sim_score = model.wv.similarity('peter', 'hook')
print(sim_score)
```

**▼ 출력값**
```
0.043825187
```

## [셀 9] 한국어 사전 학습 벡터 불러오기 (선택)

```python
from gensim.models import KeyedVectors

model_kr = KeyedVectors.load_word2vec_format('../chap10/data/wiki.ko.vec')
```

- `KeyedVectors.load_word2vec_format(...)`: 미리 학습된 한국어 단어 벡터 파일을 불러온다. 몇 분 걸리고 메모리를 많이 쓴다.
- 경로: `'../chap10/data/wiki.ko.vec'` → `'wiki.ko.vec'`

## [셀 10] '노력'과 비슷한 단어

```python
find_similar_to = '노력'

for similar_word in model_kr.similar_by_word(find_similar_to):
    print("Word: {0}, Similarity: {1:.2f}".format(
        similar_word[0], similar_word[1]
    ))
```

- `similar_by_word('노력')`: 가장 비슷한 단어 10개와 유사도.

**▼ 출력값**
```
Word: 노력함, Similarity: 0.80
Word: 노력중, Similarity: 0.75
Word: 노력만, Similarity: 0.72
Word: 노력과, Similarity: 0.71
Word: 노력의, Similarity: 0.69
Word: 노력가, Similarity: 0.69
Word: 노력이나, Similarity: 0.69
Word: 노력없이, Similarity: 0.68
Word: 노력맨, Similarity: 0.68
Word: 노력보다는, Similarity: 0.68
```

## [셀 11] 단어 계산 (동물 + 육식동물 - 사람)

```python
similarities = model_kr.most_similar(positive=['동물', '육식동물'], negative=['사람'])
print(similarities)
```

- `most_similar(positive=[...], negative=[...])`: 벡터를 더하고 빼서 가장 가까운 단어를 찾는다.

**▼ 출력값**
```
[('초식동물', 0.7804122567176819), ('거대동물', 0.7547270655632019), ('육식동물의', 0.7547166347503662), ('유두동물', 0.753511369228363), ('반추동물', 0.7470757961273193), ('독동물'...
```

---
다음: [04-glove.md](04-glove.md)
