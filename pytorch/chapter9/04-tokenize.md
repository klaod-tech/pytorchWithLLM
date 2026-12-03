# 04. 토큰화 (영어, 한국어 + Word2Vec) (교재 9-2-2)

> 출처: 출판사 공식 예제 `chap09/python_9장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#9.2.2 토큰화`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (15초) — `⏱ 빨리 돌리기` 적용, 데이터·가중치 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter09
if not exist 09_04_tokenize.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 09_04_tokenize.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter09\09_04_tokenize.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter09` → `09_04_tokenize.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter09` 폴더를 먼저 만든다.

## 핵심 개념

| 토큰화 | 도구 |
|---|---|
| 문장 단위 | `nltk.sent_tokenize` |
| 단어 단위 | `nltk.word_tokenize` |
| 구두점까지 따로 | `WordPunctTokenizer` (`it’s` → `it`, `’`, `s`) |
| 한국어 형태소 | KoNLPy `Okt` |

- 한국어 예제: 네이버 영화 리뷰를 Okt로 형태소 분석하고, 조사·어미·구두점을 뺀 뒤 **Word2Vec**으로 단어 벡터를 학습해 저장한다.

## 준비

창 ②에서 (`chapter09` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter09
curl -L -o ratings_train.txt https://github.com/gilbutITbook/080289/raw/main/chap09/data/ratings_train.txt
cd ..
```
- 네이버 영화 리뷰 15만 개(약 14MB). 경로: [셀 4]의 `r'../chap09/data/ratings_train.txt'` → `r'ratings_train.txt'` — 코드에 이미 반영함(`# ★ 변경`)
- `.gitignore`에 `*.txt`가 없으므로 깃허브에 올라간다. 올리지 않으려면 `.gitignore`에 `ratings_train.txt`를 추가한다.
- 추가 설치: NLTK, KoNLPy(02에서 했으면 생략), Gensim(아래 [셀 0]). KoNLPy는 자바가 필요하다(02의 "준비").

---

## [셀 0] 추가 설치 (책에 없음)

```python
%pip install "numpy<2" "nltk==3.8.1" konlpy gensim
```

> 이 셀은 **주피터 노트북 셀에 입력한다**(Anaconda Prompt가 아님). 창 ②에서 하고 싶으면 `conda activate 가상환경이름` → `pip install "numpy<2" "nltk==3.8.1" konlpy gensim` (앞의 `%`를 뺀다). 결과는 같다.

- `%pip install ...`: NLTK, KoNLPy, 단어 임베딩 라이브러리 Gensim을 설치한다(앞에서 설치한 것은 건너뛴다).
- `"numpy<2"`: 다른 라이브러리가 numpy를 2.x로 올려 파이토치 1.9.0이 깨지는 것을 막는다.

실행이 끝나면 **Kernel → Restart**를 누르고, 이 셀 맨 앞에 `#`을 붙여 막은 뒤 [셀 1]부터 실행한다.

## [셀 1] 문장 토큰화

```python
from nltk import sent_tokenize
text_sample = 'Natural Language Processing, or NLP, is the process of extracting the meaning, or intent, behind human language. In the field of Conversational artificial intelligence (AI), NLP allows machines and applications to understand the intent of human language inputs, and then generate appropriate responses, resulting in a natural conversation flow.'
tokenized_sentences = sent_tokenize(text_sample)
print(tokenized_sentences)
```

- 두 문장으로 나뉜다.

**▼ 출력값**
```
['Natural Language Processing, or NLP, is the process of extracting the meaning, or intent, behind human language.', 'In the field of Conversational artifici...
```

## [셀 2] 단어 토큰화

```python
from nltk import word_tokenize
sentence = " This book is for deep learning learners"
words = word_tokenize(sentence)
print(words)
```

**▼ 출력값**
```
['This', 'book', 'is', 'for', 'deep', 'learning', 'learners']
```

## [셀 3] 구두점까지 나누는 토큰화

```python
from nltk.tokenize import WordPunctTokenizer  
sentence = "it’s nothing that you don’t already know except most people aren’t aware of how their inner world works."
words = WordPunctTokenizer().tokenize(sentence)
print(words)
```

- `WordPunctTokenizer`: 아포스트로피(`’`)도 따로 떼어 낸다.

**▼ 출력값**
```
['it', '’', 's', 'nothing', 'that', 'you', 'don', '’', 't', 'already', 'know', 'except', 'most', 'people', 'aren', '’', 't', 'aware', 'of', 'how', 'their', '...
```

## [셀 4] 리뷰 파일 읽기 (한국어)

```python
import csv
from konlpy.tag import Okt
from gensim.models import word2vec

f = open(r'ratings_train.txt', 'r', encoding='utf-8')  # ★ 변경 (책: r'../chap09/data/ratings_train.txt')
rdr = csv.reader(f, delimiter='\t')
rdw = list(rdr)
f.close()
```

- `csv.reader(f, delimiter='\t')`: 탭으로 나뉜 파일을 읽는다.
- `rdw`: [번호, 리뷰, 레이블] 목록이다.

## [셀 5] Okt로 형태소 분석하고 조사·어미·구두점 빼기

```python
twitter = Okt()

result = []
for line in rdw[:1000]:  # ⏱ 변경 (책: for line in rdw:)
    malist = twitter.pos( line[1], norm=True, stem=True)
    r = []
    for word in malist:
        if not word[1] in ["Josa","Eomi","Punctuation"]:
            r.append(word[0])
    rl = (" ".join(r)).strip()
    result.append(rl)
    print(rl)
```

- `twitter.pos(line[1], norm=True, stem=True)`: 리뷰를 형태소로 나누고, 표준어로 바꾸고(`norm`), 기본형으로 바꾼다(`stem`).
- `Josa`, `Eomi`, `Punctuation`(조사, 어미, 구두점)은 뺀다.
- 남은 단어를 띄어쓰기로 이어 `result`에 모으고 출력한다.

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: `for line in rdw:` → `for line in rdw[:1000]:`로 바꿔 두었다. 15만 줄 전체는 몇십 분 걸리고 출력도 너무 길다. 결과(단어 벡터)는 달라지지만 실습 확인에는 문제없다.

**▼ 출력값**
```
document
아 더빙 진짜 짜증나다 목소리
흠 포스터 보고 초딩 영화 줄 오버 연기 가볍다 않다
너 무재 밓었 다그 래서 보다 추천 다
교도소 이야기 구먼 솔직하다 재미 없다 평점 조정
사이 몬페 그 의 익살스럽다 연기 돋보이다 영화 스파이더맨 늙다 보이다 하다 커스틴 던스트 너무나도 이쁘다 보이다
...
한국 영화 최초 수간 하다 내용 담기다 영화
```

## [셀 6] 결과를 파일로 저장

```python
with open("NaverMovie.nlp",'w', encoding='utf-8') as fp:
    fp.write("\n".join(result))
```

- `NaverMovie.nlp` 파일에 한 줄에 리뷰 하나씩 저장한다.

## [셀 7] Word2Vec 학습과 저장

```python
mData = word2vec.LineSentence("NaverMovie.nlp")
mModel =word2vec.Word2Vec(mData, vector_size=200, window=10, hs=1, min_count=2, sg=1)
mModel.save("NaverMovie.model")
```

- `LineSentence(...)`: 파일을 한 줄씩 단어 목록으로 읽는다.
- `Word2Vec(..., vector_size=200, window=10, hs=1, min_count=2, sg=1)`: 단어를 200차원 벡터로, 앞뒤 10단어를 보고, 2번 이상 나온 단어만, Skip-gram(`sg=1`) 방식으로 학습한다.
- `mModel.save(...)`: 모델을 파일로 저장한다.

---
다음: [05-stopwords.md](05-stopwords.md)
