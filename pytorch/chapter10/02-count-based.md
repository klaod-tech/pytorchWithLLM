# 02. 횟수 기반 임베딩 (CountVectorizer, TF-IDF) (교재 10-1-2)

> 출처: 출판사 공식 예제 `chap10/python_10장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#10.1.2 횟수기반 임베딩`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (8초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter10
if not exist 10_02_count_based.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 10_02_count_based.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter10\10_02_count_based.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter10` → `10_02_count_based.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter10` 폴더를 먼저 만든다.

## 핵심 개념

| 방법 | 뜻 |
|---|---|
| 카운터 벡터 (`CountVectorizer`) | 문서마다 단어가 **몇 번** 나왔는지 센다 |
| TF-IDF (`TfidfVectorizer`) | 한 문서에 자주 나오면 크게(TF), 여러 문서에 흔하면 작게(IDF) 점수를 준다. 문서끼리의 유사도를 구할 때 쓴다 |

## 준비

- 추가 설치 없음, 내려받을 파일 없음

---

## [셀 1] 단어 사전 만들기

```python
from sklearn.feature_extraction.text import CountVectorizer
corpus = [
    'This is last chance.',
    'and if you do not have this chance.',
    'you will never get any chance.',
    'will you do get this one?',
    'please, get this chance',
]
vect = CountVectorizer()
vect.fit(corpus)
vect.vocabulary_
```

- `CountVectorizer()`: 문장을 단어로 나누고 단어마다 번호를 붙인다.
- `vect.vocabulary_`: 단어 → 번호 사전(알파벳 순서).

**▼ 출력값**
```
{'this': 13,
 'is': 7,
 'last': 8,
 'chance': 2,
 'and': 0,
 'if': 6,
 'you': 15,
 'do': 3,
 'not': 10,
 'have': 5,
 'will': 14,
 'never': 9,
...
 'please': 12}
```

## [셀 2] 문장을 횟수 벡터로

```python
vect.transform(['you will never get any chance.']).toarray()
```

- `transform([...]).toarray()`: 사전의 16개 단어가 이 문장에 몇 번 나왔는지 배열로 보여 준다.

**▼ 출력값**
```
array([[0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1]], dtype=int64)
```

## [셀 3] 불용어 빼고 사전 만들기

```python
vect = CountVectorizer(stop_words=["and", "is", "please", "this"]).fit(corpus)
vect.vocabulary_
```

- `stop_words=[...]`: 지정한 단어(`and`, `is`, `please`, `this`)를 뺀다.

**▼ 출력값**
```
{'last': 6,
 'chance': 1,
 'if': 5,
 'you': 11,
 'do': 2,
 'not': 8,
 'have': 4,
 'will': 10,
 'never': 7,
 'get': 3,
 'any': 0,
 'one': 9}
```

## [셀 4] TF-IDF와 문서 유사도

```python
from sklearn.feature_extraction.text import TfidfVectorizer
doc = ['I like machine learning', 'I love deep learning', 'I run everyday']
tfidf_vectorizer = TfidfVectorizer(min_df=1)
tfidf_matrix = tfidf_vectorizer.fit_transform(doc)
doc_distance = (tfidf_matrix * tfidf_matrix.T)
print ('유사도를 위한', str(doc_distance.get_shape()[0]), 'x', str(doc_distance.get_shape()[1]), 'matrix를 만들었습니다.')
print(doc_distance.toarray())
```

- `TfidfVectorizer(min_df=1)`: 1번 이상 나온 단어로 TF-IDF를 구한다.
- `tfidf_matrix * tfidf_matrix.T`: 문서끼리 곱해 3×3 유사도 행렬을 만든다. 대각선은 자기 자신(1)이고, 1·2번 문서는 `learning`을 함께 써서 0.22다.

**▼ 출력값**
```
유사도를 위한 3 x 3 matrix를 만들었습니다.
[[1.       0.224325 0.      ]
 [0.224325 1.       0.      ]
 [0.       0.       1.      ]]
```

---
다음: [03-prediction-based.md](03-prediction-based.md)
