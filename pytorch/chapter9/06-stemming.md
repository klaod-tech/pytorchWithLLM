# 06. 어간 추출과 표제어 추출 (교재 9-2-4)

> 출처: 출판사 공식 예제 `chap09/python_9장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#9.2.4 어간 추출`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (10초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter09
if not exist 09_06_stemming.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 09_06_stemming.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter09\09_06_stemming.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter09` → `09_06_stemming.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter09` 폴더를 먼저 만든다.

## 핵심 개념

| 방법 | 특징 | 예 |
|---|---|---|
| 포터(Porter) 어간 추출 | 규칙으로 어미를 자른다. 비교적 덜 자른다 | `standardizes` → `standard` |
| 랭커스터(Lancaster) 어간 추출 | 더 많이 자른다. 뜻을 알아보기 어려워질 수 있다 | `national` → `nat` |
| 표제어 추출(Lemmatization) | 사전을 보고 기본형으로 바꾼다. 품사를 알려 주면 더 정확하다 | `obsesses`(동사) → `obsess` |

## 준비

- 추가 설치: NLTK(앞에서 했으면 생략).

---

## [셀 0] 추가 설치 (책에 없음)

```python
%pip install "numpy<2" "nltk==3.8.1"
```

> 이 셀은 **주피터 노트북 셀에 입력한다**(Anaconda Prompt가 아님). 창 ②에서 하고 싶으면 `conda activate 가상환경이름` → `pip install "numpy<2" "nltk==3.8.1"` (앞의 `%`를 뺀다). 결과는 같다.

- `%pip install ...`: 영어 자연어 처리 라이브러리 NLTK를 설치한다. 3.8.1로 고정하는 이유: 더 새 버전은 `punkt` 대신 `punkt_tab` 같은 다른 자료 이름을 요구해서 책 코드가 그대로 안 된다.
- `"numpy<2"`: 다른 라이브러리가 numpy를 2.x로 올려 파이토치 1.9.0이 깨지는 것을 막는다.

실행이 끝나면 **Kernel → Restart**를 누르고, 이 셀 맨 앞에 `#`을 붙여 막은 뒤 [셀 1]부터 실행한다.
같은 가상환경에서 이미 설치했다면(앞 문서에서 실행했다면) 이 셀은 건너뛴다.

## [셀 1] 포터 어간 추출

```python
#포터 알고리즘
from nltk.stem import PorterStemmer
stemmer = PorterStemmer()

print(stemmer.stem('obesses'),stemmer.stem('obssesed'))
print(stemmer.stem('standardizes'),stemmer.stem('standardization'))
print(stemmer.stem('national'), stemmer.stem('nation'))
print(stemmer.stem('absentness'), stemmer.stem('absently'))
print(stemmer.stem('tribalical'), stemmer.stem('tribalicalized'))
```

- `PorterStemmer().stem(단어)`: 어간을 구한다.

**▼ 출력값**
```
obess obsses
standard standard
nation nation
absent absent
tribal tribalic
```

## [셀 2] 랭커스터 어간 추출

```python
#랭커스터 알고리즘
from nltk.stem import LancasterStemmer
stemmer = LancasterStemmer()

print(stemmer.stem('obsesses'),stemmer.stem('obsessed'))
print(stemmer.stem('standardizes'),stemmer.stem('standardization'))
print(stemmer.stem('national'), stemmer.stem('nation'))
print(stemmer.stem('absentness'), stemmer.stem('absently'))
print(stemmer.stem('tribalical'), stemmer.stem('tribalicalized'))
```

- 포터보다 훨씬 짧게 자른다(`absent` → `abs`).

**▼ 출력값**
```
obsess obsess
standard standard
nat nat
abs abs
trib trib
```

## [셀 3] 표제어 추출 (품사 지정 없음)

```python
#표제어 추출(Lemmatization)
import nltk
nltk.download('wordnet')

from nltk.stem import WordNetLemmatizer
lemma = WordNetLemmatizer()

print(stemmer.stem('obsesses'),stemmer.stem('obsessed'))
print(lemma.lemmatize('standardizes'),lemma.lemmatize('standardization'))
print(lemma.lemmatize('national'), lemma.lemmatize('nation'))
print(lemma.lemmatize('absentness'), lemma.lemmatize('absently'))
print(lemma.lemmatize('tribalical'), lemma.lemmatize('tribalicalized'))
```

- `nltk.download('wordnet')`: 표제어 사전 자료를 받는다.
- `WordNetLemmatizer().lemmatize(단어)`: 품사를 주지 않으면 명사로 보고 처리해서 거의 바뀌지 않는다.
- 첫 줄은 책 코드 그대로 `stemmer`(랭커스터)를 쓴다.

**▼ 출력값**
```
obsess obsess
standardizes standardization
national nation
absentness absently
tribalical tribalicalized
```

## [셀 4] 표제어 추출 (품사 지정)

```python
print(lemma.lemmatize('obsesses', 'v'),lemma.lemmatize('obsessed','a'))
print(lemma.lemmatize('standardizes','v'),lemma.lemmatize('standardization','n'))
print(lemma.lemmatize('national','a'), lemma.lemmatize('nation','n'))
print(lemma.lemmatize('absentness','n'), lemma.lemmatize('absently','r'))
print(lemma.lemmatize('tribalical','a'), lemma.lemmatize('tribalicalized','v'))
```

- `lemmatize(단어, 'v')`: `'v'` 동사, `'a'` 형용사, `'n'` 명사, `'r'` 부사로 품사를 알려 준다. `obsesses` → `obsess`, `standardizes` → `standardize`.

**▼ 출력값**
```
obsess obsessed
standardize standardization
national nation
absentness absently
tribalical tribalicalized
```

---
다음: [07-normalization.md](07-normalization.md)
