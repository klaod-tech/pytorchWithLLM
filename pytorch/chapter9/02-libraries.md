# 02. 자연어 처리 라이브러리 (NLTK, KoNLPy) (교재 9-1-2)

> 출처: 출판사 공식 예제 `chap09/python_9장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `# 9.1.2 자연어처리를 위한 라이브러리`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (11초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter09
if not exist 09_02_libraries.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 09_02_libraries.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter09\09_02_libraries.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter09` → `09_02_libraries.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter09` 폴더를 먼저 만든다.

## 핵심 개념

| 라이브러리 | 하는 일 |
|---|---|
| NLTK | 영어 토큰화, 품사 태깅, 불용어, 어간 추출 |
| KoNLPy | 한국어 형태소 분석기 모음(Komoran, Okt 등). 자바가 필요하다 |
| Gensim | Word2Vec 같은 단어 임베딩(9-2-2, 10장) |
| scikit-learn | CountVectorizer, TfidfVectorizer(10장) |

## 준비

**자바(JDK) 설치** (KoNLPy가 자바로 동작한다. 처음 한 번만)

> **이 PC에는 자바 17이 이미 설치되어 있다.** 창 ②에서 `java -version`을 쳐서 `openjdk version "17..."`이 나오면 아래 1~3은 건너뛴다. 버전 대신 `'java'은(는) ... 아닙니다`가 나올 때만 1~3을 한다.

1. https://adoptium.net/ → **Temurin 17 (LTS)** → Windows x64 **.msi** 내려받기
2. 설치 화면의 기능 선택에서 **Set JAVA_HOME variable**을 "설치"로 바꾸고 진행한다.
3. **Anaconda Prompt와 주피터를 모두 껐다가 다시 켠다**(새 설정을 읽게).
4. 창 ②에서 `java -version`이 나오면 된다.
- 책은 Oracle JDK + JPype1 휠 파일을 직접 받아 설치하지만, 지금은 `pip install konlpy`가 JPype1을 함께 설치한다. Temurin 대신 Oracle JDK를 써도 된다(확인 필요: 이 PC에 자바가 이미 있으면 1~2는 건너뛴다).

- 추가 설치: NLTK, KoNLPy(아래 [셀 0]).

---

## [셀 0] 추가 설치 (책에 없음)

```python
%pip install "numpy<2" "nltk==3.8.1" konlpy
```

> 이 셀은 **주피터 노트북 셀에 입력한다**(Anaconda Prompt가 아님). 창 ②에서 하고 싶으면 `conda activate 가상환경이름` → `pip install "numpy<2" "nltk==3.8.1" konlpy` (앞의 `%`를 뺀다). 결과는 같다.

- `%pip install ...`: NLTK와 한국어 형태소 분석기 KoNLPy를 설치한다. KoNLPy를 설치하면 자바 연결 라이브러리 JPype1도 같이 설치된다.
- `"numpy<2"`: 다른 라이브러리가 numpy를 2.x로 올려 파이토치 1.9.0이 깨지는 것을 막는다.

실행이 끝나면 **Kernel → Restart**를 누르고, 이 셀 맨 앞에 `#`을 붙여 막은 뒤 [셀 1]부터 실행한다.

## [셀 1] NLTK 단어 토큰화

```python
import nltk
nltk.download('punkt')
string1="my favorite subject is math"
string2="my favorite subject is math, english, economic and computer science"
nltk.word_tokenize(string1)
```

- `nltk.download('punkt')`: 문장·단어를 나누는 데 쓰는 자료다.
- 쉼표가 없는 문장을 나눈다.

**▼ 출력값**
```
['my', 'favorite', 'subject', 'is', 'math']
```

## [셀 2] 쉼표가 있는 문장

```python
nltk.word_tokenize(string2)
```

- 쉼표(`,`)도 하나의 토큰이 된다.

**▼ 출력값**
```
['my',
 'favorite',
 'subject',
 'is',
 'math',
 ',',
 'english',
 ',',
 'economic',
 'and',
 'computer',
 'science']
```

## [셀 3] KoNLPy 형태소 분석 (Komoran)

```python
# KoNLPy

#Oracle JDK 설치(파일 내려받기 -> 개별 설치)
#JPype1 설치(파일 내려받기 -> 개별 설치)
#JPype1‑1.3.0‑cp38‑cp38‑win_amd64.whl 버전을 설치해서 오류가 발생할경우 JPype1‑1.1.2‑cp38‑cp38‑win_amd64.whl버전으로 설치
#pip install konlpy

from konlpy.tag import Komoran
komoran = Komoran()
print(komoran.morphs('딥러닝이 쉽나요? 어렵나요?'))
```

- `Komoran()`: 한국어 형태소 분석기. 처음 만들 때 자바를 띄우느라 몇 초 걸린다.
- `komoran.morphs(...)`: 문장을 형태소(뜻을 가진 가장 작은 단위)로 나눈다.

**▼ 출력값**
```
['딥러닝이', '쉽', '나요', '?', '어렵', '나요', '?']
```

## [셀 4] 품사 붙이기

```python
print(komoran.pos('소파 위에 있는 것이 고양이인가요? 강아지인가요?'))
```

- `komoran.pos(...)`: (형태소, 품사) 목록. `NNG` 일반 명사, `NNP` 고유 명사, `JKS` 주격 조사, `VV` 동사, `EF` 종결 어미, `SF` 마침표·물음표.

**▼ 출력값**
```
[('소파', 'NNP'), ('위', 'NNG'), ('에', 'JKB'), ('있', 'VV'), ('는', 'ETM'), ('것', 'NNB'), ('이', 'JKS'), ('고양이', 'NNG'), ('이', 'VCP'), ('ㄴ가요', 'EF'), ('?', 'SF'), ...
```

---
다음: [03-missing-values.md](03-missing-values.md)
