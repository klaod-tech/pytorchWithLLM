# 01. 자연어 처리 용어와 과정 (토큰화, 품사 태깅) (교재 9-1-1)

> 출처: 출판사 공식 예제 `chap09/python_9장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#9.1.1 자연어처리 용어 및 프로세스`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (9초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter09
if not exist 09_01_nlp_terms.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 09_01_nlp_terms.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter09\09_01_nlp_terms.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter09` → `09_01_nlp_terms.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter09` 폴더를 먼저 만든다.

## 핵심 개념

| 용어 | 뜻 |
|---|---|
| 말뭉치(corpus) | 분석에 쓰는 텍스트 모음 |
| 토큰화 | 문장을 단어(토큰) 단위로 나누는 것 |
| 품사 태깅 | 토큰마다 명사·동사 같은 품사를 붙이는 것 |
| 불용어 | 분석에 도움이 안 되는 흔한 단어(a, the 등) |
| 어간 추출 / 표제어 추출 | 단어를 기본형으로 줄이는 것 |

## 준비

- 추가 설치: NLTK(아래 [셀 0]).
- 처음 실행할 때 NLTK 자료(`punkt` 등)를 인터넷에서 내려받는다.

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

## [셀 1] NLTK 자료 내려받기와 단어 토큰화

```python
#!pip install nltk

import nltk
nltk.download('punkt')  # ★ 변경 (책: nltk.download()) 창이 뜨지 않게 필요한 자료만 받는다
text=nltk.word_tokenize("Is it possible distinguishing cats and dogs")
text
```

- `nltk.download('punkt')`: 단어 토큰화에 필요한 자료(`punkt`)만 받는다. 출력에 `[nltk_data] ... True`가 나오면 된다.
- `nltk.word_tokenize(...)`: 문장을 단어로 나눈다.

- 이 문서대로(`'punkt'`) 적으면 **아무것도 고르지 않아도 된다.** 창이 뜨지 않고 바로 끝난다.

> 💡 **책처럼 `nltk.download()`(괄호 안 비움)로 적어서 셀이 `[*]`로 멈췄을 때**
> 1. 화면 아래 **작업 표시줄**에서 깃털 모양 아이콘 **NLTK Downloader** 창을 찾는다(브라우저 뒤에 숨어 있을 수 있다).
> 2. 그 창에서 **아무것도 고르지 않고** 오른쪽 위 **X**로 닫는다. 창이 닫히면 셀이 이어서 실행된다.
> 3. 셀 아래에 `Resource punkt not found` 빨간 오류가 나오면 `nltk.download()`를 `nltk.download('punkt')`로 고쳐 그 셀을 다시 실행한다.
> 4. 출력이 `['Is', 'it', 'possible', ...]`이면 끝. 다음 셀로 간다.

**▼ 출력값**
```
showing info https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/index.xml
['Is', 'it', 'possible', 'distinguishing', 'cats', 'and', 'dogs']
```

## [셀 2] 품사 태거 자료 내려받기

```python
nltk.download('averaged_perceptron_tagger')
```

- `averaged_perceptron_tagger`: 영어 품사 태깅에 쓰는 자료다.

**▼ 출력값**
```
True
```

## [셀 3] 품사 태깅

```python
nltk.pos_tag(text)
```

- `nltk.pos_tag(text)`: (단어, 품사) 목록을 만든다. `VBZ` 동사, `PRP` 대명사, `JJ` 형용사, `NNS` 복수 명사, `CC` 접속사.

**▼ 출력값**
```
[('Is', 'VBZ'),
 ('it', 'PRP'),
 ('possible', 'JJ'),
 ('distinguishing', 'VBG'),
 ('cats', 'NNS'),
 ('and', 'CC'),
 ('dogs', 'NNS')]
```

---
다음: [02-libraries.md](02-libraries.md)
