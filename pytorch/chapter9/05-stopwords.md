# 05. 불용어 제거 (교재 9-2-3)

> 출처: 출판사 공식 예제 `chap09/python_9장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#9.2.3 불용어 제거`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (9초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter09
if not exist 09_05_stopwords.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 09_05_stopwords.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter09\09_05_stopwords.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter09` → `09_05_stopwords.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter09` 폴더를 먼저 만든다.

## 핵심 개념

- **불용어**: `of`, `the`, `is`처럼 자주 나오지만 뜻을 거의 담지 않는 단어. NLTK의 영어 불용어 목록으로 걸러 낸다.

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

## [셀 1] 불용어 제거 전·후 비교

```python
import nltk
from nltk.corpus import stopwords
nltk.download('stopwords')
nltk.download('punkt')
from nltk.tokenize import word_tokenize

sample_text = "One of the first things that we ask ourselves is what are the pros and cons of any task we perform."
text_tokens = word_tokenize(sample_text)

tokens_without_sw = [word for word in text_tokens if not word in stopwords.words('english')]
print("불용어 제거 미적용:", text_tokens, '\n')
print("불용어 제거 적용:",tokens_without_sw)
```

- `nltk.download('stopwords')`: 불용어 목록 자료를 받는다.
- `stopwords.words('english')`: 영어 불용어 목록.
- `[word for word in text_tokens if not word in ...]`: 목록에 없는 단어만 남긴다.

**▼ 출력값**
```
불용어 제거 미적용: ['One', 'of', 'the', 'first', 'things', 'that', 'we', 'ask', 'ourselves', 'is', 'what', 'are', 'the', 'pros', 'and', 'cons', 'of', 'any', 'task',...

불용어 제거 적용: ['One', 'first', 'things', 'ask', 'pros', 'cons', 'task', 'perform', '.']
```

---
다음: [06-stemming.md](06-stemming.md)
