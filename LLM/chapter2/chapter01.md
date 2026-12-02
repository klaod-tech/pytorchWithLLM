# 2-2 텍스트 토큰화하기

> 출처: 공식 예제 `ch02/01_main-chapter-code/ch02.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- **토큰화**: 텍스트를 단어와 구두점 같은 작은 단위(토큰)로 나누는 일입니다.
- 이 절에서는 정규 표현식(`re.split`)으로 공백과 구두점을 기준으로 직접 나눠 봅니다.
- 연습 텍스트는 이디스 워튼의 단편 소설 *The Verdict*(`the-verdict.txt`)입니다.

## 준비

- 추가 설치 없음. `the-verdict.txt`는 예제 폴더 `ch02/01_main-chapter-code/`에 이미 들어 있습니다.
- 노트북은 `ch02/01_main-chapter-code/` 폴더 안에 만듭니다.
- 공식 노트북 맨 앞의 `!pip install tiktoken` 셀은 세팅 문서에서 이미 설치했으므로 옮기지 않아도 됩니다.

---

## [셀 1] 라이브러리 버전 확인 (노트북 맨 앞 셀)

```python
from importlib.metadata import version

print("파이토치 버전:", version("torch"))
print("tiktoken 버전:", version("tiktoken"))
```

| 코드 | 하는 일 |
|---|---|
| `version("torch")` | 설치된 패키지 버전을 문자열로 돌려줍니다. import하지 않아도 확인할 수 있습니다. |

```
파이토치 버전: 2.11.0+cpu
tiktoken 버전: 0.13.0
```

> 버전 숫자는 설치한 시점에 따라 다릅니다.

## [셀 2] 소설 파일이 없으면 내려받기

```python
import os
import requests

if not os.path.exists("the-verdict.txt"):
    url = (
        "https://raw.githubusercontent.com/rasbt/"
        "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
        "the-verdict.txt"
    )
    file_path = "the-verdict.txt"

    response = requests.get(url, timeout=30)
    response.raise_for_status()
    with open(file_path, "wb") as f:
        f.write(response.content)


# 책에서는 다음 코드를 사용했지만 VPN을 사용하는 경우 urllib가 문제를 일으킬 수 있습니다.
# 따라서 더 안정적인 `requests` 패키지를 사용합니다.

"""
import os
import urllib.request

if not os.path.exists("the-verdict.txt"):
    url = ("https://raw.githubusercontent.com/rasbt/"
           "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
           "the-verdict.txt")
    file_path = "the-verdict.txt"
    urllib.request.urlretrieve(url, file_path)
"""
```

| 코드 | 하는 일 |
|---|---|
| `os.path.exists("the-verdict.txt")` | 현재 폴더에 파일이 이미 있으면 내려받기를 건너뜁니다. |
| `requests.get(url, timeout=30)` | 원저자 저장소에서 파일을 내려받습니다. 30초 안에 응답이 없으면 오류를 냅니다. |
| `response.raise_for_status()` | 내려받기가 실패(404 등)하면 바로 오류를 냅니다. |
| `"""..."""` 부분 | 책에 실린 `urllib` 방식 코드를 문자열로 남겨 둔 것입니다. 실행되지 않습니다. |

```
'\nimport os\nimport urllib.request\n\nif not os.path.exists("the-verdict.txt"):\n    url = ("https://raw.githubusercontent.com/rasbt/"\n           "LLMs-from-scratch/main/ch02/01_main-chapter-code/"\n           "the-verdict.txt")\n    file_path = "the-verdict.txt"\n    urllib.request.urlretrieve(url, file_path)\n'
```

> 셀의 마지막 줄이 문자열이라 주피터가 그 문자열을 그대로 보여 준 것입니다. 오류가 아닙니다.

## [셀 3] 소설 파일 읽기

```python
with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

print("총 문자 개수:", len(raw_text))
print(raw_text[:99])
```

| 코드 | 하는 일 |
|---|---|
| `encoding="utf-8"` | 윈도에서 기본 인코딩(cp949)으로 읽다가 생기는 오류를 막습니다. |
| `raw_text[:99]` | 앞 99글자만 보여 줍니다. |

```
총 문자 개수: 20479
I HAD always thought Jack Gisburn rather a cheap genius--though a good fellow enough--so it was no 
```

## [셀 4] 공백 기준으로 나누기

```python
import re

text = "Hello, world. This, is a test."
result = re.split(r'(\s)', text)

print(result)
```

| 코드 | 하는 일 |
|---|---|
| `re.split(r'(\s)', text)` | 공백 문자(`\s`)에서 자릅니다. 괄호로 묶었기 때문에 공백 자체도 결과에 남습니다. |

```
['Hello,', ' ', 'world.', ' ', 'This,', ' ', 'is', ' ', 'a', ' ', 'test.']
```

## [셀 5] 쉼표와 마침표도 나누기

```python
result = re.split(r'([,.]|\s)', text)

print(result)
```

| 코드 | 하는 일 |
|---|---|
| `([,.]\|\s)` | 쉼표·마침표·공백 중 하나에서 자릅니다. |

```
['Hello', ',', '', ' ', 'world', '.', '', ' ', 'This', ',', '', ' ', 'is', ' ', 'a', ' ', 'test', '.', '']
```

## [셀 6] 빈 문자열과 공백 빼기

```python
# 각 항목에서 공백을 삭제하고 빈 문자열을 제외합니다.
result = [item for item in result if item.strip()]
print(result)
```

| 코드 | 하는 일 |
|---|---|
| `if item.strip()` | 앞뒤 공백을 지웠을 때 아무것도 남지 않는 항목(`''`, `' '`)을 버립니다. |

```
['Hello', ',', 'world', '.', 'This', ',', 'is', 'a', 'test', '.']
```

## [셀 7] 다른 구두점까지 처리하기

```python
text = "Hello, world. Is this-- a test?"

result = re.split(r'([,.:;?_!"()\']|--|\s)', text)
result = [item.strip() for item in result if item.strip()]
print(result)
```

| 코드 | 하는 일 |
|---|---|
| `[,.:;?_!"()\']` | 쉼표, 마침표, 콜론, 세미콜론, 물음표, 밑줄, 느낌표, 큰따옴표, 괄호, 작은따옴표에서 자릅니다. |
| `--` | 대시 두 개도 하나의 토큰으로 떼어 냅니다. |
| `item.strip() for item ...` | 남은 항목의 앞뒤 공백을 지운 값을 담습니다. |

```
['Hello', ',', 'world', '.', 'Is', 'this', '--', 'a', 'test', '?']
```

## [셀 8] 소설 전체 토큰화

```python
preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
preprocessed = [item.strip() for item in preprocessed if item.strip()]
print(preprocessed[:30])
```

| 코드 | 하는 일 |
|---|---|
| `re.split(..., raw_text)` | [셀 7]과 같은 규칙을 [셀 3]에서 읽은 소설 전체에 적용합니다. |
| `preprocessed[:30]` | 앞 30개 토큰만 보여 줍니다. |

```
['I', 'HAD', 'always', 'thought', 'Jack', 'Gisburn', 'rather', 'a', 'cheap', 'genius', '--', 'though', 'a', 'good', 'fellow', 'enough', '--', 'so', 'it', 'was', 'no', 'great', 'surprise', 'to', 'me', 'to', 'hear', 'that', ',', 'in']
```

## [셀 9] 전체 토큰 개수

```python
print(len(preprocessed))
```

```
4690
```

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| `FileNotFoundError: the-verdict.txt` | 노트북이 `ch02/01_main-chapter-code/` 폴더 밖에 있습니다. 노트북을 그 폴더로 옮기거나 [셀 2]를 실행해 내려받습니다. |
| `UnicodeDecodeError` | `open()`에 `encoding="utf-8"`을 빠뜨렸습니다. |
| [셀 5] 결과에 `''`가 섞임 | 정상입니다. 구두점과 공백이 붙어 있으면 그 사이에 빈 문자열이 생기고, [셀 6]에서 지웁니다. |
| `re.split(r'(\s)')`와 `re.split(r'\s')`의 차이 | 괄호(캡처 그룹)가 있으면 자른 기준 문자도 결과에 남고, 없으면 버려집니다. |
