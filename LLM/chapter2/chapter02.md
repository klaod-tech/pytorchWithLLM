# 2-3 토큰을 토큰 ID로 변환하기

> 출처: 공식 예제 `ch02/01_main-chapter-code/ch02.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- **어휘사전(vocab)**: 고유한 토큰마다 정수 하나를 붙인 딕셔너리입니다. 이 정수가 **토큰 ID**입니다.
- **인코딩**은 텍스트 → 토큰 ID, **디코딩**은 토큰 ID → 텍스트입니다.
- 두 기능을 묶은 간단한 토크나이저 클래스 `SimpleTokenizerV1`을 만듭니다.

## 준비

- 추가 설치 없음.
- [chapter01.md](chapter01.md)의 [셀 3](`raw_text`), [셀 4](`import re`), [셀 8](`preprocessed`)을 먼저 실행해야 합니다.

---

## [셀 1] 고유 토큰 개수 세기

```python
all_words = sorted(set(preprocessed))
vocab_size = len(all_words)

print(vocab_size)
```

| 코드 | 하는 일 |
|---|---|
| `set(preprocessed)` | 중복 토큰을 없앱니다. |
| `sorted(...)` | 알파벳 순서로 정렬해 리스트로 만듭니다. 구두점과 대문자가 앞에 옵니다. |

```
1130
```

## [셀 2] 어휘사전 만들기

```python
vocab = {token:integer for integer,token in enumerate(all_words)}
```

| 코드 | 하는 일 |
|---|---|
| `enumerate(all_words)` | 정렬된 토큰에 0부터 번호를 붙입니다. |
| `{token:integer ...}` | `{토큰: 번호}` 형태의 딕셔너리를 만듭니다. |

출력 없음.

## [셀 3] 어휘사전 앞부분 보기

```python
for i, item in enumerate(vocab.items()):
    print(item)
    if i >= 50:
        break
```

| 코드 | 하는 일 |
|---|---|
| `if i >= 50: break` | 0번부터 50번까지 51개만 출력하고 멈춥니다. |

```
('!', 0)
('"', 1)
("'", 2)
('(', 3)
(')', 4)
(',', 5)
('--', 6)
('.', 7)
(':', 8)
(';', 9)
('?', 10)
('A', 11)
('Ah', 12)
...
('He', 48)
('Her', 49)
('Hermia', 50)
```

## [셀 4] 토크나이저 클래스 SimpleTokenizerV1

```python
class SimpleTokenizerV1:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i:s for s,i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text) # 'hello,. world'

        preprocessed = [
            item.strip() for item in preprocessed if item.strip()
        ]
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        # 구둣점 문자 앞의 공백을 삭제합니다.
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)
        return text
```

| 코드 | 하는 일 |
|---|---|
| `self.int_to_str = {i:s ...}` | 디코딩용으로 `{번호: 토큰}` 방향의 딕셔너리를 따로 만듭니다. |
| `encode` 안의 `re.split` | 2-2와 같은 규칙으로 토큰화합니다. |
| `self.str_to_int[s]` | 각 토큰을 번호로 바꿉니다. 어휘사전에 없는 토큰이면 `KeyError`가 납니다(2-4에서 다룸). |
| `" ".join(...)` | 토큰 사이를 공백 하나로 이어 붙입니다. |
| `re.sub(r'\s+([,.?!"()\'])', r'\1', text)` | 구두점 앞의 공백을 지웁니다. `\1`은 괄호로 잡은 구두점 자신입니다. |

출력 없음.

## [셀 5] 텍스트를 토큰 ID로 인코딩

```python
tokenizer = SimpleTokenizerV1(vocab)

text = """"It's the last he painted, you know,"
           Mrs. Gisburn said with pardonable pride."""
ids = tokenizer.encode(text)
print(ids)
```

| 코드 | 하는 일 |
|---|---|
| `""""It's ...` | 따옴표 세 개로 여러 줄 문자열을 시작하고, 네 번째 따옴표는 문장 안의 큰따옴표입니다. |
| `tokenizer.encode(text)` | 소설에 나오는 문장이라 모든 토큰이 어휘사전에 있어서 오류 없이 바뀝니다. |

```
[1, 56, 2, 850, 988, 602, 533, 746, 5, 1126, 596, 5, 1, 67, 7, 38, 851, 1108, 754, 793, 7]
```

## [셀 6] 토큰 ID를 텍스트로 디코딩

```python
tokenizer.decode(ids)
```

| 코드 | 하는 일 |
|---|---|
| `tokenizer.decode(ids)` | [셀 5]의 ID 목록을 다시 문장으로 바꿉니다. |

```
'" It\' s the last he painted, you know," Mrs. Gisburn said with pardonable pride.'
```

## [셀 7] 인코딩 후 바로 디코딩

```python
tokenizer.decode(tokenizer.encode(text))
```

```
'" It\' s the last he painted, you know," Mrs. Gisburn said with pardonable pride.'
```

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| `NameError: name 'preprocessed' is not defined` | [chapter01.md](chapter01.md)의 [셀 8]을 먼저 실행합니다. |
| `NameError: name 're' is not defined` | [chapter01.md](chapter01.md)의 [셀 4](`import re`)를 먼저 실행합니다. |
| 디코딩 결과가 원문과 조금 다름 (`It' s`, 줄바꿈 사라짐) | 정상입니다. 토큰화할 때 공백·줄바꿈 정보를 버리고, `decode`는 `'` 뒤의 공백까지는 지우지 않기 때문입니다. |
| [셀 6]·[셀 7] 출력에 따옴표와 `\'`가 붙음 | `print` 없이 마지막 줄 값을 보여 준 것이라 문자열 표기(repr)로 나옵니다. |
