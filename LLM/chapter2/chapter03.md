# 2-4 특수 문맥 토큰 추가하기

> 출처: 공식 예제 `ch02/01_main-chapter-code/ch02.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- 어휘사전에 없는 단어를 만나면 `SimpleTokenizerV1`은 오류가 납니다.
- 그래서 특수 토큰 두 개를 어휘사전에 추가합니다.

| 특수 토큰 | 뜻 |
|---|---|
| `<\|unk\|>` | 어휘사전에 없는(unknown) 단어 |
| `<\|endoftext\|>` | 서로 다른 문서 사이의 경계. GPT-2도 이 토큰을 씁니다. |

- 참고로 GPT-2는 `<|unk|>`를 쓰지 않고, 모르는 단어는 BPE로 쪼갭니다(2-5).

## 준비

- 추가 설치 없음.
- [chapter01.md](chapter01.md)의 [셀 4]·[셀 8], [chapter02.md](chapter02.md)의 [셀 2]·[셀 4]를 먼저 실행해야 합니다.

---

## [셀 1] 모르는 단어가 있을 때 오류 확인

```python
tokenizer = SimpleTokenizerV1(vocab)

text = "Hello, do you like tea. Is this-- a test?"

tokenizer.encode(text)
```

| 코드 | 하는 일 |
|---|---|
| `tokenizer.encode(text)` | "Hello"가 소설에 없는 단어라서 일부러 오류를 내는 셀입니다. |

```
KeyError                                  Traceback (most recent call last)
...
---> 12         ids = [self.str_to_int[s] for s in preprocessed]
...
KeyError: 'Hello'
```

> 오류가 나는 것이 정상입니다. 다음 셀로 넘어갑니다.

## [셀 2] 특수 토큰을 넣어 어휘사전 다시 만들기

```python
all_tokens = sorted(list(set(preprocessed)))
all_tokens.extend(["<|endoftext|>", "<|unk|>"])

vocab = {token:integer for integer,token in enumerate(all_tokens)}
```

| 코드 | 하는 일 |
|---|---|
| `all_tokens.extend([...])` | 정렬된 토큰 목록 맨 뒤에 특수 토큰 두 개를 붙입니다. |
| `vocab = {...}` | 앞에서 만든 `vocab`을 덮어씁니다. |

출력 없음.

## [셀 3] 어휘사전 크기 확인

```python
len(vocab.items())
```

```
1132
```

> 1130개에 특수 토큰 2개가 늘었습니다.

## [셀 4] 어휘사전 끝부분 보기

```python
for i, item in enumerate(list(vocab.items())[-5:]):
    print(item)
```

| 코드 | 하는 일 |
|---|---|
| `list(vocab.items())[-5:]` | 마지막 5개 항목만 꺼냅니다. |

```
('younger', 1127)
('your', 1128)
('yourself', 1129)
('<|endoftext|>', 1130)
('<|unk|>', 1131)
```

## [셀 5] 토크나이저 클래스 SimpleTokenizerV2

```python
class SimpleTokenizerV2:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = { i:s for s,i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        preprocessed = [
            item if item in self.str_to_int
            else "<|unk|>" for item in preprocessed
        ]

        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        # 구둣점 문자 앞의 공백을 삭제합니다.
        text = re.sub(r'\s+([,.:;?!"()\'])', r'\1', text)
        return text
```

| 코드 | 하는 일 |
|---|---|
| `item if item in self.str_to_int else "<\|unk\|>"` | V1과 달라진 부분입니다. 어휘사전에 없는 토큰을 `<\|unk\|>`로 바꿔서 오류를 막습니다. |
| `re.sub(r'\s+([,.:;?!"()\'])', ...)` | V1보다 `:`와 `;` 앞의 공백도 지웁니다. |

출력 없음.

## [셀 6] 두 문장을 `<|endoftext|>`로 잇기

```python
tokenizer = SimpleTokenizerV2(vocab)

text1 = "Hello, do you like tea?"
text2 = "In the sunlit terraces of the palace."

text = " <|endoftext|> ".join((text1, text2))

print(text)
```

| 코드 | 하는 일 |
|---|---|
| `" <\|endoftext\|> ".join(...)` | 두 문장 사이에 특수 토큰을 끼워 하나의 문자열로 만듭니다. |

```
Hello, do you like tea? <|endoftext|> In the sunlit terraces of the palace.
```

## [셀 7] 인코딩

```python
tokenizer.encode(text)
```

```
[1131, 5, 355, 1126, 628, 975, 10, 1130, 55, 988, 956, 984, 722, 988, 1131, 7]
```

> "Hello"와 "palace"가 어휘사전에 없어서 1131(`<|unk|>`)이 됐고, 1130은 `<|endoftext|>`입니다.

## [셀 8] 인코딩 후 디코딩

```python
tokenizer.decode(tokenizer.encode(text))
```

```
'<|unk|>, do you like tea? <|endoftext|> In the sunlit terraces of the <|unk|>.'
```

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| [셀 1]에서 `KeyError: 'Hello'` | 의도된 오류입니다. V1의 한계를 보여 주는 셀입니다. |
| `<\|endoftext\|>`가 쪼개지지 않는 이유 | 정규식의 구두점 목록에 `<`, `\|`, `>`가 없어서 공백 사이의 한 덩어리로 남고, 어휘사전에 그대로 있으므로 1130이 됩니다. |
| 디코딩해도 원래 단어("Hello")가 돌아오지 않음 | `<\|unk\|>`로 바꾸는 순간 원래 단어 정보는 사라집니다. 이 문제를 2-5의 BPE가 해결합니다. |
| `NameError: name 'SimpleTokenizerV1' is not defined` | [chapter02.md](chapter02.md)의 [셀 4]를 먼저 실행합니다. |
