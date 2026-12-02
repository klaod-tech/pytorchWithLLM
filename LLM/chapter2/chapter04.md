# 2-5 바이트 페어 인코딩

> 출처: 공식 예제 `ch02/01_main-chapter-code/ch02.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- GPT-2는 **바이트 페어 인코딩(BPE)** 토크나이저를 씁니다. 어휘사전 크기는 50,257개입니다.
- 어휘사전에 없는 단어는 더 작은 부분단어나 글자로 쪼개서 처리하므로 `<|unk|>`가 필요 없습니다.
- 직접 구현하지 않고 OpenAI의 `tiktoken` 라이브러리를 씁니다.

## 준비

- 추가 설치 없음(`tiktoken`은 세팅 문서 공통 설치에 포함).
- tiktoken 어휘 파일은 세팅 문서 공통-4의 14번에서 미리 내려받았습니다. 안 했다면 [셀 1]을 실행할 때 인터넷이 필요합니다.

---

## [셀 1] GPT-2 토크나이저 불러오기

```python
import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")
```

| 코드 | 하는 일 |
|---|---|
| `tiktoken.get_encoding("gpt2")` | GPT-2가 쓰던 BPE 토크나이저를 불러옵니다. 앞 절의 `tokenizer` 변수를 덮어씁니다. |

출력 없음.

## [셀 2] 모르는 단어가 섞인 텍스트 인코딩

```python
text = (
    "Hello, do you like tea? <|endoftext|> In the sunlit terraces"
     "of someunknownPlace."
)

integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})

print(integers)
```

| 코드 | 하는 일 |
|---|---|
| `text = ("..." "...")` | 괄호 안에 나란히 쓴 두 문자열은 그대로 이어 붙습니다. |
| `allowed_special={"<\|endoftext\|>"}` | 텍스트 속 `<\|endoftext\|>`를 특수 토큰으로 인정하라고 알려 줍니다. 빠뜨리면 오류가 납니다. |

```
[15496, 11, 466, 345, 588, 8887, 30, 220, 50256, 554, 262, 4252, 18250, 8812, 2114, 1659, 617, 34680, 27271, 13]
```

> 50256이 `<|endoftext|>`입니다. GPT-2 어휘사전의 마지막 번호입니다.

## [셀 3] 특수 토큰 목록 확인

```python
tokenizer.special_tokens_set
```

| 코드 | 하는 일 |
|---|---|
| `special_tokens_set` | 이 토크나이저가 아는 특수 토큰 목록입니다. GPT-2는 하나뿐입니다. |

```
{'<|endoftext|>'}
```

## [셀 4] 모든 특수 토큰 허용

```python
print(tokenizer.encode(text, allowed_special='all'))
```

| 코드 | 하는 일 |
|---|---|
| `allowed_special='all'` | 특수 토큰을 하나하나 쓰지 않고 전부 허용합니다. GPT-2는 특수 토큰이 하나라서 [셀 2]와 결과가 같습니다. |

```
[15496, 11, 466, 345, 588, 8887, 30, 220, 50256, 554, 262, 4252, 18250, 8812, 2114, 1659, 617, 34680, 27271, 13]
```

## [셀 5] 디코딩

```python
strings = tokenizer.decode(integers)

print(strings)
```

| 코드 | 하는 일 |
|---|---|
| `tokenizer.decode(integers)` | 토큰 ID를 다시 텍스트로 바꿉니다. 처음 모르던 단어(`someunknownPlace`)도 원래대로 돌아옵니다. |

```
Hello, do you like tea? <|endoftext|> In the sunlit terracesof someunknownPlace.
```

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| `ValueError: Encountered text corresponding to disallowed special token '<\|endoftext\|>'` | `encode`에 `allowed_special`을 빠뜨렸습니다. |
| 출력에 `terracesof`처럼 붙어 나옴 | 코드 그대로입니다. [셀 2]의 첫 문자열 끝(`terraces`)과 둘째 문자열 앞(`of`) 사이에 공백이 없어서 붙습니다. 오류가 아닙니다. |
| `220`이 무엇인지 | `<\|endoftext\|>` 앞의 공백 하나입니다. BPE는 공백도 토큰에 포함합니다. |
| `ConnectionError` | 어휘 파일을 아직 내려받지 않았습니다. 인터넷 연결 후 다시 실행하거나 세팅 문서 공통-4의 14번을 실행합니다. |
| `SimpleTokenizerV2`와 결과 비교 | V2는 "Hello"를 `<\|unk\|>`로 잃어버렸지만, BPE는 `Hello`를 15496 하나로, `someunknownPlace`는 여러 토큰으로 쪼개서 정보를 잃지 않습니다. 디코딩하면 원문이 그대로 돌아옵니다. |
