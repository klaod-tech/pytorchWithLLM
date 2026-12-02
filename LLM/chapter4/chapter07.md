# 4-7 텍스트 생성하기

> 출처: 공식 예제 `ch04/01_main-chapter-code/ch04.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- GPT는 **한 번에 토큰 하나씩** 생성합니다. 생성한 토큰을 입력 뒤에 붙여 다시 모델에 넣는 과정을 반복합니다.
- **그리디 디코딩**: 매 단계에서 확률이 가장 높은 토큰(`argmax`)을 고릅니다.

| 단계 | 내용 |
|---|---|
| 1 | 문맥이 너무 길면 마지막 `context_size`개만 남김 |
| 2 | 모델에 넣어 로짓을 얻고 **마지막 위치**의 로짓만 씀 |
| 3 | 소프트맥스 → `argmax`로 다음 토큰 선택 |
| 4 | 선택한 토큰을 입력 뒤에 붙이고 1로 돌아감 |

- 아직 훈련하지 않은 모델이라 의미 없는 단어가 나옵니다. 5장에서 훈련합니다.

## 준비

- 추가 설치 없음.
- [chapter01.md](chapter01.md)의 [셀 4](`tokenizer`), [chapter06.md](chapter06.md)의 [셀 2](`model`)를 먼저 실행해야 합니다.

---

## [셀 1] generate_text_simple 함수

```python
def generate_text_simple(model, idx, max_new_tokens, context_size):
    # idx는 현재 문맥이 담긴 (batch, n_tokens) 크기의 인덱스 배열입니다
    for _ in range(max_new_tokens):

        # 현재 문맥이 모델이 지원하는 문맥 크기를 초과하면 잘라냅니다.
        # 예를 들어, LLM이 5개 토큰만 지원하고 문맥 크기가 10이라면,
        # 마지막 5개 토큰만 문맥으로 사용합니다.
        idx_cond = idx[:, -context_size:]

        # 예측을 만듭니다.
        with torch.no_grad():
            logits = model(idx_cond)

        # 마지막 타임 스텝만 사용하므로
        # (batch, n_token, vocab_size)가 (batch, vocab_size)가 됩니다.
        logits = logits[:, -1, :]

        # 확률을 얻기 위해 소프트맥스를 적용합니다.
        probas = torch.softmax(logits, dim=-1)  # (batch, vocab_size)

        # 가장 높은 확률 값을 가진 항목의 인덱스를 얻습니다.
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)  # (batch, 1)

        # 선택한 인덱스를 현재 시퀀스에 추가합니다.
        idx = torch.cat((idx, idx_next), dim=1)  # (batch, n_tokens+1)

    return idx
```

| 코드 | 하는 일 |
|---|---|
| `idx[:, -context_size:]` | 모든 배치에서 마지막 `context_size`개 토큰만 남깁니다. |
| `with torch.no_grad():` | 생성할 때는 그레이디언트가 필요 없으므로 계산을 끄고 메모리를 아낍니다. |
| `logits[:, -1, :]` | 마지막 토큰 위치의 로짓만 꺼냅니다. 그것이 다음 토큰 예측입니다. |
| `torch.argmax(probas, dim=-1, keepdim=True)` | 가장 높은 확률의 토큰 ID를 `(batch, 1)` 모양으로 얻습니다. |
| `torch.cat((idx, idx_next), dim=1)` | 새 토큰을 시퀀스 끝에 붙입니다. |

출력 없음.

## [셀 2] 시작 문장 인코딩

```python
start_context = "Hello, I am"

encoded = tokenizer.encode(start_context)
print("인코딩된 ID:", encoded)

encoded_tensor = torch.tensor(encoded).unsqueeze(0)
print("encoded_tensor.shape:", encoded_tensor.shape)
```

| 코드 | 하는 일 |
|---|---|
| `torch.tensor(encoded).unsqueeze(0)` | 맨 앞에 배치 차원을 추가해 `[4]`를 `[1, 4]`로 만듭니다. 모델은 배치 입력을 받기 때문입니다. |

```
인코딩된 ID: [15496, 11, 314, 716]
encoded_tensor.shape: torch.Size([1, 4])
```

## [셀 3] 토큰 6개 생성

```python
model.eval() # 드롭아웃 끄기

out = generate_text_simple(
    model=model,
    idx=encoded_tensor,
    max_new_tokens=6,
    context_size=GPT_CONFIG_124M["context_length"]
)

print("출력:", out)
print("출력 길이:", len(out[0]))
```

| 코드 | 하는 일 |
|---|---|
| `model.eval()` | 평가 모드로 바꿔 드롭아웃을 끕니다. 생성 결과가 실행마다 바뀌지 않게 합니다. |
| `max_new_tokens=6` | 새 토큰을 6개 만듭니다. 입력 4개 + 6개 = 10개가 됩니다. |

```
출력: tensor([[15496,    11,   314,   716, 27018, 24086, 47843, 30961, 42348,  7267]])
출력 길이: 10
```

## [셀 4] 텍스트로 디코딩

```python
decoded_text = tokenizer.decode(out.squeeze(0).tolist())
print(decoded_text)
```

| 코드 | 하는 일 |
|---|---|
| `out.squeeze(0)` | 배치 차원을 없앱니다(`[1, 10]` → `[10]`). |
| `.tolist()` | 텐서를 파이썬 리스트로 바꿔 `decode`에 넘깁니다. |

```
Hello, I am Featureiman Byeswickattribute argue
```

> 훈련하지 않은 모델이라 의미 없는 단어가 나옵니다. 생성된 단어는 환경에 따라 다를 수 있습니다.

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| 생성된 단어가 문서와 다름 | 4-6 [셀 2]의 모델 가중치가 운영체제·실행 순서에 따라 달라질 수 있어서입니다. 정상입니다. |
| `model.eval()`을 빼면 | 드롭아웃이 켜져 실행할 때마다 다른 토큰이 나올 수 있습니다. |
| 소프트맥스를 꼭 해야 하는지 | `argmax`는 로짓에 바로 써도 결과가 같습니다. 이해를 돕기 위해 확률로 바꾼 것입니다. |
| 5장에서 이 함수를 다시 쓰는지 | 5장은 `previous_chapters.py`에서 `generate_text_simple`을 불러옵니다. 다시 옮겨 적을 필요는 없습니다. |
