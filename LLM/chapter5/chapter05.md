# 5-3-1 온도 스케일링

> 출처: 공식 예제 `ch05/01_main-chapter-code/ch05.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- `generate_text_simple`은 항상 확률 1등(`argmax`)을 고르므로 같은 입력이면 **항상 같은 문장**이 나옵니다.
- 대신 확률 분포에서 **샘플링**(`torch.multinomial`)하면 다양한 문장이 나옵니다.
- **온도 스케일링**: 로짓을 온도 T로 나눈 뒤 소프트맥스를 적용합니다.

| 온도 | 분포 | 결과 |
|---|---|---|
| T < 1 (예: 0.1) | 뾰족해짐 | 거의 항상 1등 토큰 (argmax에 가까움) |
| T = 1 | 원래 분포 | |
| T > 1 (예: 5) | 평평해짐 | 다양하지만 엉뚱한 토큰도 자주 나옴 |

## 준비

- 추가 설치 없음.
- [chapter04.md](chapter04.md)의 [셀 2](훈련한 `model`)와 [셀 3](`import matplotlib.pyplot as plt`)을 먼저 실행해야 합니다.
- [셀 1]은 책의 5-3 도입부 코드이고, [셀 2]부터가 5-3-1입니다.

---

## [셀 1] (5-3 도입) 훈련한 모델로 그리디 생성

```python
# NEW: 이후 코드의 결과를 책과 일치하도록 만들기 위해 CPU를 사용합니다.
inference_device = torch.device("cpu")

model.to(inference_device)
model.eval()

tokenizer = tiktoken.get_encoding("gpt2")

token_ids = generate_text_simple(
    model=model,
    idx=text_to_token_ids("Every effort moves you", tokenizer).to(inference_device),
    max_new_tokens=25,
    context_size=GPT_CONFIG_124M["context_length"]
)

print("출력 텍스트:\n", token_ids_to_text(token_ids, tokenizer))
```

| 코드 | 하는 일 |
|---|---|
| `inference_device = torch.device("cpu")` | 생성은 계산량이 적어서 CPU로 충분합니다. 결과를 책과 맞추려고 CPU로 고정합니다. |
| `model.eval()` | 드롭아웃을 끕니다. |
| `max_new_tokens=25` | 토큰 25개를 생성합니다. |

```
출력 텍스트:
 Every effort moves you?"

"Yes--quite insensible to the irony. She wanted him vindicated--and by me!"
```

> 몇 번을 실행해도 같은 문장이 나옵니다. CPU로 훈련했다면 문장이 조금 다를 수 있습니다.

## [셀 2] 작은 어휘사전으로 다음 토큰 고르기 (argmax)

```python
vocab = {
    "closer": 0,
    "every": 1,
    "effort": 2,
    "forward": 3,
    "inches": 4,
    "moves": 5,
    "pizza": 6,
    "toward": 7,
    "you": 8,
}

inverse_vocab = {v: k for k, v in vocab.items()}

# 입력이 "every effort moves you"이고
# LLM이 다음 토큰을 위해 아래와 같은 로짓을 반환했다고 가정해 보죠.
next_token_logits = torch.tensor(
    [4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79]
)

probas = torch.softmax(next_token_logits, dim=0)
next_token_id = torch.argmax(probas).item()

# 생성될 토큰은 다음과 같습니다.
print(inverse_vocab[next_token_id])
```

| 코드 | 하는 일 |
|---|---|
| `vocab`, `inverse_vocab` | 단어 9개짜리 예시 어휘사전과, ID → 단어 방향 사전입니다. |
| `next_token_logits` | 모델이 낸 로짓이라고 가정한 값입니다. |
| `torch.argmax(probas).item()` | 확률 1등 토큰 ID(3, "forward")를 고릅니다. |

```
forward
```

## [셀 3] 확률 분포에서 샘플링

```python
torch.manual_seed(123)
next_token_id = torch.multinomial(probas, num_samples=1).item()
print(inverse_vocab[next_token_id])
```

| 코드 | 하는 일 |
|---|---|
| `torch.multinomial(probas, num_samples=1)` | 확률에 비례해 토큰 하나를 뽑습니다. 확률이 높을수록 잘 뽑히지만 항상 1등은 아닙니다. |

```
forward
```

## [셀 4] 1,000번 샘플링해서 빈도 세기

```python
def print_sampled_tokens(probas):
    torch.manual_seed(123) # 재현가능성을 위한 랜덤 시드
    sample = [torch.multinomial(probas, num_samples=1).item() for i in range(1_000)]
    sampled_ids = torch.bincount(torch.tensor(sample), minlength=len(probas))
    for i, freq in enumerate(sampled_ids):
        print(f"{freq} x {inverse_vocab[i]}")

print_sampled_tokens(probas)
```

| 코드 | 하는 일 |
|---|---|
| `range(1_000)` | 1,000번 뽑습니다. `_`는 숫자를 읽기 쉽게 하는 구분자입니다. |
| `torch.bincount(..., minlength=len(probas))` | 토큰 ID별로 몇 번 뽑혔는지 셉니다. 한 번도 안 뽑힌 토큰도 0으로 나오게 합니다. |

```
73 x closer
0 x every
0 x effort
582 x forward
2 x inches
0 x moves
0 x pizza
343 x toward
0 x you
```

## [셀 5] 온도별 확률 계산

```python
def softmax_with_temperature(logits, temperature):
    scaled_logits = logits / temperature
    return torch.softmax(scaled_logits, dim=0)

# 온도 값
temperatures = [1, 0.1, 5]  # 원본, 낮은 온도, 높은 온도

# 스케일을 조정한 확률 계산
scaled_probas = [softmax_with_temperature(next_token_logits, T) for T in temperatures]
```

| 코드 | 하는 일 |
|---|---|
| `logits / temperature` | 온도로 나눕니다. 작은 온도는 차이를 키우고, 큰 온도는 차이를 줄입니다. |
| `scaled_probas` | 온도 1, 0.1, 5일 때의 확률 분포 3개가 담깁니다. |

출력 없음.

## [셀 6] 온도별 분포 그래프

```python
# 그래프 그리기
x = torch.arange(len(vocab))
bar_width = 0.15

fig, ax = plt.subplots(figsize=(5, 3))
for i, T in enumerate(temperatures):
    rects = ax.bar(x + i * bar_width, scaled_probas[i], bar_width, label=f'Temperature = {T}')

ax.set_ylabel('Probability')
ax.set_xticks(x)
ax.set_xticklabels(vocab.keys(), rotation=90)
ax.legend()

plt.tight_layout()
plt.savefig("temperature-plot.pdf")
plt.show()
```

| 코드 | 하는 일 |
|---|---|
| `ax.bar(x + i * bar_width, ...)` | 단어마다 온도 3개의 막대를 옆으로 나란히 그립니다. |
| `plt.savefig("temperature-plot.pdf")` | 노트북 폴더에 그래프를 저장합니다. |

> 막대그래프 1개가 나옵니다. 실행 결과는 직접 확인합니다. 온도 0.1은 "forward" 하나만 우뚝 솟고, 온도 5는 고르게 퍼집니다.

## [셀 7] 낮은 온도(0.1)에서 샘플링

```python
print_sampled_tokens(scaled_probas[1])
```

```
0 x closer
0 x every
0 x effort
985 x forward
0 x inches
0 x moves
0 x pizza
15 x toward
0 x you
```

## [셀 8] 높은 온도(5)에서 샘플링

```python
print_sampled_tokens(scaled_probas[2])
```

```
165 x closer
75 x every
42 x effort
239 x forward
71 x inches
46 x moves
32 x pizza
227 x toward
103 x you
```

> "every effort moves you pizza" 같은 엉뚱한 문장이 1,000번 중 32번 나옵니다.

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| [셀 1] 이후 모델이 CPU에 있음 | 의도된 것입니다. 이후 5-3, 5-4 코드는 CPU 기준입니다. 실습 환경은 원래 CPU라 차이가 없습니다. |
| `vocab`, `probas`, `x` 덮어쓰기 | 이전 절의 같은 이름 변수를 예시 값으로 덮어씁니다. 이전 셀을 다시 실행하려면 순서에 주의합니다. |
| 온도 0을 넣으면 | 0으로 나누게 되어 오류 또는 `nan`이 납니다. 온도는 0보다 커야 합니다(5-3-3의 `generate`는 0이면 argmax를 씀). |
| 샘플링 결과가 문서와 다름 | `torch.manual_seed(123)`을 다시 실행했는지 확인합니다. [셀 4]의 함수는 안에서 시드를 설정합니다. |
