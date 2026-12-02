# 5-3-3 텍스트 생성 함수 수정하기

> 출처: 공식 예제 `ch05/01_main-chapter-code/ch05.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- 4-7의 `generate_text_simple`에 **탑-k**와 **온도 스케일링**을 더한 `generate` 함수를 만듭니다.

| 인자 | 기본값 | 뜻 |
|---|---|---|
| `temperature` | 0.0 | 0이면 예전처럼 argmax(그리디), 0보다 크면 온도 스케일링 후 샘플링 |
| `top_k` | None | 지정하면 상위 k개 토큰만 후보로 남김 |
| `eos_id` | None | 지정한 토큰(예: `<\|endoftext\|>`)이 나오면 생성을 멈춤 |

## 준비

- 추가 설치 없음.
- [chapter05.md](chapter05.md)의 [셀 1](`inference_device`, `tokenizer`, CPU로 옮긴 `model`)을 먼저 실행해야 합니다.

---

## [셀 1] generate 함수

```python
def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):

    # for 루프는 이전과 동일합니다. 로짓을 받아 마지막 타임 스텝만 사용합니다.
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]

        # 탑-k 샘플링으로 로짓을 필터링합니다.
        if top_k is not None:
            # 탑-k 값만 유지합니다.
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(logits < min_val, torch.tensor(float("-inf")).to(logits.device), logits)

        # 온도 스케일링을 적용합니다.
        if temperature > 0.0:
            logits = logits / temperature

            # (책에 없음): mps 장치에서 동일한 결과를 얻기 위해 수치 안정성을 위한 팁
            # 소프트맥스 전에 행의 최댓값을 뺍니다.
            logits = logits - logits.max(dim=-1, keepdim=True).values

            # 소프트맥스 함수를 적용하여 확률을 얻습니다.
            probs = torch.softmax(logits, dim=-1)  # (batch_size, context_len)

            # 분포에서 샘플링합니다.
            idx_next = torch.multinomial(probs, num_samples=1)  # (batch_size, 1)

        # 온도 스케일링을 사용하지 않는 경우 이전처럼 그리디 샘플링을 사용해 다음 토큰을 선택합니다.
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)  # (batch_size, 1)

        if idx_next == eos_id:  # eos_id가 지정되어 있고 EoS 토큰을 만나면 생성을 중단합니다.
            break

        # 이전과 동일하게 샘플링된 인덱스를 현재 시퀀스 뒤에 추가합니다.
        idx = torch.cat((idx, idx_next), dim=1)  # (batch_size, num_tokens+1)

    return idx
```

| 코드 | 하는 일 |
|---|---|
| `torch.topk(logits, top_k)` | 배치마다 상위 k개 로짓을 구합니다. |
| `min_val = top_logits[:, -1]` | k등 로짓 값입니다. 이보다 작은 로짓은 `-inf`로 바꿉니다. |
| `.to(logits.device)` | `-inf` 텐서를 로짓과 같은 장치로 옮깁니다(GPU에서도 동작하게). |
| `logits / temperature` | 온도 스케일링입니다. |
| `logits - logits.max(...)` | 노트북에서 추가한 수치 안정화 코드입니다(책에 없음). 소프트맥스 결과는 같습니다. |
| `torch.multinomial(probs, num_samples=1)` | 확률에 따라 다음 토큰을 뽑습니다. |
| `if idx_next == eos_id: break` | 끝 토큰이 나오면 멈춥니다. |

출력 없음.

## [셀 2] 탑-k 25, 온도 1.4로 생성

```python
torch.manual_seed(123)

token_ids = generate(
    model=model,
    idx=text_to_token_ids("Every effort moves you", tokenizer).to(inference_device),
    max_new_tokens=15,
    context_size=GPT_CONFIG_124M["context_length"],
    top_k=25,
    temperature=1.4
)

print("출력 텍스트:\n", token_ids_to_text(token_ids, tokenizer))
```

| 코드 | 하는 일 |
|---|---|
| `top_k=25` | 상위 25개 토큰 중에서만 고릅니다. |
| `temperature=1.4` | 분포를 조금 평평하게 해서 다양성을 높입니다. |

```
출력 텍스트:
 Every effort moves you?"
His up surprise. And whenever his glory, when by his head
```

> 샘플링이라 5-2에서 훈련한 모델 상태에 따라 문장이 달라집니다. CPU로 훈련했다면 문서와 다를 수 있습니다.

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| 코드 속 주석 `(책에 없음)` | 공식 노트북 코드에 원래 들어 있는 주석입니다. 이 문서에서 추가한 것이 아닙니다. 그대로 옮겨 적습니다. |
| 매번 다른 문장이 나옴 | 샘플링이라 정상입니다. 같은 결과를 원하면 `torch.manual_seed(123)`부터 다시 실행합니다. |
| `RuntimeError: Expected all tensors to be on the same device` | 모델과 입력의 장치가 다릅니다. [chapter05.md](chapter05.md)의 [셀 1]을 다시 실행해 모델을 CPU로 옮깁니다. |
| `eos_id` 비교가 배치 2개 이상에서 오류 | `idx_next == eos_id`는 배치 크기 1을 전제로 합니다. 이 장에서는 배치 1만 씁니다. |
