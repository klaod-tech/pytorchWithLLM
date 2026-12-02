# 5-1-2 텍스트 생성 손실 계산하기: 크로스 엔트로피와 혼잡도

> 출처: 공식 예제 `ch05/01_main-chapter-code/ch05.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- 모델이 생성한 텍스트가 얼마나 좋은지 숫자로 재야 훈련할 수 있습니다.
- 정답(타깃) 토큰에 모델이 준 **확률**을 보고, 그 확률이 1에 가까워지도록 훈련합니다.

| 단계 | 계산 | 이 예시의 값 |
|---|---|---|
| 1 | 로짓 → 소프트맥스 → 확률 | |
| 2 | 타깃 토큰 위치의 확률만 꺼냄 | 1e-05 정도 |
| 3 | 로그 → 평균 | -10.7940 |
| 4 | 부호를 뒤집음 = **크로스 엔트로피 손실** | 10.7940 |
| 5 | e^손실 = **혼잡도(perplexity)** | 약 48,726 |

- 혼잡도는 "모델이 매 단계 몇 개의 후보 중에서 헷갈리는가"로 읽을 수 있습니다. 낮을수록 좋습니다.

## 준비

- 추가 설치 없음.
- [chapter01.md](chapter01.md)의 [셀 2](`model`)·[셀 3](`tokenizer`, `token_ids_to_text`)을 먼저 실행해야 합니다.

---

## [셀 1] 입력과 타깃 예시

```python
inputs = torch.tensor([[16833, 3626, 6100],   # ["every effort moves",
                       [40,    1107, 588]])   #  "I really like"]

targets = torch.tensor([[3626, 6100, 345  ],  # [" effort moves you",
                        [1107,  588, 11311]]) #  " really like chocolate"]
```

| 코드 | 하는 일 |
|---|---|
| `inputs` | 토큰 3개짜리 문장 2개입니다. |
| `targets` | 입력을 한 칸 민 것으로, 각 위치에서 맞혀야 할 다음 토큰입니다. |

출력 없음.

## [셀 2] 로짓을 확률로 바꾸기

```python
with torch.no_grad():
    logits = model(inputs)

probas = torch.softmax(logits, dim=-1) # 어휘 사전의 각 토큰에 대한 확률
print(probas.shape) # 크기: (batch_size, num_tokens, vocab_size)
```

| 코드 | 하는 일 |
|---|---|
| `torch.softmax(logits, dim=-1)` | 토큰 위치마다 50257개 점수를 합이 1인 확률로 바꿉니다. |

```
torch.Size([2, 3, 50257])
```

## [셀 3] 가장 확률 높은 토큰 ID

```python
token_ids = torch.argmax(probas, dim=-1, keepdim=True)
print("토큰 ID:\n", token_ids)
```

| 코드 | 하는 일 |
|---|---|
| `torch.argmax(probas, dim=-1, keepdim=True)` | 위치마다 확률이 가장 높은 토큰 ID를 고릅니다. 모양은 `[2, 3, 1]`입니다. |

```
토큰 ID:
 tensor([[[16657],
         [  339],
         [42826]],

        [[49906],
         [29669],
         [41751]]])
```

## [셀 4] 타깃과 예측 비교

```python
print(f"첫 번째 샘플의 타깃: {token_ids_to_text(targets[0], tokenizer)}")
print(f"첫 번째 샘플의 타깃: {token_ids_to_text(token_ids[0].flatten(), tokenizer)}")
```

| 코드 | 하는 일 |
|---|---|
| 첫 번째 줄 | 정답(타깃) 텍스트입니다. |
| 두 번째 줄 | 모델이 예측한 텍스트입니다. 노트북의 출력 문구가 "타깃"으로 되어 있지만 실제로는 **예측(출력)**입니다. |
| `token_ids[0].flatten()` | `[3, 1]`을 `[3]`으로 펴서 디코딩합니다. |

```
첫 번째 샘플의 타깃:  effort moves you
첫 번째 샘플의 타깃:  Armed heNetflix
```

## [셀 5] 타깃 토큰의 확률 꺼내기

```python
text_idx = 0
target_probas_1 = probas[text_idx, [0, 1, 2], targets[text_idx]] # [2, 3, 50257]
print("텍스트 1:", target_probas_1)

text_idx = 1
target_probas_2 = probas[text_idx, [0, 1, 2], targets[text_idx]]
print("텍스트 2:", target_probas_2)
```

| 코드 | 하는 일 |
|---|---|
| `probas[0, [0, 1, 2], targets[0]]` | 첫 번째 문장의 위치 0, 1, 2에서 각각 정답 토큰의 확률만 꺼냅니다(팬시 인덱싱). |

```
텍스트 1: tensor([7.4540e-05, 3.1061e-05, 1.1563e-05])
텍스트 2: tensor([1.0337e-05, 5.6776e-05, 4.7559e-06])
```

> 50257개 중 하나를 고르는 상황에서 무작위(약 2e-05)와 비슷한 수준입니다.

## [셀 6] 로그 확률

```python
# 토큰 확률의 로그를 계산합니다.
log_probas = torch.log(torch.cat((target_probas_1, target_probas_2)))
print(log_probas)
```

| 코드 | 하는 일 |
|---|---|
| `torch.cat((...))` | 두 문장의 확률 6개를 하나로 잇습니다. |
| `torch.log(...)` | 로그를 씌웁니다. 확률을 직접 다루는 것보다 최적화가 쉽습니다. |

```
tensor([ -9.5042, -10.3796, -11.3677, -11.4798,  -9.7764, -12.2561])
```

## [셀 7] 평균 로그 확률

```python
# 각 토큰에 대한 평균 확률을 계산합니다.
avg_log_probas = torch.mean(log_probas)
print(avg_log_probas)
```

```
tensor(-10.7940)
```

> 로그 확률의 최댓값은 0(확률 1)입니다. 이 값을 0에 가깝게 키우는 것이 목표입니다.

## [셀 8] 음의 평균 로그 확률 = 크로스 엔트로피

```python
neg_avg_log_probas = avg_log_probas * -1
print(neg_avg_log_probas)
```

| 코드 | 하는 일 |
|---|---|
| `* -1` | 딥러닝은 보통 "최소화"를 하므로 부호를 뒤집습니다. 이 값이 크로스 엔트로피 손실입니다. |

```
tensor(10.7940)
```

## [셀 9] 로짓과 타깃 모양 확인

```python
# 로짓의 크기는 (batch_size, num_tokens, vocab_size)입니다.
print("로짓 크기:", logits.shape)

# 타깃의 크기는 (batch_size, num_tokens)입니다.
print("타깃 크기:", targets.shape)
```

```
로짓 크기: torch.Size([2, 3, 50257])
타깃 크기: torch.Size([2, 3])
```

## [셀 10] 배치 차원 펼치기

```python
logits_flat = logits.flatten(0, 1)
targets_flat = targets.flatten()

print("펼친 로짓:", logits_flat.shape)
print("펼친 타깃:", targets_flat.shape)
```

| 코드 | 하는 일 |
|---|---|
| `logits.flatten(0, 1)` | 0번(배치)과 1번(토큰) 차원을 합쳐 `[6, 50257]`로 만듭니다. |
| `targets.flatten()` | `[2, 3]`을 `[6]`으로 폅니다. `cross_entropy`가 이 모양을 요구합니다. |

```
펼친 로짓: torch.Size([6, 50257])
펼친 타깃: torch.Size([6])
```

## [셀 11] 파이토치 cross_entropy

```python
loss = torch.nn.functional.cross_entropy(logits_flat, targets_flat)
print(loss)
```

| 코드 | 하는 일 |
|---|---|
| `cross_entropy(logits_flat, targets_flat)` | 소프트맥스 → 타깃 확률 → 로그 → 평균 → 부호 반전을 한 번에 합니다. [셀 8]과 같은 값입니다. |

```
tensor(10.7940)
```

## [셀 12] 혼잡도

```python
perplexity = torch.exp(loss)
print(perplexity)
```

| 코드 | 하는 일 |
|---|---|
| `torch.exp(loss)` | e^10.794 ≈ 48,726. 모델이 약 4만 8천 개 후보 사이에서 헷갈린다는 뜻입니다. |

```
tensor(48725.8203)
```

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| [셀 4]의 두 줄이 모두 "타깃"으로 나옴 | 노트북 코드의 문구 그대로입니다. 두 번째 줄은 모델의 예측입니다. 코드는 바꾸지 않았습니다. |
| `cross_entropy`에 로짓을 그대로 넣는 이유 | 함수 안에서 소프트맥스를 하므로 확률(`probas`)이 아니라 **로짓**을 넣어야 합니다. |
| `RuntimeError: Expected target size ...` | 로짓·타깃을 펼치지 않고 넣었습니다. [셀 10]처럼 `flatten`합니다. |
| 손실 값이 문서와 조금 다름 | 5-1-1 [셀 2]의 초기 가중치가 환경에 따라 달라질 수 있어서입니다. 약 10.8 근처면 정상입니다. |
