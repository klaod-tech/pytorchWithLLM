# 5-3-2 탑-k 샘플링

> 출처: 공식 예제 `ch05/01_main-chapter-code/ch05.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- 높은 온도는 다양성을 주지만 "pizza" 같은 엉뚱한 토큰도 뽑힙니다.
- **탑-k 샘플링**: 로짓이 큰 **상위 k개 토큰만 남기고** 나머지는 `-inf`로 바꿉니다. 소프트맥스 후 나머지 확률은 0이 되어 절대 뽑히지 않습니다.
- 탑-k와 온도 스케일링을 함께 쓰면 "다양하지만 말이 되는" 텍스트를 만들 수 있습니다.

## 준비

- 추가 설치 없음.
- [chapter05.md](chapter05.md)의 [셀 2](`next_token_logits`)를 먼저 실행해야 합니다.

---

## [셀 1] 상위 3개 로짓 찾기

```python
top_k = 3
top_logits, top_pos = torch.topk(next_token_logits, top_k)

print("탑-k 로짓:", top_logits)
print("탑-k 위치:", top_pos)
```

| 코드 | 하는 일 |
|---|---|
| `torch.topk(next_token_logits, 3)` | 가장 큰 값 3개와 그 위치(토큰 ID)를 큰 순서대로 돌려줍니다. |

```
탑-k 로짓: tensor([6.7500, 6.2800, 4.5100])
탑-k 위치: tensor([3, 7, 0])
```

> 3은 "forward", 7은 "toward", 0은 "closer"입니다.

## [셀 2] 나머지를 -inf로 바꾸기

```python
new_logits = torch.where(
    condition=next_token_logits < top_logits[-1],
    input=torch.tensor(float("-inf")),
    other=next_token_logits
)

print(new_logits)
```

| 코드 | 하는 일 |
|---|---|
| `top_logits[-1]` | 상위 3개 중 가장 작은 값(4.51)입니다. 이보다 작으면 탈락입니다. |
| `torch.where(condition, input, other)` | 조건이 참인 자리는 `input`(-inf), 거짓인 자리는 `other`(원래 로짓)로 채웁니다. |

```
tensor([4.5100,   -inf,   -inf, 6.7500,   -inf,   -inf,   -inf, 6.2800,   -inf])
```

## [셀 3] 소프트맥스

```python
topk_probas = torch.softmax(new_logits, dim=0)
print(topk_probas)
```

| 코드 | 하는 일 |
|---|---|
| `torch.softmax(new_logits, dim=0)` | `-inf` 자리는 확률 0이 되고, 남은 3개의 합이 1이 됩니다. |

```
tensor([0.0615, 0.0000, 0.0000, 0.5775, 0.0000, 0.0000, 0.0000, 0.3610, 0.0000])
```

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| `float("-inf")`를 쓰는 이유 | e^(-inf) = 0이라 소프트맥스 후 확률이 정확히 0이 됩니다. 0을 넣으면 e^0 = 1이라 여전히 확률이 남습니다. |
| `RuntimeError: selected index k out of range` | `top_k`가 어휘 수보다 큽니다. 이 예시는 단어가 9개라 `top_k`는 9 이하여야 합니다. |
