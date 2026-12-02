# 3-3-1 훈련 가능한 가중치가 없는 간단한 셀프 어텐션 메커니즘

> 출처: 공식 예제 `ch03/01_main-chapter-code/ch03.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- **셀프 어텐션**: 시퀀스의 각 토큰이 같은 시퀀스의 다른 모든 토큰을 얼마나 참고할지 계산해서 **문맥 벡터**를 만듭니다.
- 이 절은 이해를 돕기 위한 단순 버전입니다(훈련 가중치 없음). 두 번째 토큰 "journey"를 쿼리로 삼아 문맥 벡터 하나를 계산합니다.

| 단계 | 계산 | 결과 이름 |
|---|---|---|
| 1 | 쿼리와 각 입력의 점곱 | 어텐션 점수 ω |
| 2 | 점수를 합이 1이 되도록 정규화(소프트맥스) | 어텐션 가중치 α |
| 3 | 가중치로 입력 벡터를 가중합 | 문맥 벡터 z |

## 준비

- 추가 설치 없음.
- 노트북은 `ch03/01_main-chapter-code/` 폴더 안에 새로 만듭니다. 3장은 2장 변수를 쓰지 않습니다.

---

## [셀 1] 파이토치 버전 확인 (노트북 맨 앞 셀)

```python
from importlib.metadata import version

print("파이토치 버전:", version("torch"))
```

```
파이토치 버전: 2.11.0+cpu
```

> 버전 숫자는 설치한 시점에 따라 다릅니다.

## [셀 2] 3차원으로 임베딩된 입력 문장

```python
import torch

inputs = torch.tensor(
  [[0.43, 0.15, 0.89], # Your     (x^1)
   [0.55, 0.87, 0.66], # journey  (x^2)
   [0.57, 0.85, 0.64], # starts   (x^3)
   [0.22, 0.58, 0.33], # with     (x^4)
   [0.77, 0.25, 0.10], # one      (x^5)
   [0.05, 0.80, 0.55]] # step     (x^6)
)
```

| 코드 | 하는 일 |
|---|---|
| `torch.tensor([[...], ...])` | 단어 6개를 각각 3차원 벡터로 나타낸 6×3 텐서입니다. 행이 단어, 열이 임베딩 차원입니다. |

출력 없음.

## [셀 3] 단계 1: 쿼리 x^2에 대한 어텐션 점수

```python
query = inputs[1]  # 두 번째 입력 토큰이 쿼리입니다

attn_scores_2 = torch.empty(inputs.shape[0])
for i, x_i in enumerate(inputs):
    attn_scores_2[i] = torch.dot(x_i, query) # 점곱 (1차원 벡터이므로 전치가 필요 없습니다)

print(attn_scores_2)
```

| 코드 | 하는 일 |
|---|---|
| `inputs[1]` | 두 번째 단어 "journey"를 쿼리로 씁니다. |
| `torch.empty(inputs.shape[0])` | 점수 6개를 담을 빈 텐서를 만듭니다(초깃값은 쓰레기 값). |
| `torch.dot(x_i, query)` | 두 벡터의 점곱입니다. 값이 클수록 두 단어가 비슷하다는 뜻입니다. |

```
tensor([0.9544, 1.4950, 1.4754, 0.8434, 0.7070, 1.0865])
```

## [셀 4] 점곱을 직접 계산해 확인

```python
res = 0.

for idx, element in enumerate(inputs[0]):
    res += inputs[0][idx] * query[idx]

print(res)
print(torch.dot(inputs[0], query))
```

| 코드 | 하는 일 |
|---|---|
| `res += inputs[0][idx] * query[idx]` | 같은 위치 원소끼리 곱해서 모두 더합니다. 이것이 점곱입니다. |

```
tensor(0.9544)
tensor(0.9544)
```

## [셀 5] 단계 2: 합으로 나눠 정규화

```python
attn_weights_2_tmp = attn_scores_2 / attn_scores_2.sum()

print("어텐션 가중치:", attn_weights_2_tmp)
print("합:", attn_weights_2_tmp.sum())
```

| 코드 | 하는 일 |
|---|---|
| `attn_scores_2 / attn_scores_2.sum()` | 가장 단순한 정규화입니다. 합이 1이 됩니다. |

```
어텐션 가중치: tensor([0.1455, 0.2278, 0.2249, 0.1285, 0.1077, 0.1656])
합: tensor(1.0000)
```

## [셀 6] 단계 2: 직접 만든 소프트맥스

```python
def softmax_naive(x):
    return torch.exp(x) / torch.exp(x).sum(dim=0)

attn_weights_2_naive = softmax_naive(attn_scores_2)

print("어텐션 가중치:", attn_weights_2_naive)
print("합:", attn_weights_2_naive.sum())
```

| 코드 | 하는 일 |
|---|---|
| `torch.exp(x) / torch.exp(x).sum(dim=0)` | 소프트맥스 공식입니다. 값이 모두 양수가 되고 합이 1이 됩니다. |

```
어텐션 가중치: tensor([0.1385, 0.2379, 0.2333, 0.1240, 0.1082, 0.1581])
합: tensor(1.)
```

## [셀 7] 단계 2: 파이토치 소프트맥스

```python
attn_weights_2 = torch.softmax(attn_scores_2, dim=0)

print("어텐션 가중치:", attn_weights_2)
print("합:", attn_weights_2.sum())
```

| 코드 | 하는 일 |
|---|---|
| `torch.softmax(..., dim=0)` | 큰 값·작은 값에서도 오버플로가 나지 않도록 최적화된 소프트맥스입니다. 실전에서는 이것을 씁니다. |

```
어텐션 가중치: tensor([0.1385, 0.2379, 0.2333, 0.1240, 0.1082, 0.1581])
합: tensor(1.)
```

## [셀 8] 단계 3: 문맥 벡터 z^2 계산

```python
query = inputs[1] # 두 번째 입력 토큰이 쿼리입니다.

context_vec_2 = torch.zeros(query.shape)
for i,x_i in enumerate(inputs):
    context_vec_2 += attn_weights_2[i]*x_i

print(context_vec_2)
```

| 코드 | 하는 일 |
|---|---|
| `torch.zeros(query.shape)` | 3차원 0 벡터에서 시작합니다. |
| `attn_weights_2[i]*x_i` | 각 입력 벡터에 어텐션 가중치를 곱해 모두 더합니다(가중합). |

```
tensor([0.4419, 0.6515, 0.5683])
```

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| 어텐션 점수와 어텐션 가중치 | 정규화 **전**이 점수(ω), 정규화 **후**(합이 1)가 가중치(α)입니다. |
| [셀 5]와 [셀 7]의 결과가 다름 | 정규화 방법이 달라서입니다. 소프트맥스는 큰 점수를 더 크게 강조합니다. |
| `torch.empty`의 값이 이상함 | 초기화하지 않은 메모리라 그렇습니다. 바로 다음 반복문에서 모두 덮어씁니다. |
