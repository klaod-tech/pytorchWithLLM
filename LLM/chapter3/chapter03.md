# 3-4-1 단계별로 어텐션 가중치 계산하기

> 출처: 공식 예제 `ch03/01_main-chapter-code/ch03.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- 실제 GPT가 쓰는 **스케일드 점곱 어텐션**입니다. 3-3과 달리 훈련 가능한 가중치 행렬 세 개를 씁니다.

| 행렬 | 입력에 곱해서 만드는 것 | 역할 |
|---|---|---|
| `W_query` | 쿼리 q | "내가 찾는 것" |
| `W_key` | 키 k | "내가 가진 것" (쿼리와 점곱해 점수 계산) |
| `W_value` | 값 v | 가중합할 실제 내용 |

- 점수를 키 차원의 제곱근 `√d_k`로 나눈 뒤 소프트맥스를 적용합니다(그래서 "스케일드").

## 준비

- 추가 설치 없음.
- [chapter01.md](chapter01.md)의 [셀 2](`inputs`)를 먼저 실행해야 합니다.

---

## [셀 1] 입력·출력 차원 정하기

```python
x_2 = inputs[1] # 두 번째 입력 원소
d_in = inputs.shape[1] # 입력 임베딩 크기, d=3
d_out = 2 # 출력 임베딩 크기, d=2
```

| 코드 | 하는 일 |
|---|---|
| `d_in = inputs.shape[1]` | 입력 벡터 차원(3)입니다. |
| `d_out = 2` | 쿼리·키·값 벡터 차원입니다. 계산을 보기 쉽게 입력과 다르게 2로 둡니다. GPT에서는 보통 같습니다. |

출력 없음.

## [셀 2] 가중치 행렬 세 개 만들기

```python
torch.manual_seed(123)

W_query = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_key   = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_value = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
```

| 코드 | 하는 일 |
|---|---|
| `torch.rand(d_in, d_out)` | 0~1 사이 무작위 값으로 3×2 행렬을 만듭니다. |
| `requires_grad=False` | 출력을 깔끔하게 보려고 그레이디언트 추적을 끕니다. 실제 훈련에서는 `True`여야 합니다. |

출력 없음.

## [셀 3] x^2의 쿼리·키·값

```python
query_2 = x_2 @ W_query # 두 번째 입력 원소에 대한 값을 계산하므로 _2로 씁니다.
key_2 = x_2 @ W_key
value_2 = x_2 @ W_value

print(query_2)
```

| 코드 | 하는 일 |
|---|---|
| `x_2 @ W_query` | 3차원 입력을 2차원 쿼리로 투영합니다. |

```
tensor([0.4306, 1.4551])
```

## [셀 4] 모든 입력의 키와 값

```python
keys = inputs @ W_key
values = inputs @ W_value

print("keys.shape:", keys.shape)
print("values.shape:", values.shape)
```

| 코드 | 하는 일 |
|---|---|
| `inputs @ W_key` | 6개 토큰 전부를 한 번에 2차원 키로 투영합니다. |

```
keys.shape: torch.Size([6, 2])
values.shape: torch.Size([6, 2])
```

## [셀 5] 어텐션 점수 하나 (ω22)

```python
keys_2 = keys[1] # 파이썬 인덱스는 0부터 시작합니다.
attn_score_22 = query_2.dot(keys_2)
print(attn_score_22)
```

| 코드 | 하는 일 |
|---|---|
| `query_2.dot(keys_2)` | 두 번째 쿼리와 두 번째 키의 점곱입니다. |

```
tensor(1.8524)
```

## [셀 6] 쿼리 2에 대한 모든 어텐션 점수

```python
attn_scores_2 = query_2 @ keys.T # 주어진 쿼리에 대한 모든 어텐션 점수
print(attn_scores_2)
```

| 코드 | 하는 일 |
|---|---|
| `query_2 @ keys.T` | 쿼리 하나와 키 6개의 점곱을 한 번에 계산합니다. |

```
tensor([1.2705, 1.8524, 1.8111, 1.0795, 0.5577, 1.5440])
```

## [셀 7] 스케일 조정 후 소프트맥스

```python
d_k = keys.shape[1]
attn_weights_2 = torch.softmax(attn_scores_2 / d_k**0.5, dim=-1)
print(attn_weights_2)
```

| 코드 | 하는 일 |
|---|---|
| `d_k**0.5` | 키 차원의 제곱근(√2)입니다. |
| `attn_scores_2 / d_k**0.5` | 차원이 클 때 점수가 너무 커져 소프트맥스가 한쪽으로 쏠리는 것을 막습니다. |

```
tensor([0.1500, 0.2264, 0.2199, 0.1311, 0.0906, 0.1820])
```

## [셀 8] 문맥 벡터

```python
context_vec_2 = attn_weights_2 @ values
print(context_vec_2)
```

| 코드 | 하는 일 |
|---|---|
| `attn_weights_2 @ values` | 3-3과 달리 입력이 아니라 **값 벡터**를 가중합합니다. 결과는 2차원입니다. |

```
tensor([0.3061, 0.8210])
```

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| 숫자가 문서와 다름 | [셀 2]를 `torch.manual_seed(123)`부터 다시 실행합니다. |
| `context_vec_2`, `attn_scores_2` 덮어쓰기 | 3-3에서 만든 같은 이름의 변수를 이 절에서 덮어씁니다. 3-3-2의 [셀 6]을 다시 실행하면 값이 다르게 나옵니다. |
| 왜 √d_k로 나누는지 | 점곱 값은 차원이 클수록 커집니다. 그대로 소프트맥스에 넣으면 그레이디언트가 아주 작아져 훈련이 어려워집니다. |
