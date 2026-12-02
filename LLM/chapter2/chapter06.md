# 2-7 토큰 임베딩 만들기

> 출처: 공식 예제 `ch02/01_main-chapter-code/ch02.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- **임베딩 층**(`torch.nn.Embedding`)은 토큰 ID를 연속적인 실수 벡터로 바꿉니다.
- 내부는 `어휘사전 크기 × 임베딩 차원` 모양의 가중치 행렬이고, 토큰 ID번째 **행을 꺼내는 룩업**입니다.
- 원-핫 인코딩 뒤에 선형 층을 두는 것과 결과가 같지만 훨씬 효율적이며, 훈련 중에 가중치가 업데이트됩니다.

## 준비

- 추가 설치 없음.
- [chapter05.md](chapter05.md)의 [셀 6](`import torch`)을 먼저 실행해야 합니다.

---

## [셀 1] 예시 토큰 ID

```python
input_ids = torch.tensor([2, 3, 5, 1])
```

| 코드 | 하는 일 |
|---|---|
| `torch.tensor([2, 3, 5, 1])` | 토큰화를 마친 문장의 토큰 ID라고 가정합니다. |

출력 없음.

## [셀 2] 작은 임베딩 층 만들기

```python
vocab_size = 6
output_dim = 3

torch.manual_seed(123)
embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
```

| 코드 | 하는 일 |
|---|---|
| `vocab_size = 6` | 단어가 6개뿐인 어휘사전이라고 가정합니다. 2-3의 `vocab_size`를 덮어씁니다. |
| `output_dim = 3` | 토큰 하나를 3차원 벡터로 바꿉니다. |
| `torch.manual_seed(123)` | 가중치 초깃값을 고정해서 노트북과 같은 숫자가 나오게 합니다. |
| `torch.nn.Embedding(6, 3)` | 6×3 가중치 행렬을 무작위로 만듭니다. |

출력 없음.

## [셀 3] 가중치 행렬 보기

```python
print(embedding_layer.weight)
```

| 코드 | 하는 일 |
|---|---|
| `embedding_layer.weight` | 6×3 가중치 행렬입니다. `requires_grad=True`라 훈련할 때 바뀝니다. |

```
Parameter containing:
tensor([[ 0.3374, -0.1778, -0.1690],
        [ 0.9178,  1.5810,  1.3010],
        [ 1.2753, -0.2010, -0.1606],
        [-0.4015,  0.9666, -1.1481],
        [-1.1589,  0.3255, -0.6315],
        [-2.8400, -0.7849, -1.4096]], requires_grad=True)
```

## [셀 4] 토큰 ID 3 하나를 임베딩

```python
print(embedding_layer(torch.tensor([3])))
```

| 코드 | 하는 일 |
|---|---|
| `embedding_layer(torch.tensor([3]))` | 가중치 행렬의 3번 행(네 번째 행)을 꺼냅니다. |

```
tensor([[-0.4015,  0.9666, -1.1481]], grad_fn=<EmbeddingBackward0>)
```

> [셀 3]의 네 번째 행과 같습니다.

## [셀 5] 토큰 ID 네 개를 한 번에 임베딩

```python
print(embedding_layer(input_ids))
```

| 코드 | 하는 일 |
|---|---|
| `embedding_layer(input_ids)` | 2, 3, 5, 1번 행을 차례로 꺼내 4×3 텐서를 만듭니다. |

```
tensor([[ 1.2753, -0.2010, -0.1606],
        [-0.4015,  0.9666, -1.1481],
        [-2.8400, -0.7849, -1.4096],
        [ 0.9178,  1.5810,  1.3010]], grad_fn=<EmbeddingBackward0>)
```

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| 숫자가 문서와 다름 | [셀 2]의 `torch.manual_seed(123)` 바로 다음에 `Embedding`을 만들어야 같은 값이 나옵니다. 셀을 다시 실행할 때는 [셀 2]부터 다시 실행합니다. |
| `IndexError: index out of range in self` | 토큰 ID가 `vocab_size` 이상입니다. 이 예시에서는 0~5만 쓸 수 있습니다. |
| `torch.tensor(3)`과 `torch.tensor([3])`의 차이 | `[3]`은 길이 1인 1차원 텐서라 결과가 `[1, 3]` 모양, `3`은 0차원이라 결과가 `[3]` 모양입니다. |
| `grad_fn=<EmbeddingBackward0>` | 이 결과가 임베딩 층에서 나왔고 역전파가 가능하다는 표시입니다. 오류가 아닙니다. |
