# 4-2 층 정규화로 활성화 정규화하기

> 출처: 공식 예제 `ch04/01_main-chapter-code/ch04.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- **층 정규화(LayerNorm)**: 각 샘플의 특성 값을 **평균 0, 분산 1**로 맞춥니다. 훈련이 안정되고 빨라집니다.
- 마지막 차원(특성, `dim=-1`)을 따라 샘플마다 따로 계산합니다.
- 훈련 가능한 `scale`(처음 1)과 `shift`(처음 0)를 곱하고 더해서, 필요하면 모델이 정규화 정도를 스스로 조절합니다.

## 준비

- 추가 설치 없음.
- [chapter01.md](chapter01.md)의 [셀 3](`import torch`, `import torch.nn as nn`)을 먼저 실행해야 합니다.

---

## [셀 1] 작은 신경망 출력 만들기

```python
torch.manual_seed(123)

# 다섯 개의 차원(특성)을 가진 두 개의 훈련 샘플을 만듭니다.
batch_example = torch.randn(2, 5)

layer = nn.Sequential(nn.Linear(5, 6), nn.ReLU())
out = layer(batch_example)
print(out)
```

| 코드 | 하는 일 |
|---|---|
| `torch.randn(2, 5)` | 특성 5개를 가진 샘플 2개를 무작위로 만듭니다. |
| `nn.Sequential(nn.Linear(5, 6), nn.ReLU())` | 5 → 6 선형 층 뒤에 ReLU(음수는 0)를 붙입니다. |

```
tensor([[0.2260, 0.3470, 0.0000, 0.2216, 0.0000, 0.0000],
        [0.2133, 0.2394, 0.0000, 0.5198, 0.3297, 0.0000]],
       grad_fn=<ReluBackward0>)
```

## [셀 2] 샘플별 평균과 분산

```python
mean = out.mean(dim=-1, keepdim=True)
var = out.var(dim=-1, keepdim=True)

print("평균:\n", mean)
print("분산:\n", var)
```

| 코드 | 하는 일 |
|---|---|
| `dim=-1` | 마지막 차원(특성 6개)을 따라 계산해서 샘플마다 값 하나가 나옵니다. |
| `keepdim=True` | 결과 모양을 `[2]`가 아니라 `[2, 1]`로 유지해서 바로 빼고 나눌 수 있게 합니다. |

```
평균:
 tensor([[0.1324],
        [0.2170]], grad_fn=<MeanBackward1>)
분산:
 tensor([[0.0231],
        [0.0398]], grad_fn=<VarBackward0>)
```

## [셀 3] 직접 정규화하기

```python
out_norm = (out - mean) / torch.sqrt(var)
print("정규화된 층 출력:\n", out_norm)

mean = out_norm.mean(dim=-1, keepdim=True)
var = out_norm.var(dim=-1, keepdim=True)
print("평균:\n", mean)
print("분산:\n", var)
```

| 코드 | 하는 일 |
|---|---|
| `(out - mean) / torch.sqrt(var)` | 평균을 빼고 표준편차로 나눕니다. |

```
정규화된 층 출력:
 tensor([[ 0.6159,  1.4126, -0.8719,  0.5872, -0.8719, -0.8719],
        [-0.0189,  0.1121, -1.0876,  1.5173,  0.5647, -1.0876]],
       grad_fn=<DivBackward0>)
평균:
 tensor([[9.9341e-09],
        [1.9868e-08]], grad_fn=<MeanBackward1>)
분산:
 tensor([[1.0000],
        [1.0000]], grad_fn=<VarBackward0>)
```

> 평균 `9.9341e-09`는 0.0000000099로, 사실상 0입니다.

## [셀 4] 과학적 표기법 끄기

```python
torch.set_printoptions(sci_mode=False)
print("평균:\n", mean)
print("분산:\n", var)
```

| 코드 | 하는 일 |
|---|---|
| `torch.set_printoptions(sci_mode=False)` | `e-09` 같은 표기 대신 소수로 보여 줍니다. 노트북 전체에 적용됩니다. |

```
평균:
 tensor([[0.0000],
        [0.0000]], grad_fn=<MeanBackward1>)
분산:
 tensor([[1.0000],
        [1.0000]], grad_fn=<VarBackward0>)
```

## [셀 5] LayerNorm 클래스

```python
class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False) # correction=0
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift
```

| 코드 | 하는 일 |
|---|---|
| `self.eps = 1e-5` | 분산이 0일 때 0으로 나누는 것을 막는 아주 작은 값입니다. |
| `self.scale`, `self.shift` | 훈련 가능한 파라미터입니다. 처음엔 1과 0이라 아무 영향이 없습니다. |
| `unbiased=False` | 분산을 n-1이 아니라 n으로 나눕니다. 원본 GPT-2(텐서플로)와 맞추기 위해서입니다. |

출력 없음.

## [셀 6] LayerNorm 적용

```python
ln = LayerNorm(emb_dim=5)
out_ln = ln(batch_example)
```

| 코드 | 하는 일 |
|---|---|
| `LayerNorm(emb_dim=5)` | 특성 5개짜리 입력용 층 정규화를 만듭니다. |
| `ln(batch_example)` | [셀 1]의 원본 입력(2×5)을 정규화합니다. |

출력 없음.

## [셀 7] 결과의 평균과 분산 확인

```python
mean = out_ln.mean(dim=-1, keepdim=True)
var = out_ln.var(dim=-1, unbiased=False, keepdim=True)

print("평균:\n", mean)
print("분산:\n", var)
```

```
평균:
 tensor([[-0.0000],
        [ 0.0000]], grad_fn=<MeanBackward1>)
분산:
 tensor([[1.0000],
        [1.0000]], grad_fn=<VarBackward0>)
```

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| `-0.0000`이 나옴 | 아주 작은 음수가 반올림되어 보이는 것입니다. 0과 같습니다. |
| 층 정규화와 배치 정규화 | 배치 정규화는 배치 방향으로, 층 정규화는 샘플 하나의 특성 방향으로 정규화합니다. 층 정규화는 배치 크기와 상관없이 동작합니다. |
| [셀 3]과 [셀 7]의 분산 계산 차이 | [셀 3]은 `unbiased` 기본값(n-1), [셀 7]은 `unbiased=False`(n)입니다. 이 예시에서는 둘 다 1.0000으로 보입니다. |
