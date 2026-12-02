# 3-4-2 셀프 어텐션 파이썬 클래스 구현하기

> 출처: 공식 예제 `ch03/01_main-chapter-code/ch03.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- 3-4-1의 단계를 `nn.Module` 클래스 하나로 묶습니다.
- `SelfAttention_v1`은 `nn.Parameter`로, `SelfAttention_v2`는 `nn.Linear`(편향 없음)로 가중치를 만듭니다. `nn.Linear`는 초기화가 더 좋아 훈련이 안정적입니다.

## 준비

- 추가 설치 없음.
- [chapter01.md](chapter01.md)의 [셀 2](`inputs`), [chapter03.md](chapter03.md)의 [셀 1](`d_in`, `d_out`)을 먼저 실행해야 합니다.

---

## [셀 1] SelfAttention_v1

```python
import torch.nn as nn

class SelfAttention_v1(nn.Module):

    def __init__(self, d_in, d_out):
        super().__init__()
        self.W_query = nn.Parameter(torch.rand(d_in, d_out))
        self.W_key   = nn.Parameter(torch.rand(d_in, d_out))
        self.W_value = nn.Parameter(torch.rand(d_in, d_out))

    def forward(self, x):
        keys = x @ self.W_key
        queries = x @ self.W_query
        values = x @ self.W_value

        attn_scores = queries @ keys.T # omega
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1]**0.5, dim=-1
        )

        context_vec = attn_weights @ values
        return context_vec

torch.manual_seed(123)
sa_v1 = SelfAttention_v1(d_in, d_out)
print(sa_v1(inputs))
```

| 코드 | 하는 일 |
|---|---|
| `nn.Parameter(torch.rand(d_in, d_out))` | 훈련할 수 있는 가중치로 등록합니다. |
| `forward(self, x)` | 3-4-1의 단계 전체(쿼리·키·값 → 점수 → 스케일 소프트맥스 → 가중합)를 한 번에 합니다. |
| `sa_v1(inputs)` | `forward`가 호출되어 6개 토큰 모두의 문맥 벡터(6×2)를 돌려줍니다. |

```
tensor([[0.2996, 0.8053],
        [0.3061, 0.8210],
        [0.3058, 0.8203],
        [0.2948, 0.7939],
        [0.2927, 0.7891],
        [0.2990, 0.8040]], grad_fn=<MmBackward0>)
```

> 두 번째 행이 3-4-1의 `context_vec_2`와 같습니다(같은 시드로 같은 가중치를 만들었기 때문).

## [셀 2] SelfAttention_v2 (nn.Linear 사용)

```python
class SelfAttention_v2(nn.Module):

    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.T
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)

        context_vec = attn_weights @ values
        return context_vec

torch.manual_seed(789)
sa_v2 = SelfAttention_v2(d_in, d_out)
print(sa_v2(inputs))
```

| 코드 | 하는 일 |
|---|---|
| `nn.Linear(d_in, d_out, bias=qkv_bias)` | 편향 없는 선형 층은 행렬 곱셈과 같습니다. 가중치 초기화가 더 잘 되어 있습니다. |
| `self.W_key(x)` | `x @ W_key`와 같은 계산입니다. |
| `torch.manual_seed(789)` | v1과 다른 시드라 결과도 다릅니다. |

```
tensor([[-0.0739,  0.0713],
        [-0.0748,  0.0703],
        [-0.0749,  0.0702],
        [-0.0760,  0.0685],
        [-0.0763,  0.0679],
        [-0.0754,  0.0693]], grad_fn=<MmBackward0>)
```

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| v1과 v2 결과가 다름 | 정상입니다. 가중치 초깃값(시드와 초기화 방법)이 다르기 때문입니다. |
| `nn.Linear` 가중치 모양 | `nn.Linear(3, 2).weight`는 2×3입니다(전치되어 저장). 내부에서 `x @ weight.T`로 계산합니다. |
| `NameError: name 'd_in' is not defined` | [chapter03.md](chapter03.md)의 [셀 1]을 먼저 실행합니다. |
