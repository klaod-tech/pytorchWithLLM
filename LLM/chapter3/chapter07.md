# 3-5-3 코잘 어텐션 클래스 구현하기

> 출처: 공식 예제 `ch03/01_main-chapter-code/ch03.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- 3-4-2의 셀프 어텐션에 **코잘 마스크**와 **드롭아웃**을 넣은 `CausalAttention` 클래스를 만듭니다.
- 2장의 데이터 로더처럼 **배치 입력** `[배치, 토큰 수, 임베딩 차원]`을 받을 수 있게 합니다.

## 준비

- 추가 설치 없음.
- [chapter01.md](chapter01.md)의 [셀 2](`inputs`), [chapter03.md](chapter03.md)의 [셀 1](`d_in`, `d_out`), [chapter04.md](chapter04.md)의 [셀 1](`import torch.nn as nn`)을 먼저 실행해야 합니다.

---

## [셀 1] 배치 입력 흉내 내기

```python
batch = torch.stack((inputs, inputs), dim=0)
print(batch.shape) # 각각 여섯 개의 토큰으로 구성된 두 개의 입력. 각 토큰의 임베딩 차원은 3입니다.
```

| 코드 | 하는 일 |
|---|---|
| `torch.stack((inputs, inputs), dim=0)` | 같은 문장 두 개를 새 0번 차원으로 쌓아 배치 2개를 만듭니다. |

```
torch.Size([2, 6, 3])
```

## [셀 2] CausalAttention 클래스

```python
class CausalAttention(nn.Module):

    def __init__(self, d_in, d_out, context_length,
                 dropout, qkv_bias=False):
        super().__init__()
        # self.d_out = d_out
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout) # 추가
        self.register_buffer('mask', torch.triu(torch.ones(context_length, context_length), diagonal=1)) # 추가

    def forward(self, x):
        b, num_tokens, d_in = x.shape # b: 배치 차원
        # 입력의 `num_tokens`가 `context_length`를 넘는 경우 마스크 생성에서 오류가 발생합니다.
        # 실제로는 forward 메서드에 들어오기 전에 LLM이 입력이 `context_length`를
        # 넘지 않는지 확인하기 때문에 문제가 되지 않습니다.
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(1, 2) # 전치
        attn_scores.masked_fill_(  # _ 메서드는 인플레이스 연산입니다.
            self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)  # `:num_tokens`은 배치에 있는 토큰 개수가 문맥 길이보다 짧은 경우를 고려합니다.
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1]**0.5, dim=-1
        )
        attn_weights = self.dropout(attn_weights) # 추가

        context_vec = attn_weights @ values
        return context_vec

torch.manual_seed(123)

context_length = batch.shape[1]
ca = CausalAttention(d_in, d_out, context_length, 0.0)

context_vecs = ca(batch)

print(context_vecs)
print("context_vecs.shape:", context_vecs.shape)
```

| 코드 | 하는 일 |
|---|---|
| `self.register_buffer('mask', ...)` | 마스크를 훈련하지 않는 값으로 모델에 등록합니다. `model.to(device)`할 때 같이 옮겨집니다. |
| `b, num_tokens, d_in = x.shape` | 배치 입력의 세 차원을 꺼냅니다. |
| `keys.transpose(1, 2)` | 배치 차원(0)은 두고 토큰·임베딩 차원만 바꿉니다. 3차원이라 `.T`를 쓸 수 없습니다. |
| `masked_fill_(...)` | 끝의 `_`는 새 텐서를 만들지 않고 그 자리에서 바꾼다는 뜻입니다. |
| `[:num_tokens, :num_tokens]` | 입력이 `context_length`보다 짧을 때 마스크를 잘라 씁니다. |
| `self.dropout(attn_weights)` | 어텐션 가중치에 드롭아웃을 적용합니다. 여기서는 비율 0.0이라 아무 일도 하지 않습니다. |

```
tensor([[[-0.4519,  0.2216],
         [-0.5874,  0.0058],
         [-0.6300, -0.0632],
         [-0.5675, -0.0843],
         [-0.5526, -0.0981],
         [-0.5299, -0.1081]],

        [[-0.4519,  0.2216],
         [-0.5874,  0.0058],
         [-0.6300, -0.0632],
         [-0.5675, -0.0843],
         [-0.5526, -0.0981],
         [-0.5299, -0.1081]]], grad_fn=<UnsafeViewBackward0>)
context_vecs.shape: torch.Size([2, 6, 2])
```

> 두 배치가 같은 문장이라 결과도 같습니다.

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| `keys.T` 대신 `transpose(1, 2)`를 쓰는 이유 | 3차원 텐서에 `.T`를 쓰면 모든 차원 순서가 뒤집혀 배치 차원이 섞입니다(경고도 납니다). |
| 입력 토큰 수가 `context_length`보다 길 때 | 마스크가 작아서 크기가 맞지 않아 오류가 납니다. 실제 LLM은 입력을 미리 `context_length`로 자릅니다. |
| 드롭아웃 0.0 | 결과를 비교하기 쉽게 끈 것입니다. 훈련할 때는 0.1 등을 넣습니다. |
