# 3-6-2 가중치 분할로 멀티 헤드 어텐션 구현하기

> 출처: 공식 예제 `ch03/01_main-chapter-code/ch03.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- 헤드마다 따로 가중치를 두지 않고, **큰 가중치 행렬 하나**로 쿼리·키·값을 만든 뒤 `view`로 헤드 수만큼 **쪼갭니다**. 모든 헤드를 행렬 곱셈 한 번으로 계산합니다.
- 4장의 GPT 모델이 이 `MultiHeadAttention` 클래스를 그대로 씁니다.

| 단계 | 텐서 모양 |
|---|---|
| 입력 `x` | `(b, num_tokens, d_in)` |
| 쿼리·키·값 | `(b, num_tokens, d_out)` |
| `view`로 헤드 분할 | `(b, num_tokens, num_heads, head_dim)` |
| `transpose(1, 2)` | `(b, num_heads, num_tokens, head_dim)` |
| 어텐션 후 다시 합침 | `(b, num_tokens, d_out)` |

- 3-6-1과 달리 출력 차원은 `d_out` 그대로입니다(`head_dim = d_out // num_heads`).

## 준비

- 추가 설치 없음.
- [chapter07.md](chapter07.md)의 [셀 1](`batch`), [chapter04.md](chapter04.md)의 [셀 1](`import torch.nn as nn`)을 먼저 실행해야 합니다.

---

## [셀 1] MultiHeadAttention 클래스

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), \
            "d_out은 num_heads로 나누어 떨어져야 합니다"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads # 원하는 출력 차원에 맞도록 투영 차원을 낮춥니다.

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # Linear 층을 사용해 헤드의 출력을 결합합니다.
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length),
                       diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        # `CausalAttention`과 마찬가지로, 입력의 `num_tokens`가 `context_length`를 넘는 경우 마스크 생성에서 오류가 발생합니다.
        # 실제로는 forward 메서드에 들어오기 전에 LLM이 입력이 `context_length`를
        # 넘지 않는지 확인하기 때문에 문제가 되지 않습니다.

        keys = self.W_key(x) # 크기: (b, num_tokens, d_out)
        queries = self.W_query(x)
        values = self.W_value(x)

        # `num_heads` 차원을 추가함으로써 암묵적으로 행렬을 분할합니다.
        # 그다음 마지막 차원을 `num_heads`에 맞춰 채웁니다: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # 전치: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # 코잘 마스크로 스케일드 점곱 어텐션(셀프 어텐션)을 계산합니다.
        attn_scores = queries @ keys.transpose(2, 3)  # 각 헤드에 대해 점곱을 수행합니다.

        # 마스크를 불리언 타입으로 만들고 토큰 개수로 마스크를 자릅니다.
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

        # 마스크를 사용해 어텐션 점수를 채웁니다.
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 크기: (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2)

        # 헤드를 결합합니다. self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec) # 투영

        return context_vec

torch.manual_seed(123)

batch_size, context_length, d_in = batch.shape
d_out = 2
mha = MultiHeadAttention(d_in, d_out, context_length, 0.0, num_heads=2)

context_vecs = mha(batch)

print(context_vecs)
print("context_vecs.shape:", context_vecs.shape)
```

| 코드 | 하는 일 |
|---|---|
| `assert (d_out % num_heads == 0)` | 출력 차원이 헤드 수로 나누어떨어져야 헤드마다 똑같이 나눌 수 있습니다. |
| `self.head_dim = d_out // num_heads` | 헤드 하나가 맡는 차원입니다(2 // 2 = 1). |
| `self.out_proj` | 헤드 결과를 합친 뒤 한 번 더 섞어 주는 선형 층입니다. |
| `keys.view(b, num_tokens, self.num_heads, self.head_dim)` | 마지막 차원 `d_out`을 `num_heads × head_dim`으로 쪼갭니다. |
| `keys.transpose(1, 2)` | 헤드 차원을 앞으로 보내 헤드별로 행렬 곱셈이 되게 합니다. |
| `queries @ keys.transpose(2, 3)` | 모든 헤드의 어텐션 점수를 한 번에 계산합니다. |
| `.contiguous().view(b, num_tokens, self.d_out)` | 전치로 흩어진 메모리를 정리한 뒤 헤드들을 다시 하나로 합칩니다. |

```
tensor([[[0.3190, 0.4858],
         [0.2943, 0.3897],
         [0.2856, 0.3593],
         [0.2693, 0.3873],
         [0.2639, 0.3928],
         [0.2575, 0.4028]],

        [[0.3190, 0.4858],
         [0.2943, 0.3897],
         [0.2856, 0.3593],
         [0.2693, 0.3873],
         [0.2639, 0.3928],
         [0.2575, 0.4028]]], grad_fn=<ViewBackward0>)
context_vecs.shape: torch.Size([2, 6, 2])
```

## [셀 2] 4차원 텐서의 행렬 곱셈 예시

```python
# (b, num_heads, num_tokens, head_dim) = (1, 2, 3, 4)
a = torch.tensor([[[[0.2745, 0.6584, 0.2775, 0.8573],
                    [0.8993, 0.0390, 0.9268, 0.7388],
                    [0.7179, 0.7058, 0.9156, 0.4340]],

                   [[0.0772, 0.3565, 0.1479, 0.5331],
                    [0.4066, 0.2318, 0.4545, 0.9737],
                    [0.4606, 0.5159, 0.4220, 0.5786]]]])

print(a @ a.transpose(2, 3)) # [1, 2, 3, 3]
```

| 코드 | 하는 일 |
|---|---|
| `a @ a.transpose(2, 3)` | 4차원 텐서끼리 곱하면 마지막 두 차원끼리 행렬 곱셈을 하고, 앞의 차원(배치·헤드)마다 반복합니다. |

```
tensor([[[[1.3208, 1.1631, 1.2879],
          [1.1631, 2.2150, 1.8424],
          [1.2879, 1.8424, 2.0402]],

         [[0.4391, 0.7003, 0.5903],
          [0.7003, 1.3737, 1.0620],
          [0.5903, 1.0620, 0.9912]]]])
```

## [셀 3] 헤드별로 따로 계산해 비교

```python
first_head = a[0, 0, :, :]
first_res = first_head @ first_head.T
print("첫 번째 헤드:\n", first_res)

second_head = a[0, 1, :, :]
second_res = second_head @ second_head.T
print("\n두 번째 헤드:\n", second_res)
```

| 코드 | 하는 일 |
|---|---|
| `a[0, 0, :, :]` | 첫 번째 배치의 첫 번째 헤드(3×4 행렬)를 꺼냅니다. |
| `first_head @ first_head.T` | 헤드 하나만 따로 계산합니다. [셀 2]의 첫 블록과 같습니다. |

```
첫 번째 헤드:
 tensor([[1.3208, 1.1631, 1.2879],
        [1.1631, 2.2150, 1.8424],
        [1.2879, 1.8424, 2.0402]])

두 번째 헤드:
 tensor([[0.4391, 0.7003, 0.5903],
        [0.7003, 1.3737, 1.0620],
        [0.5903, 1.0620, 0.9912]])
```

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| `RuntimeError: view size is not compatible with input tensor's size and stride` | `transpose` 뒤에 바로 `view`를 쓰면 납니다. `.contiguous()`를 먼저 호출해야 합니다(코드에 이미 들어 있음). |
| `AssertionError: d_out은 num_heads로 나누어 떨어져야 합니다` | 예: `d_out=3, num_heads=2`. 나누어떨어지는 값으로 바꿉니다. |
| 3-6-1과 결과가 다른 이유 | 가중치 구조와 초기화가 다르고 `out_proj`가 더 있기 때문입니다. 출력 차원도 4가 아니라 2입니다. |
| 4장에서 이 클래스를 다시 쓰는지 | 4장 노트북은 같은 폴더의 `previous_chapters.py`에서 `MultiHeadAttention`을 불러옵니다. 다시 옮겨 적을 필요는 없습니다. |
