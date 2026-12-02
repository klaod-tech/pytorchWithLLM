# 3-6-1 여러 개의 싱글 헤드 어텐션 층 쌓기

> 출처: 공식 예제 `ch03/01_main-chapter-code/ch03.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- **멀티 헤드 어텐션**: 서로 다른 가중치를 가진 어텐션(헤드)을 여러 개 병렬로 실행해 결과를 이어 붙입니다. 모델이 여러 관점의 관계를 동시에 볼 수 있습니다.
- 가장 쉬운 구현은 3-5-3의 `CausalAttention`을 헤드 수만큼 만들어 출력을 `torch.cat`으로 잇는 것입니다.
- 출력 차원 = `d_out × num_heads` (여기서는 2 × 2 = 4)

## 준비

- 추가 설치 없음.
- [chapter07.md](chapter07.md)의 [셀 1](`batch`)과 [셀 2](`CausalAttention`)를 먼저 실행해야 합니다.

---

## [셀 1] MultiHeadAttentionWrapper

```python
class MultiHeadAttentionWrapper(nn.Module):

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        self.heads = nn.ModuleList(
            [CausalAttention(d_in, d_out, context_length, dropout, qkv_bias)
             for _ in range(num_heads)]
        )

    def forward(self, x):
        return torch.cat([head(x) for head in self.heads], dim=-1)


torch.manual_seed(123)

context_length = batch.shape[1] # 토큰 개수
d_in, d_out = 3, 2
mha = MultiHeadAttentionWrapper(
    d_in, d_out, context_length, 0.0, num_heads=2
)

context_vecs = mha(batch)

print(context_vecs)
print("context_vecs.shape:", context_vecs.shape)
```

| 코드 | 하는 일 |
|---|---|
| `nn.ModuleList([...])` | 헤드(`CausalAttention`) 여러 개를 모델의 하위 모듈로 등록합니다. 일반 리스트를 쓰면 파라미터가 등록되지 않습니다. |
| `torch.cat([...], dim=-1)` | 헤드마다 나온 `[2, 6, 2]` 결과를 마지막 차원으로 이어 `[2, 6, 4]`로 만듭니다. |
| `num_heads=2` | 헤드 2개를 만듭니다. |

```
tensor([[[-0.4519,  0.2216,  0.4772,  0.1063],
         [-0.5874,  0.0058,  0.5891,  0.3257],
         [-0.6300, -0.0632,  0.6202,  0.3860],
         [-0.5675, -0.0843,  0.5478,  0.3589],
         [-0.5526, -0.0981,  0.5321,  0.3428],
         [-0.5299, -0.1081,  0.5077,  0.3493]],

        [[-0.4519,  0.2216,  0.4772,  0.1063],
         [-0.5874,  0.0058,  0.5891,  0.3257],
         [-0.6300, -0.0632,  0.6202,  0.3860],
         [-0.5675, -0.0843,  0.5478,  0.3589],
         [-0.5526, -0.0981,  0.5321,  0.3428],
         [-0.5299, -0.1081,  0.5077,  0.3493]]], grad_fn=<CatBackward0>)
context_vecs.shape: torch.Size([2, 6, 4])
```

> 앞 두 열은 첫 번째 헤드, 뒤 두 열은 두 번째 헤드의 결과입니다. 첫 번째 헤드 값이 3-5-3 결과와 같습니다(같은 시드).

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| 출력 차원이 4가 된 이유 | 헤드마다 `d_out=2`를 내고 2개를 이어 붙였기 때문입니다. |
| 이 방식의 단점 | 헤드를 하나씩 차례로 계산해서 느립니다. 3-6-2에서 한 번에 계산하는 방식으로 바꿉니다. |
