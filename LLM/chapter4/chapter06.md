# 4-6 GPT 모델 만들기

> 출처: 공식 예제 `ch04/01_main-chapter-code/ch04.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- 4-1의 뼈대에서 `Dummy` 부분을 진짜 `TransformerBlock`과 `LayerNorm`으로 바꾸면 GPT 모델이 완성됩니다.
- 파라미터 수가 1억 2,400만이 아니라 1억 6,300만으로 나오는 이유: 원본 GPT-2는 **가중치 묶기**(토큰 임베딩 행렬을 출력 층에 재사용)를 해서 출력 층 파라미터를 따로 세지 않기 때문입니다. 이 책은 훈련이 쉬워서 묶지 않습니다(5장에서 사전 훈련 가중치를 불러올 때 맞춰 줌).

## 준비

- 추가 설치 없음.
- [chapter01.md](chapter01.md)의 [셀 4](`batch`), [chapter02.md](chapter02.md)의 [셀 5](`LayerNorm`), [chapter05.md](chapter05.md)의 [셀 1](`TransformerBlock`)을 먼저 실행해야 합니다.

---

## [셀 1] GPTModel 클래스

```python
class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds  # 크기 [batch_size, num_tokens, emb_size]
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits
```

| 코드 | 하는 일 |
|---|---|
| `TransformerBlock(cfg) for _ in range(12)` | 4-5의 진짜 트랜스포머 블록 12개를 쌓습니다. |
| `self.final_norm = LayerNorm(...)` | 4-2의 진짜 층 정규화입니다. |
| 나머지 | 4-1의 `DummyGPTModel`과 같습니다. |

출력 없음.

## [셀 2] 모델 만들고 배치 통과시키기

```python
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)

out = model(batch)
print("입력 배치:\n", batch)
print("\n출력 크기:", out.shape)
print(out)
```

| 코드 | 하는 일 |
|---|---|
| `GPTModel(GPT_CONFIG_124M)` | 무작위 가중치로 GPT-2 124M 크기 모델을 만듭니다. 몇 초 걸릴 수 있습니다. |
| `model(batch)` | 4-1의 배치(문장 2개, 토큰 4개)를 넣어 로짓을 얻습니다. |

```
입력 배치:
 tensor([[6109, 3626, 6100,  345],
        [6109, 1110, 6622,  257]])

출력 크기: torch.Size([2, 4, 50257])
tensor([[[ 0.3613,  0.4222, -0.0711,  ...,  0.3483,  0.4661, -0.2838],
         [-0.1792, -0.5660, -0.9485,  ...,  0.0477,  0.5181, -0.3168],
         [ 0.7120,  0.0332,  0.1085,  ...,  0.1018, -0.4327, -0.2553],
         [-1.0076,  0.3418, -0.1190,  ...,  0.7195,  0.4023,  0.0532]],

        [[-0.2564,  0.0900,  0.0335,  ...,  0.2659,  0.4454, -0.6806],
         [ 0.1230,  0.3653, -0.2074,  ...,  0.7705,  0.2710,  0.2246],
         [ 1.0558,  1.0318, -0.2800,  ...,  0.6936,  0.3205, -0.3178],
         [-0.1565,  0.3926,  0.3288,  ...,  1.2630, -0.1858,  0.0388]]],
       grad_fn=<UnsafeViewBackward0>)
```

> 숫자는 운영체제에 따라 다를 수 있습니다(드롭아웃 동작 차이). 모양만 맞으면 됩니다.

## [셀 3] 전체 파라미터 수

```python
total_params = sum(p.numel() for p in model.parameters())
print(f"총 파라미터 개수: {total_params:,}")
```

| 코드 | 하는 일 |
|---|---|
| `p.numel()` | 파라미터 텐서 하나의 원소 수입니다. 모두 더하면 전체 파라미터 수입니다. |
| `{total_params:,}` | 세 자리마다 쉼표를 찍어 보여 줍니다. |

```
총 파라미터 개수: 163,009,536
```

## [셀 4] 토큰 임베딩과 출력 층의 크기 비교

```python
print("토큰 임베딩 층의 가중치 크기:", model.tok_emb.weight.shape)
print("출력 층의 가중치 크기:", model.out_head.weight.shape)
```

```
토큰 임베딩 층의 가중치 크기: torch.Size([50257, 768])
출력 층의 가중치 크기: torch.Size([50257, 768])
```

> 두 행렬의 모양이 같아서 하나를 재사용(가중치 묶기)할 수 있습니다.

## [셀 5] 가중치 묶기를 고려한 파라미터 수

```python
total_params_gpt2 =  total_params - sum(p.numel() for p in model.out_head.parameters())
print(f"가중치 묶기를 고려한 훈련 가능한 파라미터 개수: {total_params_gpt2:,}")
```

| 코드 | 하는 일 |
|---|---|
| `total_params - sum(...out_head...)` | 출력 층 파라미터(50257 × 768)를 빼서 원본 GPT-2 기준으로 셉니다. |

```
가중치 묶기를 고려한 훈련 가능한 파라미터 개수: 124,412,160
```

## [셀 6] 모델에 필요한 메모리

```python
# 총 크기를 바이트 단위로 계산합니다(float32라 가정하면 파라미터당 4바이트입니다).
total_size_bytes = total_params * 4

# 메가바이트로 변환합니다.
total_size_mb = total_size_bytes / (1024 * 1024)

print(f"모델에 필요한 메모리 공간: {total_size_mb:.2f} MB")
```

| 코드 | 하는 일 |
|---|---|
| `total_params * 4` | float32는 숫자 하나에 4바이트입니다. |
| `/ (1024 * 1024)` | 바이트를 MB로 바꿉니다. |

```
모델에 필요한 메모리 공간: 621.83 MB
```

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| 1억 2,400만이 아니라 1억 6,300만 | 위 개념 설명처럼 가중치 묶기 차이입니다. 오류가 아닙니다. |
| [셀 2]가 느리거나 메모리 부족 | 모델 자체가 약 620MB입니다. 다른 프로그램을 닫습니다. |
| `model` 변수 덮어쓰기 | 4-1의 `DummyGPTModel`이 담겨 있던 `model`을 진짜 `GPTModel`로 덮어씁니다. 4-7은 이 `model`을 씁니다. |
