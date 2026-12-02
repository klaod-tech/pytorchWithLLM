# 4-5 어텐션과 선형 층을 트랜스포머 블록에 연결하기

> 출처: 공식 예제 `ch04/01_main-chapter-code/ch04.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- **트랜스포머 블록** = 지금까지 만든 부품의 조합입니다.

| 순서 | 부분 1 (어텐션) | 부분 2 (피드 포워드) |
|---|---|---|
| 1 | 층 정규화 `norm1` | 층 정규화 `norm2` |
| 2 | 멀티 헤드 어텐션 (3장) | 피드 포워드 (4-3) |
| 3 | 드롭아웃 | 드롭아웃 |
| 4 | 숏컷: 블록 입력을 더함 | 숏컷: 부분 2 입력을 더함 |

- 층 정규화를 어텐션·피드 포워드 **앞**에 두는 방식(Pre-LayerNorm)입니다.
- 입력과 출력 모양이 같아서 블록을 12개 쌓을 수 있습니다.

## 준비

- 추가 설치 없음.
- `MultiHeadAttention`은 같은 폴더의 `previous_chapters.py`에서 불러옵니다. 노트북이 `ch04/01_main-chapter-code/` 폴더에 있어야 합니다.
- 공식 노트북에 있는 아래 셀은 **옮기지 않습니다.** `previous_chapters.py`가 예제 폴더에 이미 있고, 윈도에는 `wget` 명령이 없기 때문입니다.

  ```
  # 깃허브에서 previous_chapters.py 파일을 다운로드합니다.
  !wget https://bit.ly/43BW1j3 -O previous_chapters.py
  ```

- [chapter01.md](chapter01.md)의 [셀 2](`GPT_CONFIG_124M`), [chapter02.md](chapter02.md)의 [셀 5](`LayerNorm`), [chapter03.md](chapter03.md)의 [셀 3](`FeedForward`)을 먼저 실행해야 합니다.

---

## [셀 1] TransformerBlock 클래스

```python
from previous_chapters import MultiHeadAttention


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # 어텐션 블록을 위한 숏컷 연결
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)  # 크기: [batch_size, num_tokens, emb_size]
        x = self.drop_shortcut(x)
        x = x + shortcut  # 원래 입력을 더합니다.

        # 피드 포워드 블록을 위한 숏컷 연결
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # 원래 입력을 더합니다.

        return x
```

| 코드 | 하는 일 |
|---|---|
| `from previous_chapters import MultiHeadAttention` | 3-6-2에서 만든 클래스를 파일에서 불러옵니다. |
| `MultiHeadAttention(d_in=768, d_out=768, ...)` | 입력과 출력 차원을 모두 768로 둡니다. 헤드 12개면 헤드당 64차원입니다. |
| `shortcut = x` ... `x = x + shortcut` | 숏컷 연결입니다. 부분 1과 부분 2에 한 번씩 있습니다. |
| `self.drop_shortcut` | 어텐션·피드 포워드 출력에 드롭아웃을 적용합니다. |

출력 없음.

## [셀 2] 트랜스포머 블록에 통과시키기

```python
torch.manual_seed(123)

x = torch.rand(2, 4, 768)  # 크기: [batch_size, num_tokens, emb_dim]
block = TransformerBlock(GPT_CONFIG_124M)
output = block(x)

print("입력 크기:", x.shape)
print("출력 크기:", output.shape)
```

| 코드 | 하는 일 |
|---|---|
| `torch.rand(2, 4, 768)` | 배치 2, 토큰 4개, 768차원인 가짜 입력입니다. |
| `block(x)` | 트랜스포머 블록 하나를 통과시킵니다. |

```
입력 크기: torch.Size([2, 4, 768])
출력 크기: torch.Size([2, 4, 768])
```

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| `ModuleNotFoundError: No module named 'previous_chapters'` | 노트북이 `ch04/01_main-chapter-code/` 폴더 밖에 있습니다. 노트북을 그 폴더로 옮깁니다. |
| `'wget'은(는) ... 인식되지 않습니다` | 공식 노트북의 `!wget` 셀을 실행한 것입니다. 파일이 이미 있으므로 이 셀은 건너뜁니다. |
| 출력 모양이 입력과 같은 이유 | 어텐션과 피드 포워드 모두 768 → 768이고, 숏컷으로 더하려면 모양이 같아야 하기 때문입니다. |
