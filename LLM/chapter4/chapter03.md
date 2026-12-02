# 4-3 GELU 활성화 함수를 사용하는 피드 포워드 네트워크 구현하기

> 출처: 공식 예제 `ch04/01_main-chapter-code/ch04.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- **GELU**: ReLU와 비슷하지만 0 근처에서 부드럽게 휘는 활성화 함수입니다. 음수 입력에도 작은 값(과 그레이디언트)이 남습니다.
- 여기서는 tanh를 쓴 근사식으로 구현합니다(원본 GPT-2와 같은 방식).
- **피드 포워드 네트워크**: 선형(768 → 3072) → GELU → 선형(3072 → 768). 차원을 4배로 넓혔다 다시 줄여 표현력을 키웁니다.

## 준비

- `matplotlib`이 설치되어 있어야 합니다(세팅 문서 4장 설치).
- [chapter01.md](chapter01.md)의 [셀 2](`GPT_CONFIG_124M`)·[셀 3](`import torch.nn as nn`)을 먼저 실행해야 합니다.

---

## [셀 1] GELU 클래스

```python
class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))
```

| 코드 | 하는 일 |
|---|---|
| `0.5 * x * (1 + torch.tanh(...))` | GELU의 근사식 `0.5·x·(1 + tanh[√(2/π)·(x + 0.044715·x³)])`입니다. |
| `torch.pow(x, 3)` | x³입니다. |

출력 없음.

## [셀 2] GELU와 ReLU 그래프 비교

```python
import matplotlib.pyplot as plt

gelu, relu = GELU(), nn.ReLU()

# 샘플 데이터
x = torch.linspace(-3, 3, 100)
y_gelu, y_relu = gelu(x), relu(x)

plt.figure(figsize=(8, 3))
for i, (y, label) in enumerate(zip([y_gelu, y_relu], ["GELU", "ReLU"]), 1):
    plt.subplot(1, 2, i)
    plt.plot(x, y)
    plt.title(f"{label} activation function")
    plt.xlabel("x")
    plt.ylabel(f"{label}(x)")
    plt.grid(True)

plt.tight_layout()
plt.show()
```

| 코드 | 하는 일 |
|---|---|
| `torch.linspace(-3, 3, 100)` | -3부터 3까지 고르게 100개 점을 만듭니다. |
| `plt.subplot(1, 2, i)` | 한 줄에 그래프 두 개를 나란히 그립니다. |

> 그래프 2개(왼쪽 GELU, 오른쪽 ReLU)가 나옵니다. 실행 결과는 직접 확인합니다. GELU는 음수 쪽에서 살짝 아래로 내려갔다 0으로 다가가고, ReLU는 음수에서 정확히 0입니다.

## [셀 3] FeedForward 클래스

```python
class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)
```

| 코드 | 하는 일 |
|---|---|
| `nn.Linear(768, 4 * 768)` | 차원을 3072로 넓힙니다. |
| `GELU()` | 비선형성을 더합니다. |
| `nn.Linear(4 * 768, 768)` | 다시 768로 줄여 입력과 같은 모양으로 돌려줍니다. |

출력 없음.

## [셀 4] 임베딩 차원 확인

```python
print(GPT_CONFIG_124M["emb_dim"])
```

```
768
```

## [셀 5] FeedForward 통과시키기

```python
ffn = FeedForward(GPT_CONFIG_124M)

# 입력 크기: [batch_size, num_token, emb_size]
x = torch.rand(2, 3, 768)
out = ffn(x)
print(out.shape)
```

| 코드 | 하는 일 |
|---|---|
| `torch.rand(2, 3, 768)` | 배치 2, 토큰 3개, 768차원인 가짜 입력입니다. |
| `ffn(x)` | 토큰마다 따로 피드 포워드를 적용합니다. |

```
torch.Size([2, 3, 768])
```

> 입력과 출력의 모양이 같습니다. 그래서 여러 층을 쌓기 쉽습니다.

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| 그래프가 안 보임 | `plt.show()`까지 실행했는지 확인합니다. 커널이 가상환경인지도 확인합니다. |
| `torch.pi`가 없다는 오류 | 아주 오래된 파이토치(1.x)입니다. 세팅 문서대로 최신 2.x를 씁니다. |
| `x` 변수 덮어쓰기 | [셀 2]의 `x`(100개 점)를 [셀 5]에서 가짜 입력으로 덮어씁니다. 그래프를 다시 그리려면 [셀 2]를 다시 실행합니다. |
