# 4-1 구조 구현하기

> 출처: 공식 예제 `ch04/01_main-chapter-code/ch04.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- 가장 작은 GPT-2(파라미터 1억 2,400만 개) 설정으로 모델의 **뼈대**를 먼저 만듭니다.
- 트랜스포머 블록과 층 정규화는 아직 **빈 껍데기(Dummy)**로 두고, 4-2 ~ 4-5에서 하나씩 채웁니다.
- 흐름: 토큰 ID → 토큰 임베딩 + 위치 임베딩 → 드롭아웃 → 트랜스포머 블록 × 12 → 최종 층 정규화 → 출력 층(어휘사전 크기의 로짓)

| 설정 키 | 값 | 뜻 |
|---|---|---|
| `vocab_size` | 50257 | BPE 어휘사전 크기 |
| `context_length` | 1024 | 입력 토큰 최대 개수 |
| `emb_dim` | 768 | 임베딩 차원 |
| `n_heads` | 12 | 어텐션 헤드 수 |
| `n_layers` | 12 | 트랜스포머 블록 수 |
| `drop_rate` | 0.1 | 드롭아웃 비율 |
| `qkv_bias` | False | 쿼리·키·값 선형 층의 편향 사용 여부 |

## 준비

- 세팅 문서의 **4장 설치**(`matplotlib`)를 마쳐야 합니다(4-3에서 그래프를 그림).
- 노트북은 `ch04/01_main-chapter-code/` 폴더 안에 새로 만듭니다. 4-5에서 같은 폴더의 `previous_chapters.py`를 불러옵니다.

---

## [셀 1] 라이브러리 버전 확인 (노트북 맨 앞 셀)

```python
from importlib.metadata import version

print("맷플롯립 버전:", version("matplotlib"))
print("파이토치 버전:", version("torch"))
print("tiktoken 버전:", version("tiktoken"))
```

```
맷플롯립 버전: 3.10.0
파이토치 버전: 2.11.0+cu128
tiktoken 버전: 0.13.0
```

> 버전 숫자는 설치한 시점에 따라 다릅니다. CPU 버전이면 `+cpu`로 나옵니다.

## [셀 2] GPT-2 124M 설정

```python
GPT_CONFIG_124M = {
    "vocab_size": 50257,    # 어휘사전 크기
    "context_length": 1024, # 문맥 길이
    "emb_dim": 768,         # 임베딩 차원
    "n_heads": 12,          # 어텐션 헤드 개수
    "n_layers": 12,         # 층 개수
    "drop_rate": 0.1,       # 드롭아웃 비율
    "qkv_bias": False       # 쿼리, 키, 값을 만들 때 편향 포함 여부
}
```

| 코드 | 하는 일 |
|---|---|
| `GPT_CONFIG_124M = {...}` | 모델 크기를 정하는 설정을 딕셔너리 하나에 모읍니다. 이후 모든 클래스가 이 딕셔너리(`cfg`)를 받습니다. |

출력 없음.

## [셀 3] DummyGPTModel (뼈대)

```python
import torch
import torch.nn as nn


class DummyGPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        # Use a placeholder for TransformerBlock
        self.trf_blocks = nn.Sequential(
            *[DummyTransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        # Use a placeholder for LayerNorm
        self.final_norm = DummyLayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


class DummyTransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # 더미 클래스

    def forward(self, x):
        # 이 블록은 아무것도 하지 않고 입력을 그냥 반환합니다.
        return x


class DummyLayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        # 층 정규화 인터페이스를 흉내내기 위한 매개변수

    def forward(self, x):
        # 이 블록은 아무것도 하지 않고 입력을 그냥 반환합니다.
        return x
```

| 코드 | 하는 일 |
|---|---|
| `self.tok_emb`, `self.pos_emb` | 2장에서 만든 토큰 임베딩과 위치 임베딩입니다. |
| `nn.Sequential(*[... for _ in range(12)])` | 트랜스포머 블록 12개를 차례로 연결합니다. `*`는 리스트를 풀어서 넘깁니다. |
| `self.out_head` | 768차원 벡터를 어휘사전 크기(50257)의 점수(로짓)로 바꿉니다. |
| `torch.arange(seq_len, device=in_idx.device)` | 위치 번호 0, 1, 2 …를 입력과 같은 장치(CPU/GPU)에 만듭니다. |
| `DummyTransformerBlock`, `DummyLayerNorm` | 입력을 그대로 돌려주는 빈 클래스입니다. 뼈대만 확인하려는 용도입니다. |

출력 없음.

## [셀 4] 입력 배치 만들기

```python
import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")

batch = []

txt1 = "Every effort moves you"
txt2 = "Every day holds a"

batch.append(torch.tensor(tokenizer.encode(txt1)))
batch.append(torch.tensor(tokenizer.encode(txt2)))
batch = torch.stack(batch, dim=0)
print(batch)
```

| 코드 | 하는 일 |
|---|---|
| `tokenizer.encode(txt1)` | 문장을 GPT-2 토큰 ID로 바꿉니다. 두 문장 모두 토큰 4개입니다. |
| `torch.stack(batch, dim=0)` | 두 문장을 쌓아 `[2, 4]` 배치를 만듭니다. |

```
tensor([[6109, 3626, 6100,  345],
        [6109, 1110, 6622,  257]])
```

## [셀 5] 뼈대 모델에 통과시키기

```python
torch.manual_seed(123)
model = DummyGPTModel(GPT_CONFIG_124M)

logits = model(batch)
print("출력 크기:", logits.shape)
print(logits)
```

| 코드 | 하는 일 |
|---|---|
| `model(batch)` | 토큰마다 50257개 점수(로짓)를 돌려줍니다. |

```
출력 크기: torch.Size([2, 4, 50257])
tensor([[[-1.2034,  0.3201, -0.7130,  ..., -1.5548, -0.2390, -0.4667],
         [-0.1192,  0.4539, -0.4432,  ...,  0.2392,  1.3469,  1.2430],
         [ 0.5307,  1.6720, -0.4695,  ...,  1.1966,  0.0111,  0.5835],
         [ 0.0139,  1.6755, -0.3388,  ...,  1.1586, -0.0435, -1.0400]],

        [[-1.0908,  0.1798, -0.9484,  ..., -1.6047,  0.2439, -0.4530],
         [-0.7860,  0.5581, -0.0610,  ...,  0.4835, -0.0077,  1.6621],
         [ 0.3567,  1.2698, -0.6398,  ..., -0.0162, -0.1296,  0.3717],
         [-0.2407, -0.7349, -0.5102,  ...,  2.0057, -0.3694,  0.1814]]],
       grad_fn=<UnsafeViewBackward0>)
```

> 모양 `[2, 4, 50257]`은 항상 같지만, 숫자는 운영체제에 따라 다를 수 있습니다(드롭아웃 동작 차이).

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| 로짓 숫자가 문서와 다름 | 정상입니다. 노트북은 리눅스에서 실행한 결과이고, 윈도에서는 `nn.Dropout` 동작이 달라 값이 다를 수 있습니다. 모양만 맞으면 됩니다. |
| `ModuleNotFoundError: No module named 'matplotlib'` ([셀 1]) | 세팅 문서의 4장 설치(`pip install "matplotlib>=3.7.1"`)를 진행합니다. |
| 출력의 마지막 차원이 50257인 이유 | 다음에 올 토큰 후보가 어휘사전 전체(50257개)이기 때문입니다. |
