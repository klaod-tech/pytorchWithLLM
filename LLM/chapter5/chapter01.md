# 5-1-1 GPT를 사용해 텍스트 생성하기

> 출처: 공식 예제 `ch05/01_main-chapter-code/ch05.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- 4장에서 만든 `GPTModel`을 불러와 다시 초기화하고, 텍스트를 생성해 봅니다.
- 훈련 비용을 줄이려고 문맥 길이를 1024에서 **256**으로 줄입니다.
- 텍스트와 토큰 ID를 오가는 편의 함수 `text_to_token_ids`, `token_ids_to_text`를 만듭니다. 5장 전체에서 씁니다.

## 준비

- 세팅 문서의 **5장 설치**(tensorflow, tqdm, `the-verdict.txt` 복사, GPT-2 124M 가중치)를 마쳐야 합니다.
- 노트북은 `ch05/01_main-chapter-code/` 폴더 안에 새로 만듭니다. 같은 폴더의 `previous_chapters.py`에서 `GPTModel`, `generate_text_simple`, `create_dataloader_v1`을 불러옵니다.
- 공식 노트북에 있는 아래 셀은 **옮기지 않습니다.** `previous_chapters.py`가 예제 폴더에 이미 있고, 윈도에는 `wget` 명령이 없기 때문입니다.

  ```
  # 깃허브에서 previous_chapters.py 파일을 다운로드합니다.
  !wget https://bit.ly/3HlFmc8 -O previous_chapters.py
  ```

---

## [셀 1] 라이브러리 버전 확인 (노트북 맨 앞 셀)

```python
from importlib.metadata import version

pkgs = ["matplotlib",
        "numpy",
        "tiktoken",
        "torch",
        "tensorflow" # OpenAI의 사전 훈련된 가중치를 위해서
       ]
for p in pkgs:
    print(f"{p} 버전: {version(p)}")
```

| 코드 | 하는 일 |
|---|---|
| `version(p)` | 패키지 버전을 확인합니다. 설치가 안 된 패키지가 있으면 `PackageNotFoundError`가 납니다. |

```
matplotlib 버전: 3.10.0
numpy 버전: 2.0.2
tiktoken 버전: 0.13.0
torch 버전: 2.11.0+cu128
tensorflow 버전: 2.20.0
```

> 버전 숫자는 설치한 시점에 따라 다릅니다. CPU 버전 파이토치면 `+cpu`로 나옵니다.

## [셀 2] GPT 모델 초기화

```python
import torch
from previous_chapters import GPTModel

GPT_CONFIG_124M = {
    "vocab_size": 50257,   # 어휘 사전 크기
    "context_length": 256, # 짧은 문맥 길이 (원본 길이: 1024)
    "emb_dim": 768,        # 임베딩 차원
    "n_heads": 12,         # 어텐션 헤드 개수
    "n_layers": 12,        # 층 개수
    "drop_rate": 0.1,      # 드롭아웃 비율
    "qkv_bias": False      # 쿼리-키-값 생성시 편향 사용 여부
}

torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.eval();  # 추론 시에는 드롭아웃을 비활성화합니다
```

| 코드 | 하는 일 |
|---|---|
| `from previous_chapters import GPTModel` | 4장에서 만든 `GPTModel`을 파일에서 불러옵니다. |
| `"context_length": 256` | 계산량을 줄이려고 원본(1024)보다 짧게 합니다. |
| `model.eval();` | 드롭아웃을 끕니다. 끝의 `;`는 주피터가 모델 구조를 길게 출력하지 않게 막습니다. |

출력 없음.

## [셀 3] 편의 함수와 텍스트 생성

```python
import tiktoken
from previous_chapters import generate_text_simple

def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0) # 배치 차원을 추가합니다.
    return encoded_tensor

def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0) # 배치 차원을 삭제합니다
    return tokenizer.decode(flat.tolist())

start_context = "Every effort moves you"
tokenizer = tiktoken.get_encoding("gpt2")

token_ids = generate_text_simple(
    model=model,
    idx=text_to_token_ids(start_context, tokenizer),
    max_new_tokens=10,
    context_size=GPT_CONFIG_124M["context_length"]
)

print("출력 텍스트:\n", token_ids_to_text(token_ids, tokenizer))
```

| 코드 | 하는 일 |
|---|---|
| `text_to_token_ids` | 텍스트 → 토큰 ID → `[1, 토큰 수]` 텐서로 바꿉니다. |
| `token_ids_to_text` | `[1, 토큰 수]` 텐서 → 배치 차원 제거 → 텍스트로 바꿉니다. |
| `generate_text_simple(...)` | 4-7에서 만든 그리디 생성 함수로 토큰 10개를 생성합니다. |

```
출력 텍스트:
 Every effort moves you rentingetic wasnم refres RexMeCHicular stren
```

> 아직 훈련하지 않아 의미 없는 단어가 나옵니다. 생성된 단어는 환경에 따라 다를 수 있습니다.

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| `PackageNotFoundError: tensorflow` ([셀 1]) | 세팅 문서의 5장 설치(`pip install tensorflow "tqdm>=4.66.1"`)를 진행합니다. |
| `ModuleNotFoundError: No module named 'previous_chapters'` | 노트북을 `ch05/01_main-chapter-code/` 폴더로 옮깁니다. 4장 폴더의 파일과 내용이 다르므로 꼭 5장 폴더여야 합니다. |
| 출력에 `GPTModel(...)` 구조가 길게 나옴 | `model.eval()` 뒤의 `;`를 빠뜨렸습니다. 결과에는 영향이 없습니다. |
