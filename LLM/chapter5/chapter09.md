# 5-5 오픈AI에서 사전 훈련된 가중치 로드하기

> 출처: 공식 예제 `ch05/01_main-chapter-code/ch05.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- 큰 말뭉치로 직접 사전 훈련하는 대신, OpenAI가 공개한 **GPT-2 124M 가중치**를 우리가 만든 `GPTModel`에 복사합니다.
- 원본 가중치는 텐서플로 형식이라 `tensorflow`로 읽어 넘파이 배열 딕셔너리(`params`)로 만듭니다.
- 원본 GPT-2에 맞춰 설정을 두 가지 바꿉니다.

| 설정 | 5-1 ~ 5-4 | 5-5 (원본 GPT-2) |
|---|---|---|
| `context_length` | 256 | 1024 |
| `qkv_bias` | False | True |

- 원본 GPT-2는 **가중치 묶기**를 하므로 출력 층에도 토큰 임베딩 가중치(`wte`)를 넣습니다.

## 준비

- 세팅 문서의 **5장 설치**를 마쳐야 합니다: `tensorflow`, `tqdm` 설치, 그리고 5-4에서 `ch05/01_main-chapter-code/gpt2/124M/` 폴더에 가중치(약 500MB)를 내려받아 둔 상태.
- 공식 노트북에 있는 아래 두 셀은 **옮기지 않습니다.** 첫 번째는 주석뿐인 셀이고(세팅 문서에서 설치 완료), 두 번째는 `gpt_download.py`가 예제 폴더에 이미 있고 윈도에는 `wget`이 없기 때문입니다.

  ```
  # pip install tensorflow tqdm
  ```

  ```
  # 깃허브에서 gpt_download.py 파일을 다운로드합니다.
  !wget https://bit.ly/4kSEn1v -O gpt_download.py
  ```

- [chapter01.md](chapter01.md)의 [셀 1](`version`)·[셀 2]·[셀 3], [chapter07.md](chapter07.md)의 [셀 1](`generate`), [chapter08.md](chapter08.md)의 [셀 2](`device`)를 먼저 실행해야 합니다.

---

## [셀 1] tensorflow, tqdm 버전 확인

```python
print("텐서플로 버전:", version("tensorflow"))
print("tqdm 버전:", version("tqdm"))
```

```
텐서플로 버전: 2.20.0
tqdm 버전: 4.67.3
```

> 버전 숫자는 설치한 시점에 따라 다릅니다.

## [셀 2] 내려받기 함수 불러오기

```python
from gpt_download import download_and_load_gpt2
```

| 코드 | 하는 일 |
|---|---|
| `from gpt_download import ...` | 같은 폴더의 `gpt_download.py`에서 함수를 불러옵니다. 이때 tensorflow도 함께 불러오므로 몇 초 걸리고 안내 메시지가 나올 수 있습니다. |

출력 없음(tensorflow 안내 메시지가 나올 수 있음).

## [셀 3] GPT-2 124M 가중치 불러오기

```python
settings, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")
```

| 코드 | 하는 일 |
|---|---|
| `model_size="124M"` | 가장 작은 GPT-2를 고릅니다. "355M", "774M", "1558M"도 가능합니다. |
| `models_dir="gpt2"` | `gpt2/124M/` 폴더에 파일 7개를 받거나, 이미 있으면 그대로 씁니다. |
| `settings`, `params` | 모델 설정 딕셔너리와 가중치 딕셔너리를 돌려줍니다. |

```
checkpoint: 100%|██████████| 77.0/77.0 [00:00<00:00, 130kiB/s]
encoder.json: 100%|██████████| 1.04M/1.04M [00:01<00:00, 652kiB/s]
hparams.json: 100%|██████████| 90.0/90.0 [00:00<00:00, 127kiB/s]
model.ckpt.data-00000-of-00001: 100%|██████████| 498M/498M [02:49<00:00, 2.94MiB/s]
model.ckpt.index: 100%|██████████| 5.21k/5.21k [00:00<00:00, 14.1MiB/s]
model.ckpt.meta: 100%|██████████| 471k/471k [00:01<00:00, 339kiB/s]
vocab.bpe: 100%|██████████| 456k/456k [00:01<00:00, 384kiB/s]
```

> 위는 처음 내려받을 때의 출력입니다. 세팅 문서 5-4에서 미리 받았다면 진행 막대 대신 파일마다 `File already exists and is up-to-date: ...`가 나오고 바로 끝납니다.

## [셀 4] 설정 확인

```python
print("설정:", settings)
```

```
설정: {'n_vocab': 50257, 'n_ctx': 1024, 'n_embd': 768, 'n_head': 12, 'n_layer': 12}
```

## [셀 5] 가중치 딕셔너리 키 확인

```python
print("파라미터 딕셔너리 키:", params.keys())
```

| 키 | 뜻 |
|---|---|
| `wte` | 토큰 임베딩 |
| `wpe` | 위치 임베딩 |
| `blocks` | 트랜스포머 블록 12개의 가중치 |
| `g`, `b` | 최종 층 정규화의 scale, shift |

```
파라미터 딕셔너리 키: dict_keys(['blocks', 'b', 'g', 'wpe', 'wte'])
```

## [셀 6] 토큰 임베딩 가중치 보기

```python
print(params["wte"])
print("토큰 임베딩 가중치 텐서의 차원:", params["wte"].shape)
```

```
[[-0.11010301 -0.03926672  0.03310751 ... -0.1363697   0.01506208
   0.04531523]
 [ 0.04034033 -0.04861503  0.04624869 ...  0.08605453  0.00253983
   0.04318958]
 ...
 [ 0.05135201 -0.02768905  0.0499369  ...  0.00704835  0.15519823
   0.12067825]]
토큰 임베딩 가중치 텐서의 차원: (50257, 768)
```

> 넘파이 배열이라 `tensor(...)`가 아니라 `[[...]]` 형태로 출력됩니다.

## [셀 7] 원본 GPT-2 설정으로 모델 만들기

```python
# 딕셔너리로 모델 설정을 저장합니다.
model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}

# 기본 설정을 특정 값으로 업데이트합니다.
model_name = "gpt2-small (124M)"  # 모델 이름
NEW_CONFIG = GPT_CONFIG_124M.copy()
NEW_CONFIG.update(model_configs[model_name])
NEW_CONFIG.update({"context_length": 1024, "qkv_bias": True})

gpt = GPTModel(NEW_CONFIG)
gpt.eval();
```

| 코드 | 하는 일 |
|---|---|
| `model_configs` | GPT-2 네 가지 크기의 차원·층·헤드 수입니다. |
| `GPT_CONFIG_124M.copy()` | 원래 설정을 복사해서 바꿉니다(원본은 그대로 둠). |
| `{"context_length": 1024, "qkv_bias": True}` | 원본 GPT-2와 같게 맞춥니다. |
| `gpt = GPTModel(NEW_CONFIG)` | 가중치를 받을 빈 모델입니다. |

출력 없음.

## [셀 8] 크기 확인 후 가중치를 Parameter로 바꾸는 함수

```python
def assign(left, right):
    if left.shape != right.shape:
        raise ValueError(f"크기가 다릅니다. left: {left.shape}, right: {right.shape}")
    return torch.nn.Parameter(torch.tensor(right))
```

| 코드 | 하는 일 |
|---|---|
| `if left.shape != right.shape` | 우리 모델 가중치와 원본 가중치의 모양이 다르면 바로 오류를 냅니다. |
| `torch.nn.Parameter(torch.tensor(right))` | 넘파이 배열을 파이토치 파라미터로 바꿉니다. |

출력 없음.

## [셀 9] 원본 가중치를 모델에 복사

```python
import numpy as np

def load_weights_into_gpt(gpt, params):
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params['wpe'])
    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params['wte'])

    for b in range(len(params["blocks"])):
        q_w, k_w, v_w = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["w"], 3, axis=-1)
        gpt.trf_blocks[b].att.W_query.weight = assign(
            gpt.trf_blocks[b].att.W_query.weight, q_w.T)
        gpt.trf_blocks[b].att.W_key.weight = assign(
            gpt.trf_blocks[b].att.W_key.weight, k_w.T)
        gpt.trf_blocks[b].att.W_value.weight = assign(
            gpt.trf_blocks[b].att.W_value.weight, v_w.T)

        q_b, k_b, v_b = np.split(
            (params["blocks"][b]["attn"]["c_attn"])["b"], 3, axis=-1)
        gpt.trf_blocks[b].att.W_query.bias = assign(
            gpt.trf_blocks[b].att.W_query.bias, q_b)
        gpt.trf_blocks[b].att.W_key.bias = assign(
            gpt.trf_blocks[b].att.W_key.bias, k_b)
        gpt.trf_blocks[b].att.W_value.bias = assign(
            gpt.trf_blocks[b].att.W_value.bias, v_b)

        gpt.trf_blocks[b].att.out_proj.weight = assign(
            gpt.trf_blocks[b].att.out_proj.weight,
            params["blocks"][b]["attn"]["c_proj"]["w"].T)
        gpt.trf_blocks[b].att.out_proj.bias = assign(
            gpt.trf_blocks[b].att.out_proj.bias,
            params["blocks"][b]["attn"]["c_proj"]["b"])

        gpt.trf_blocks[b].ff.layers[0].weight = assign(
            gpt.trf_blocks[b].ff.layers[0].weight,
            params["blocks"][b]["mlp"]["c_fc"]["w"].T)
        gpt.trf_blocks[b].ff.layers[0].bias = assign(
            gpt.trf_blocks[b].ff.layers[0].bias,
            params["blocks"][b]["mlp"]["c_fc"]["b"])
        gpt.trf_blocks[b].ff.layers[2].weight = assign(
            gpt.trf_blocks[b].ff.layers[2].weight,
            params["blocks"][b]["mlp"]["c_proj"]["w"].T)
        gpt.trf_blocks[b].ff.layers[2].bias = assign(
            gpt.trf_blocks[b].ff.layers[2].bias,
            params["blocks"][b]["mlp"]["c_proj"]["b"])

        gpt.trf_blocks[b].norm1.scale = assign(
            gpt.trf_blocks[b].norm1.scale,
            params["blocks"][b]["ln_1"]["g"])
        gpt.trf_blocks[b].norm1.shift = assign(
            gpt.trf_blocks[b].norm1.shift,
            params["blocks"][b]["ln_1"]["b"])
        gpt.trf_blocks[b].norm2.scale = assign(
            gpt.trf_blocks[b].norm2.scale,
            params["blocks"][b]["ln_2"]["g"])
        gpt.trf_blocks[b].norm2.shift = assign(
            gpt.trf_blocks[b].norm2.shift,
            params["blocks"][b]["ln_2"]["b"])

    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])
    gpt.out_head.weight = assign(gpt.out_head.weight, params["wte"])


load_weights_into_gpt(gpt, params)
gpt.to(device);
```

| 코드 | 하는 일 |
|---|---|
| `params['wpe']`, `params['wte']` | 위치·토큰 임베딩을 복사합니다. |
| `np.split(...["c_attn"]["w"], 3, axis=-1)` | 원본은 쿼리·키·값 가중치가 하나로 붙어 있어서 세 조각으로 나눕니다. |
| `q_w.T` | 원본(텐서플로)과 `nn.Linear`의 가중치 저장 방향이 반대라 전치합니다. |
| `c_proj` (attn) | 멀티 헤드 어텐션의 `out_proj`입니다. |
| `mlp` `c_fc`, `c_proj` | 피드 포워드의 첫 번째(`layers[0]`), 두 번째(`layers[2]`) 선형 층입니다. `layers[1]`은 GELU라 가중치가 없습니다. |
| `ln_1`, `ln_2` (`g`, `b`) | 층 정규화의 `scale`, `shift`입니다. |
| `gpt.out_head.weight = ... params["wte"]` | 가중치 묶기: 출력 층에 토큰 임베딩 가중치를 그대로 씁니다. |
| `gpt.to(device);` | 모델을 장치로 옮깁니다. 실습 환경에서는 CPU입니다. |

출력 없음.

## [셀 10] 사전 훈련된 GPT-2로 텍스트 생성

```python
torch.manual_seed(123)

token_ids = generate(
    model=gpt,
    idx=text_to_token_ids("Every effort moves you", tokenizer).to(device),
    max_new_tokens=25,
    context_size=NEW_CONFIG["context_length"],
    top_k=50,
    temperature=1.5
)

print("출력 텍스트:\n", token_ids_to_text(token_ids, tokenizer))
```

| 코드 | 하는 일 |
|---|---|
| `model=gpt` | 원본 가중치를 넣은 모델로 생성합니다. |
| `top_k=50, temperature=1.5` | 상위 50개 중에서, 조금 평평한 분포로 샘플링합니다. |

```
출력 텍스트:
 Every effort moves you as far as the hand can go until the end of your turn unless something happens

This would remove you from a battle
```

> 문법이 맞는 문장이 나오면 가중치가 제대로 들어간 것입니다. 샘플링이라 문장은 환경에 따라 다를 수 있습니다.

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| `ModuleNotFoundError: No module named 'gpt_download'` | 노트북을 `ch05/01_main-chapter-code/` 폴더로 옮깁니다. |
| `ModuleNotFoundError: No module named 'tensorflow'` | 세팅 문서 5-1(`pip install tensorflow "tqdm>=4.66.1"`)을 진행하고 Kernel → Restart 합니다. |
| tensorflow `oneDNN ...` 메시지 여러 줄 | 안내 메시지라 무시합니다. |
| [셀 3]에서 내려받기 시작함 (500MB) | `gpt2` 폴더가 노트북과 같은 폴더에 없는 것입니다. 세팅 문서 5-4를 `ch05/01_main-chapter-code`에서 실행했는지 확인하거나 그대로 기다립니다. |
| `ValueError: 크기가 다릅니다` | `NEW_CONFIG`에 `qkv_bias: True` 또는 `context_length: 1024`가 빠졌습니다. [셀 7]을 다시 실행합니다. |
| 생성 문장이 이상하게 깨짐 | 가중치 복사 중 하나가 잘못된 것입니다. [셀 9]의 `.T`(전치)가 빠지지 않았는지 확인합니다. |
| `NameError: name 'version' is not defined` ([셀 1]) | [chapter01.md](chapter01.md)의 [셀 1]을 먼저 실행합니다. |
| `NameError: name 'device' is not defined` | [chapter08.md](chapter08.md)의 [셀 2] 또는 [chapter03.md](chapter03.md)의 [셀 10]을 먼저 실행합니다. |
