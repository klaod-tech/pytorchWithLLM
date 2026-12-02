# 5-1-3 훈련 세트와 검증 세트의 손실 계산하기

> 출처: 공식 예제 `ch05/01_main-chapter-code/ch05.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- 2장의 단편 소설 *The Verdict*(토큰 5,145개)를 훈련 90% / 검증 10%로 나눕니다.
- 2장의 `create_dataloader_v1`으로 길이 256짜리 샘플을 만들고, 배치마다 크로스 엔트로피 손실을 계산합니다.
- 아직 훈련 전이라 손실이 약 11입니다. 5-2에서 이 값을 낮춥니다.

## 준비

- `the-verdict.txt`가 5장 폴더에 있어야 합니다(세팅 문서 5-3에서 복사). 없으면 [셀 1]이 내려받습니다.
- [chapter01.md](chapter01.md)의 [셀 2](`model`, `GPT_CONFIG_124M`)·[셀 3](`tokenizer`)을 먼저 실행해야 합니다.

---

## [셀 1] 소설 파일 읽기 (없으면 내려받기)

```python
import os
import requests

file_path = "the-verdict.txt"
url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt"

if not os.path.exists(file_path):
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    text_data = response.text
    with open(file_path, "w", encoding="utf-8") as file:
        file.write(text_data)
else:
    with open(file_path, "r", encoding="utf-8") as file:
        text_data = file.read()

# 책에서는 다음 코드를 사용했지만 VPN을 사용하는 경우 urllib가 문제를 일으킬 수 있습니다.
# 따라서 더 안정적인 `requests` 패키지를 사용합니다.

# import os
# import urllib.request

# file_path = "the-verdict.txt"
# url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt"

# if not os.path.exists(file_path):
#     with urllib.request.urlopen(url) as response:
#         text_data = response.read().decode('utf-8')
#     with open(file_path, "w", encoding="utf-8") as file:
#         file.write(text_data)
# else:
#     with open(file_path, "r", encoding="utf-8") as file:
#         text_data = file.read()
```

| 코드 | 하는 일 |
|---|---|
| `if not os.path.exists(file_path)` | 파일이 없을 때만 내려받아 저장합니다. |
| `else: ... file.read()` | 파일이 있으면 읽기만 합니다. 세팅 문서대로 복사했다면 이쪽이 실행됩니다. |
| `# ...` 주석 부분 | 책에 실린 `urllib` 방식입니다. 실행되지 않습니다. |

출력 없음.

## [셀 2] 앞부분 확인

```python
# 처음 99개 문자
print(text_data[:99])
```

```
I HAD always thought Jack Gisburn rather a cheap genius--though a good fellow enough--so it was no 
```

## [셀 3] 뒷부분 확인

```python
# 마지막 99개 문자
print(text_data[-99:])
```

```
it for me! The Strouds stand alone, and happen once--but there's no exterminating our kind of art."
```

## [셀 4] 문자 수와 토큰 수

```python
total_characters = len(text_data)
total_tokens = len(tokenizer.encode(text_data))

print("문자:", total_characters)
print("토큰:", total_tokens)
```

| 코드 | 하는 일 |
|---|---|
| `tokenizer.encode(text_data)` | GPT-2 BPE로 토큰화해서 개수를 셉니다. |

```
문자: 20479
토큰: 5145
```

## [셀 5] 훈련/검증 데이터 로더 만들기

```python
from previous_chapters import create_dataloader_v1

# 훈련 세트 비율
train_ratio = 0.90
split_idx = int(train_ratio * len(text_data))
train_data = text_data[:split_idx]
val_data = text_data[split_idx:]


torch.manual_seed(123)

train_loader = create_dataloader_v1(
    train_data,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=True,
    shuffle=True,
    num_workers=0
)

val_loader = create_dataloader_v1(
    val_data,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=False,
    shuffle=False,
    num_workers=0
)
```

| 코드 | 하는 일 |
|---|---|
| `split_idx = int(0.90 * len(text_data))` | **문자** 기준 90% 지점에서 자릅니다. |
| `max_length=256`, `stride=256` | 길이 256 샘플을 겹치지 않게 만듭니다. |
| 훈련: `shuffle=True`, `drop_last=True` | 순서를 섞고, 2개가 안 되는 마지막 배치는 버립니다. |
| 검증: `shuffle=False`, `drop_last=False` | 평가용이라 섞지 않고 모두 씁니다. |

출력 없음.

## [셀 6] 토큰 수가 충분한지 검사

```python
# 유효성 검사
if total_tokens * (train_ratio) < GPT_CONFIG_124M["context_length"]:
    print("훈련 데이터 로더에 토큰이 충분하지 않습니다. "
          "`GPT_CONFIG_124M['context_length']`를 낮추거나 "
          "`training_ratio`를 증가시키세요.")

if total_tokens * (1-train_ratio) < GPT_CONFIG_124M["context_length"]:
    print("훈련 데이터 로더에 토큰이 충분하지 않습니다. "
          "`GPT_CONFIG_124M['context_length']`를 낮추거나 "
          "`training_ratio`를 증가시키세요.")
```

| 코드 | 하는 일 |
|---|---|
| `total_tokens * train_ratio < 256` | 샘플 하나도 못 만들 만큼 데이터가 적으면 경고를 출력합니다. |

출력 없음(문제가 없으면 아무것도 출력하지 않습니다).

## [셀 7] 배치 모양 확인

```python
print("훈련 데이터 로더:")
for x, y in train_loader:
    print(x.shape, y.shape)

print("\n검증 데이터 로더:")
for x, y in val_loader:
    print(x.shape, y.shape)
```

```
훈련 데이터 로더:
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])
torch.Size([2, 256]) torch.Size([2, 256])

검증 데이터 로더:
torch.Size([2, 256]) torch.Size([2, 256])
```

> 훈련 배치 9개, 검증 배치 1개입니다.

## [셀 8] 토큰 수 확인

```python
train_tokens = 0
for input_batch, target_batch in train_loader:
    train_tokens += input_batch.numel()

val_tokens = 0
for input_batch, target_batch in val_loader:
    val_tokens += input_batch.numel()

print("훈련 토큰 수:", train_tokens)
print("검증 토큰 수:", val_tokens)
print("모든 토큰 수:", train_tokens + val_tokens)
```

| 코드 | 하는 일 |
|---|---|
| `input_batch.numel()` | 배치 안의 토큰 수(2 × 256 = 512)입니다. |

```
훈련 토큰 수: 4608
검증 토큰 수: 512
모든 토큰 수: 5120
```

## [셀 9] 손실 계산 함수 두 개

```python
def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
    return loss


def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        # num_batches가 데이터 로더에 있는 배치 개수보다 크면
        # 배치 횟수를 데이터 로더에 있는 총 배치 개수로 맞춥니다.
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches
```

| 코드 | 하는 일 |
|---|---|
| `calc_loss_batch` | 배치 하나를 장치로 옮기고 5-1-2처럼 펼쳐서 크로스 엔트로피를 구합니다. |
| `calc_loss_loader` | 데이터 로더에서 `num_batches`개 배치의 손실 평균을 구합니다. 지정하지 않으면 전체 배치를 씁니다. |
| `return float("nan")` | 데이터 로더가 비어 있으면 NaN을 돌려줍니다. |

출력 없음.

## [셀 10] 장치 선택과 초기 손실

```python
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    # 파이토치 2.9 이상에서는 mps 결과가 안정적입니다.
    major, minor = map(int, torch.__version__.split(".")[:2])
    if (major, minor) >= (2, 9):
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
else:
    device = torch.device("cpu")

print(f"Using {device} device.")


model.to(device) # nn.Module 클래스의 경우 model = model.to(device)로 할당할 필요가 없습니다.

torch.manual_seed(123) # 데이터 로더에서 셔플링이 일어나므로 재현가능성을 위해 설정합니다.

with torch.no_grad(): # 모델을 아직 훈련하지 않으므로 효율성을 위해 그레이디언트 추적을 끕니다.
    train_loss = calc_loss_loader(train_loader, model, device)
    val_loss = calc_loss_loader(val_loader, model, device)

print("훈련 손실:", train_loss)
print("검증 손실:", val_loss)
```

| 코드 | 하는 일 |
|---|---|
| `torch.cuda.is_available()` | NVIDIA GPU가 있으면 GPU를 씁니다. |
| `torch.backends.mps.is_available()` | 맥(애플 실리콘) GPU입니다. 윈도에서는 해당 없습니다. |
| `device = torch.device("cpu")` | 둘 다 없으면 CPU를 씁니다. 실습 환경(CPU)에서는 이쪽입니다. |
| `model.to(device)` | 모델을 선택한 장치로 옮깁니다. |

```
Using cuda device.
훈련 손실: 10.987583266364204
검증 손실: 10.98110580444336
```

> 노트북은 GPU에서 실행한 결과입니다. CPU 환경에서는 `Using cpu device.`로 나오고, 손실 값은 약 11 근처로 비슷하게 나옵니다.

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| `Using cpu device.` | 실습 환경은 CPU라 정상입니다. 코드는 바꾸지 않아도 됩니다. |
| 손실이 약 11인 이유 | 무작위 모델이면 50257개 중 하나를 고르는 셈이라 ln(50257) ≈ 10.8 근처가 나옵니다. |
| [셀 6] 문구의 `training_ratio` | 노트북 문구 그대로입니다. 실제 변수 이름은 `train_ratio`입니다. |
| `ModuleNotFoundError: No module named 'previous_chapters'` | 노트북을 `ch05/01_main-chapter-code/` 폴더로 옮깁니다. |
