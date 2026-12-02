# 2-6 슬라이딩 윈도로 데이터 샘플링하기

> 출처: 공식 예제 `ch02/01_main-chapter-code/ch02.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- LLM은 **다음 토큰을 예측**하도록 훈련합니다. 그래서 타깃은 입력을 오른쪽으로 한 칸 민 것입니다.
- 긴 텍스트를 일정 길이(`max_length`)로 잘라 입력-타깃 쌍을 만들고, 창을 `stride`만큼 옮기며 반복합니다(슬라이딩 윈도).
- 파이토치의 `Dataset`과 `DataLoader`로 묶어서 배치 단위로 꺼냅니다.

| 인자 | 뜻 |
|---|---|
| `max_length` | 샘플 하나의 토큰 수(문맥 길이) |
| `stride` | 다음 샘플로 넘어갈 때 창을 옮기는 칸 수. `max_length`와 같으면 겹치지 않습니다. |
| `batch_size` | 한 번에 꺼내는 샘플 수 |

## 준비

- 추가 설치 없음.
- [chapter04.md](chapter04.md)의 [셀 1](GPT-2 `tokenizer`)을 먼저 실행해야 합니다.

---

## [셀 1] 소설 전체를 BPE로 인코딩

```python
with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

enc_text = tokenizer.encode(raw_text)
print(len(enc_text))
```

| 코드 | 하는 일 |
|---|---|
| `tokenizer.encode(raw_text)` | 2-5의 GPT-2 토크나이저로 소설 전체를 토큰 ID로 바꿉니다. |

```
5145
```

> 2-2의 단순 토큰화(4690개)보다 많습니다. BPE는 공백도 포함하고 단어를 쪼개기도 하기 때문입니다.

## [셀 2] 앞 50개 토큰 건너뛰기

```python
enc_sample = enc_text[50:]
```

| 코드 | 하는 일 |
|---|---|
| `enc_text[50:]` | 예시를 더 흥미롭게 보이려고 앞 50개를 빼고 씁니다. |

출력 없음.

## [셀 3] 입력과 타깃 만들기

```python
context_size = 4

x = enc_sample[:context_size]
y = enc_sample[1:context_size+1]

print(f"x: {x}")
print(f"y:      {y}")
```

| 코드 | 하는 일 |
|---|---|
| `enc_sample[:context_size]` | 앞 4개 토큰을 입력으로 씁니다. |
| `enc_sample[1:context_size+1]` | 한 칸 뒤에서 시작하는 4개 토큰을 타깃으로 씁니다. |

```
x: [290, 4920, 2241, 287]
y:      [4920, 2241, 287, 257]
```

## [셀 4] 다음 토큰 예측 과정 (ID)

```python
for i in range(1, context_size+1):
    context = enc_sample[:i]
    desired = enc_sample[i]

    print(context, "---->", desired)
```

| 코드 | 하는 일 |
|---|---|
| `context = enc_sample[:i]` | 앞에서부터 i개 토큰을 문맥으로 봅니다. |
| `desired = enc_sample[i]` | 그 바로 다음 토큰이 맞혀야 할 정답입니다. |

```
[290] ----> 4920
[290, 4920] ----> 2241
[290, 4920, 2241] ----> 287
[290, 4920, 2241, 287] ----> 257
```

## [셀 5] 다음 토큰 예측 과정 (텍스트)

```python
for i in range(1, context_size+1):
    context = enc_sample[:i]
    desired = enc_sample[i]

    print(tokenizer.decode(context), "---->", tokenizer.decode([desired]))
```

| 코드 | 하는 일 |
|---|---|
| `tokenizer.decode([desired])` | `decode`는 리스트를 받으므로 정수 하나를 `[ ]`로 감쌉니다. |

```
 and ---->  established
 and established ---->  himself
 and established himself ---->  in
 and established himself in ---->  a
```

## [셀 6] 데이터셋 클래스 GPTDatasetV1

```python
import torch
from torch.utils.data import Dataset, DataLoader


class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        # 전체 텍스트를 토큰화합니다.
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})
        assert len(token_ids) > max_length, "토큰화된 입력의 개수는 적어도 max_length+1과 같아야 합니다."

        # 슬라이딩 윈도를 사용해 책을 max_length 길이의 중첩된 시퀀스로 나눕니다.
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]
```

| 코드 | 하는 일 |
|---|---|
| `class GPTDatasetV1(Dataset)` | 파이토치 `Dataset`을 상속해 데이터셋을 만듭니다. |
| `assert len(token_ids) > max_length` | 텍스트가 너무 짧아 샘플을 하나도 못 만들면 오류를 냅니다. |
| `range(0, len(token_ids) - max_length, stride)` | 창의 시작 위치를 `stride`씩 옮깁니다. |
| `token_ids[i:i + max_length]` | 입력 조각입니다. |
| `token_ids[i + 1: i + max_length + 1]` | 한 칸 민 타깃 조각입니다. |
| `__len__`, `__getitem__` | `DataLoader`가 샘플 수를 알고 idx번째 (입력, 타깃) 쌍을 꺼낼 때 씁니다. |

출력 없음.

## [셀 7] 데이터 로더 함수 create_dataloader_v1

```python
def create_dataloader_v1(txt, batch_size=4, max_length=256,
                         stride=128, shuffle=True, drop_last=True,
                         num_workers=0):

    # 토크나이저를 초기화합니다.
    tokenizer = tiktoken.get_encoding("gpt2")

    # 데이터셋을 만듭니다.
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)

    # 데이터 로더를 만듭니다.
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )

    return dataloader
```

| 코드 | 하는 일 |
|---|---|
| `tiktoken.get_encoding("gpt2")` | 함수 안에서 GPT-2 토크나이저를 새로 만듭니다. |
| `shuffle=True` | 에포크마다 샘플 순서를 섞습니다(기본값). |
| `drop_last=True` | 마지막 배치가 `batch_size`보다 작으면 버립니다. 훈련 중 손실이 튀는 것을 막습니다. |
| `num_workers=0` | 데이터를 메인 프로세스에서 읽습니다. 윈도+주피터에서는 0으로 두는 것이 안전합니다. |

출력 없음.

## [셀 8] 소설 파일 읽기

```python
with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()
```

출력 없음.

## [셀 9] 배치 크기 1, 문맥 길이 4로 첫 배치 꺼내기

```python
dataloader = create_dataloader_v1(
    raw_text, batch_size=1, max_length=4, stride=1, shuffle=False
)

data_iter = iter(dataloader)
first_batch = next(data_iter)
print(first_batch)
```

| 코드 | 하는 일 |
|---|---|
| `stride=1` | 창을 한 칸씩 옮겨서 샘플끼리 3칸이 겹칩니다. |
| `shuffle=False` | 결과를 비교하기 쉽도록 순서를 섞지 않습니다. |
| `iter(...)`, `next(...)` | 데이터 로더에서 배치를 하나씩 꺼냅니다. |

```
[tensor([[  40,  367, 2885, 1464]]), tensor([[ 367, 2885, 1464, 1807]])]
```

> 앞 텐서가 입력, 뒤 텐서가 타깃입니다.

## [셀 10] 두 번째 배치 꺼내기

```python
second_batch = next(data_iter)
print(second_batch)
```

```
[tensor([[ 367, 2885, 1464, 1807]]), tensor([[2885, 1464, 1807, 3619]])]
```

> `stride=1`이라 첫 배치보다 한 칸씩 밀려 있습니다.

## [셀 11] 배치 크기 8, stride 4

```python
dataloader = create_dataloader_v1(raw_text, batch_size=8, max_length=4, stride=4, shuffle=False)

data_iter = iter(dataloader)
inputs, targets = next(data_iter)
print("입력:\n", inputs)
print("\n타깃:\n", targets)
```

| 코드 | 하는 일 |
|---|---|
| `stride=4` | `max_length`와 같아서 샘플끼리 겹치지 않습니다. 겹치면 과대적합이 늘 수 있습니다. |
| `inputs, targets = next(...)` | 배치를 입력과 타깃으로 나눠 받습니다. 모양은 각각 `[8, 4]`입니다. |

```
입력:
 tensor([[   40,   367,  2885,  1464],
        [ 1807,  3619,   402,   271],
        [10899,  2138,   257,  7026],
        [15632,   438,  2016,   257],
        [  922,  5891,  1576,   438],
        [  568,   340,   373,   645],
        [ 1049,  5975,   284,   502],
        [  284,  3285,   326,    11]])

타깃:
 tensor([[  367,  2885,  1464,  1807],
        [ 3619,   402,   271, 10899],
        [ 2138,   257,  7026, 15632],
        [  438,  2016,   257,   922],
        [ 5891,  1576,   438,   568],
        [  340,   373,   645,  1049],
        [ 5975,   284,   502,   284],
        [ 3285,   326,    11,   287]])
```

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| [셀 1] 결과가 5145가 아니라 4690 | `tokenizer`가 아직 2-4의 `SimpleTokenizerV2`입니다. [chapter04.md](chapter04.md)의 [셀 1]을 다시 실행합니다. |
| `NameError: name 'tiktoken' is not defined` | [셀 7] 함수 안에서 `tiktoken`을 쓰므로 [chapter04.md](chapter04.md)의 [셀 1](`import tiktoken`)이 먼저 실행돼야 합니다. |
| `StopIteration` | `next(data_iter)`를 데이터가 다 떨어질 때까지 반복했습니다. `data_iter = iter(dataloader)`를 다시 실행합니다. |
| 결과가 문서와 다름 | `shuffle=True`로 바꿨다면 순서가 매번 달라집니다. 문서와 비교할 때는 `shuffle=False` 그대로 둡니다. |
| 윈도에서 `num_workers`를 1 이상으로 바꾸면 멈추거나 오류 | 주피터에서는 클래스가 노트북 안에 정의돼 있어 하위 프로세스가 찾지 못합니다. 0으로 둡니다. |
