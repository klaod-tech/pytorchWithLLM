# 5-4 파이토치로 모델 로드하고 저장하기

> 출처: 공식 예제 `ch05/01_main-chapter-code/ch05.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- LLM 훈련은 비싸므로 가중치를 파일로 저장해 두고 다시 불러 씁니다.
- 모델 전체가 아니라 **`state_dict`**(파라미터 이름 → 텐서 딕셔너리)를 저장하는 것이 권장 방식입니다.
- 훈련을 이어서 하려면 **옵티마이저 상태**도 함께 저장합니다. AdamW는 가중치마다 추가 값을 2개씩 기억하기 때문입니다.

| 파일 | 내용 | 크기 (대략) |
|---|---|---|
| `model.pth` | 모델 가중치 | 약 650MB |
| `model_and_optimizer.pth` | 모델 + AdamW 상태 | 약 2GB |

## 준비

- 추가 설치 없음. 디스크 여유 공간이 3GB 정도 필요합니다.
- [chapter04.md](chapter04.md)의 [셀 2](훈련한 `model`, `optimizer`)를 먼저 실행해야 합니다.

---

## [셀 1] 모델 가중치 저장

```python
torch.save(model.state_dict(), "model.pth")
```

| 코드 | 하는 일 |
|---|---|
| `model.state_dict()` | 모델의 모든 파라미터를 이름별로 담은 딕셔너리입니다. |
| `torch.save(..., "model.pth")` | 노트북 폴더에 파일로 저장합니다. |

출력 없음.

## [셀 2] 새 모델에 가중치 불러오기

```python
model = GPTModel(GPT_CONFIG_124M)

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

model.load_state_dict(torch.load("model.pth", map_location=device, weights_only=True))
model.eval();
```

| 코드 | 하는 일 |
|---|---|
| `model = GPTModel(GPT_CONFIG_124M)` | 같은 구조의 빈(무작위) 모델을 새로 만듭니다. |
| `map_location=device` | 저장할 때와 다른 장치(예: GPU에서 저장, CPU에서 불러오기)여도 불러올 수 있게 합니다. |
| `weights_only=True` | 텐서 같은 안전한 데이터만 불러옵니다. 모르는 파일의 악성 코드 실행을 막습니다. |
| `model.load_state_dict(...)` | 저장한 가중치를 새 모델에 채웁니다. |

출력 없음.

## [셀 3] 모델과 옵티마이저 함께 저장

```python
torch.save({
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    },
    "model_and_optimizer.pth"
)
```

| 코드 | 하는 일 |
|---|---|
| `{"model_state_dict": ..., "optimizer_state_dict": ...}` | 두 `state_dict`를 딕셔너리 하나로 묶어 저장합니다. |

출력 없음.

## [셀 4] 모델과 옵티마이저 불러와 훈련 재개 준비

```python
checkpoint = torch.load("model_and_optimizer.pth", weights_only=True)

model = GPTModel(GPT_CONFIG_124M)
model.load_state_dict(checkpoint["model_state_dict"])

optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.1)
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
model.train();
```

| 코드 | 하는 일 |
|---|---|
| `checkpoint["model_state_dict"]` | 저장한 딕셔너리에서 모델 가중치를 꺼내 채웁니다. |
| `optimizer.load_state_dict(...)` | 새 옵티마이저에 저장한 상태를 채웁니다. |
| `model.train();` | 훈련을 이어서 할 수 있도록 훈련 모드로 바꿉니다. |

출력 없음.

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| [셀 4]의 학습률이 0.0005 | 노트북 코드 그대로입니다(5-2는 0.0004). `load_state_dict`로 옵티마이저 상태를 불러오면 저장할 때의 학습률(0.0004)로 덮어써집니다. |
| `RuntimeError: Error(s) in loading state_dict` | 저장할 때와 설정(`GPT_CONFIG_124M`)이 다른 모델에 불러온 것입니다. 같은 설정으로 만듭니다. |
| 디스크 공간 부족 | 두 파일을 합쳐 약 2.6GB입니다. 실습이 끝나면 지워도 됩니다. |
| 커널 재시작 후 훈련 모델 다시 쓰기 | 5-1-1 [셀 2]·[셀 3]을 실행한 뒤 이 절의 [셀 2]만 실행하면 5-2 훈련 없이 불러올 수 있습니다. |
