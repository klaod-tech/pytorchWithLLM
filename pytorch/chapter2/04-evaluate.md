# 04. 모델 평가 (교재 2-2-6)

> ⚠️ 이 절의 코드는 공식 예제 노트북에 없고 책 본문에만 있다.
> 아래 코드는 책 페이지의 **설명을 바탕으로 같은 동작을 하도록 쓴 코드**(torchmetrics 공식 사용 예와 같은 구조)이므로 **책과 대조 필요**하다.
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (9초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter02
if not exist 02_04_evaluate.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 02_04_evaluate.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter02\02_04_evaluate.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter02` → `02_04_evaluate.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter02` 폴더를 먼저 만든다.

## 핵심 개념

- **torchmetrics**: 정확도 같은 평가 지표를 계산해 주는 라이브러리이다.
- 쓰는 방법은 두 가지이다.

| 방법 | 설명 |
|---|---|
| 함수형 (`torchmetrics.functional`) | 한 번 계산하고 끝낸다. |
| 모듈형 (`torchmetrics.Accuracy()`) | 배치마다 결과를 쌓아 두었다가 `compute()`로 전체 결과를 낸다. |

## [셀 0] 추가 설치 (책에 없음)

```python
%pip install "numpy<2" "torchmetrics<0.11"
```

> 이 셀은 **주피터 노트북 셀에 입력한다**(Anaconda Prompt가 아님). 창 ②에서 하고 싶으면 `conda activate 가상환경이름` → `pip install "numpy<2" "torchmetrics<0.11"` (앞의 `%`를 뺀다). 결과는 같다.

- `%pip install ...`: 평가 지표 라이브러리 torchmetrics를 설치한다.
- `"numpy<2"`: 다른 라이브러리가 numpy를 2.x로 올려 파이토치 1.9.0이 깨지는 것을 막는다.

실행이 끝나면 **Kernel → Restart**를 누르고, 이 셀 맨 앞에 `#`을 붙여 막은 뒤 [셀 1]부터 실행한다.

- 버전을 0.11 미만으로 제한하는 이유: 0.11부터는 `Accuracy(task="multiclass", num_classes=5)`처럼 `task`를 반드시 적어야 해서 아래 코드가 그대로 동작하지 않는다.
- 파이토치 1.9.0과 맞는 torchmetrics 정확한 버전 범위는 **확인 필요**하다. 설치할 때 pip가 torch를 새 버전으로 바꾸려 하면 설치를 멈추고 버전을 낮춰 본다.

## [셀 1] 함수형으로 정확도 계산

```python
import torch
import torchmetrics

preds = torch.randn(10, 5).softmax(dim=-1)
target = torch.randint(5, (10,))

acc = torchmetrics.functional.accuracy(preds, target)
print(acc)
```

- `torch.randn(10, 5).softmax(dim=-1)`: 샘플 10개 × 클래스 5개짜리 가짜 예측 확률을 만든다.
- `torch.randint(5, (10,))`: 0~4 사이 가짜 정답 10개를 만든다.
- `torchmetrics.functional.accuracy(preds, target)`: 확률이 가장 큰 클래스와 정답을 비교해 정확도를 계산한다.

결과는 무작위 데이터라서 실행할 때마다 다르다(대략 0.1~0.3).

## [셀 2] 모듈형으로 배치마다 정확도 누적

```python
metric = torchmetrics.Accuracy()

n_batches = 10
for i in range(n_batches):
    preds = torch.randn(10, 5).softmax(dim=-1)
    target = torch.randint(5, (10,))

    acc = metric(preds, target)
    print(f"Accuracy on batch {i}: {acc}")

acc = metric.compute()
print(f"Accuracy on all data: {acc}")
```

- `torchmetrics.Accuracy()`: 정확도 계산 객체를 만든다.
- `acc = metric(preds, target)`: 이번 배치의 정확도를 계산하고 결과를 내부에 쌓아 둔다.
- `metric.compute()`: 지금까지 쌓은 10개 배치 전체의 정확도를 계산한다.

---
다음: [05-tensorboard.md](05-tensorboard.md)
