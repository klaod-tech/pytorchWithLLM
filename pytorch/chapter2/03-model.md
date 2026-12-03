# 03. 모델 정의 (교재 2-2-3)

> ⚠️ 이 절의 코드는 공식 예제 노트북에 없고 책 본문에만 있다.
> 아래 코드는 책 페이지의 **설명을 바탕으로 같은 동작을 하도록 쓴 코드**이므로 **책과 대조 필요**하다.
> 이 절도 여러 페이지에 걸쳐 있어, 다른 모델 정의 방식(예: `nn.Sequential`)이 더 있는지 **확인 필요**하다.
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (8초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter02
if not exist 02_03_model.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 02_03_model.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter02\02_03_model.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter02` → `02_03_model.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter02` 폴더를 먼저 만든다.

## 핵심 개념

| 방법 | 설명 |
|---|---|
| 단순 신경망 | `nn.Linear` 한 줄로 층 하나를 만든다. |
| `nn.Module` 상속 | 클래스를 만들고 `__init__`에 층을, `forward`에 계산 순서를 적는다. 가장 많이 쓰는 방식이다. |

## [셀 1] 단순 신경망 정의

```python
import torch.nn as nn

model = nn.Linear(in_features=1, out_features=1, bias=True)
```

- `in_features=1`: 입력 특성이 1개이다.
- `out_features=1`: 출력값이 1개이다.
- `bias=True`: 편향(b)을 사용한다. 계산식은 `y = wx + b`이다.

## [셀 2] nn.Module을 상속해 모델 정의

```python
import torch
from torch.nn import Module, Linear, Sigmoid

class MLP(Module):
    def __init__(self, inputs):
        super(MLP, self).__init__()
        self.layer = Linear(inputs, 1)
        self.activation = Sigmoid()

    def forward(self, X):
        X = self.layer(X)
        X = self.activation(X)
        return X

model = MLP(inputs=2)
print(model(torch.tensor([[1.0, 2.0]])))
```

- `class MLP(Module)`: 파이토치 모델의 기본 클래스 `Module`을 상속한다.
- `super(MLP, self).__init__()`: 부모 클래스를 초기화한다. 빠뜨리면 오류가 난다.
- `self.layer = Linear(inputs, 1)`: 입력 `inputs`개 → 출력 1개인 층을 만든다.
- `self.activation = Sigmoid()`: 출력을 0~1 사이로 바꾸는 활성화 함수이다.
- `def forward(self, X)`: 데이터가 지나가는 순서(층 → 활성화 함수)를 정한다.
- `model = MLP(inputs=2)`: 입력 특성이 2개인 모델을 만든다.
- `model(...)`: `forward`가 자동으로 호출된다.

마지막 두 줄은 동작을 확인하려고 추가한 것이다. 결과는 0~1 사이 값 하나(예: `tensor([[0.6...]], grad_fn=...)`)이고, 가중치가 무작위라서 실행할 때마다 값이 달라진다.

---
다음: [04-evaluate.md](04-evaluate.md)
