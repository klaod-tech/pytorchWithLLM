# 01. 딥러닝 용어 (활성화 함수, 손실 함수) (교재 4-2-1)

> ⚠️ 4장은 공식 예제 저장소에 노트북이 없다. 아래 코드는 책 본문의 코드 조각을 **설명을 바탕으로 같은 동작을 하도록 쓴 코드**이므로 **책과 대조 필요**하다.
> 책의 조각에는 `import` 줄과 입력 데이터가 없어서, 바로 실행할 수 있도록 준비 코드를 **추가**했다. 추가한 셀에는 "(책에 없음)"이라고 표시했다.
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (8초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter04
if not exist 04_01_terms.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 04_01_terms.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter04\04_01_terms.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter04` → `04_01_terms.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter04` 폴더를 먼저 만든다.

## 핵심 개념

| 용어 | 뜻 | 파이토치 |
|---|---|---|
| 가중치·편향 | 입력에 곱하는 값(w)과 더하는 값(b) | `nn.Linear` 안에 들어 있음 |
| 활성화 함수 | 층의 출력을 비선형으로 바꿈 | `ReLU`, `Sigmoid`, `Tanh`, `Softmax` |
| 손실 함수 | 예측과 정답의 차이를 숫자로 계산 | 회귀는 `MSELoss`, 분류는 `CrossEntropyLoss` |

## 준비

- 추가 설치 없음, 내려받을 파일 없음

---

## [셀 1] 활성화 함수를 쓰는 신경망 정의

```python
import torch

class Net(torch.nn.Module):
    def __init__(self, n_feature, n_hidden, n_output):
        super(Net, self).__init__()
        self.hidden = torch.nn.Linear(n_feature, n_hidden)
        self.relu = torch.nn.ReLU(inplace=True)
        self.out = torch.nn.Linear(n_hidden, n_output)
        self.softmax = torch.nn.Softmax(dim=1)

    def forward(self, x):
        x = self.hidden(x)
        x = self.relu(x)
        x = self.out(x)
        x = self.softmax(x)
        return x
```

- `torch.nn.Linear(n_feature, n_hidden)`: 입력층 → 은닉층 연결이다(가중치와 편향을 가짐).
- `torch.nn.ReLU(inplace=True)`: 0보다 작은 값은 0으로, 큰 값은 그대로 둔다.
- `torch.nn.Linear(n_hidden, n_output)`: 은닉층 → 출력층 연결이다.
- `torch.nn.Softmax(dim=1)`: 행마다 출력 합이 1이 되도록 확률로 바꾼다.
- `forward`: 은닉층 → ReLU → 출력층 → 소프트맥스 순서로 계산한다.

## [셀 2] 모델 확인 (책에 없음)

```python
model = Net(n_feature=4, n_hidden=8, n_output=3)
x = torch.randn(2, 4)
print(model(x))
```

- `Net(4, 8, 3)`: 입력 4개, 은닉 8개, 출력 3개짜리 모델을 만든다.
- `torch.randn(2, 4)`: 샘플 2개짜리 가짜 입력이다.

결과는 2행 3열이고, 각 행의 합이 1이다. 값은 무작위라 실행할 때마다 다르다.

## [셀 3] 평균 제곱 오차 (MSELoss) — 회귀용

```python
loss_fn = torch.nn.MSELoss(reduction='sum')
y_pred = torch.randn(3, 1)
y = torch.randn(3, 1)
loss = loss_fn(y_pred, y)
print(loss)
```

- `MSELoss(reduction='sum')`: (예측 - 정답)²을 **모두 더한** 값을 손실로 쓴다. 기본값 `'mean'`이면 평균을 낸다.
- `y_pred`, `y`: 책에서는 `y_pred = model(x)`처럼 모델 출력을 쓴다. 여기서는 바로 실행하도록 무작위 값으로 바꿨다(책에 없음).

## [셀 4] 크로스 엔트로피 (CrossEntropyLoss) — 분류용

```python
import torch.nn as nn

loss = nn.CrossEntropyLoss()
input = torch.randn(5, 6, requires_grad=True)
target = torch.empty(5, dtype=torch.long).random_(6)
output = loss(input, target)
output.backward()
print(output)
```

- `nn.CrossEntropyLoss()`: 다중 분류 손실 함수이다. 안에서 소프트맥스까지 계산하므로 모델 출력(점수)을 그대로 넣는다.
- `torch.randn(5, 6, requires_grad=True)`: 샘플 5개 × 클래스 6개 점수이다. 기울기를 계산하도록 설정한다.
- `torch.empty(5, dtype=torch.long).random_(6)`: 0~5 사이 정답 클래스 번호 5개를 만든다. 정답은 정수(long)여야 한다.
- `output.backward()`: 손실에 대한 기울기를 계산한다(역전파).

---
다음: [02-problems.md](02-problems.md)
