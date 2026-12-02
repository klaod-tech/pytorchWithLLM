# 05. 훈련 과정 모니터링 (교재 2-2-7)

> ⚠️ 이 절의 코드는 공식 예제 노트북에 없고 책 본문에만 있다.
> [셀 2]는 책 페이지의 **설명을 바탕으로 같은 동작을 하도록 쓴 코드**이므로 **책과 대조 필요**하다.
> 책 코드는 모델과 데이터가 이미 있다고 가정한 형태이다. 그래서 바로 실행할 수 있도록 [셀 1]에 연습용 준비 코드를 **추가**했다(책에는 없음).
> 막히면 [troubleshooting.md](troubleshooting.md)
> 📓 **새 노트북**: 주피터 **New → 가상환경이름** → 위쪽 `Untitled`를 눌러 제목을 `02_05_tensorboard`으로 바꾼다. 이 문서의 셀은 모두 이 노트북에 적는다.
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (9초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 핵심 개념

- **텐서보드**: 학습 중 손실값 같은 수치를 기록해서 그래프로 보여 주는 도구이다.
- `SummaryWriter`로 기록하고, Anaconda Prompt에서 `tensorboard` 명령으로 확인한다.

## [셀 0] 추가 설치 (책에 없음)

```python
%pip install "numpy<2" tensorboard setuptools==59.5.0
```

> 이 셀은 **주피터 노트북 셀에 입력한다**(Anaconda Prompt가 아님). 창 ②에서 하고 싶으면 `conda activate 가상환경이름` → `pip install "numpy<2" tensorboard setuptools==59.5.0` (앞의 `%`를 뺀다). 결과는 같다.

- `%pip install ...`: 텐서보드를 설치한다. `setuptools==59.5.0`은 파이토치 1.9의 `SummaryWriter`가 최신 setuptools에서 `module 'distutils' has no attribute 'version'` 오류를 내는 것을 막기 위해 함께 설치한다(확인 필요).
- `"numpy<2"`: 다른 라이브러리가 numpy를 2.x로 올려 파이토치 1.9.0이 깨지는 것을 막는다.

실행이 끝나면 **Kernel → Restart**를 누르고, 이 셀 맨 앞에 `#`을 붙여 막은 뒤 [셀 1]부터 실행한다.

## [셀 1] 연습용 준비 (책에 없음)

```python
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

device = torch.device('cpu')
x_data = torch.randn(100, 1)
y_data = 2 * x_data + 1
dataloader = DataLoader(TensorDataset(x_data, y_data), batch_size=10, shuffle=True)

model = nn.Linear(1, 1).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
num_epochs = 50
```

- `x_data`, `y_data`: `y = 2x + 1` 규칙을 따르는 연습용 데이터 100개이다.
- `DataLoader(..., batch_size=10)`: 데이터를 10개씩 묶어서 꺼내 준다.
- `nn.MSELoss()`: 평균 제곱 오차 손실 함수이다.
- `torch.optim.SGD(...)`: 경사 하강법 옵티마이저이다.

## [셀 2] 텐서보드에 손실 기록

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter("../chap02/tensorboard")

for epoch in range(num_epochs):
    model.train()
    for i, (x, y) in enumerate(dataloader):
        x, y = x.to(device).float(), y.to(device).float()
        outputs = model(x)
        loss = criterion(outputs, y)
        writer.add_scalar("Loss", loss, epoch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

writer.close()
```

- `SummaryWriter("../chap02/tensorboard")`: 기록 파일을 저장할 폴더를 정한다. 폴더가 없으면 새로 만든다.
- `model.train()`: 모델을 훈련 모드로 바꾼다.
- `outputs = model(x)`: 예측값을 계산한다.
- `loss = criterion(outputs, y)`: 예측과 정답의 차이(손실)를 계산한다.
- `writer.add_scalar("Loss", loss, epoch)`: "Loss"라는 이름으로 손실값을 기록한다.
- `optimizer.zero_grad()`: 이전에 계산한 기울기를 지운다.
- `loss.backward()`: 기울기를 계산한다(역전파).
- `optimizer.step()`: 기울기를 이용해 가중치를 고친다.
- `writer.close()`: 기록을 마치고 파일을 닫는다.

## [실행] 텐서보드 화면 보기 (Anaconda Prompt)

노트북이 있는 폴더로 이동한 뒤 아래처럼 실행하고, 브라우저에서 `http://localhost:6006`을 연다.

```
conda activate 가상환경이름
tensorboard --logdir=../chap02/tensorboard --port=6006
```

---
다음: [06-car-evaluation.md](06-car-evaluation.md)
