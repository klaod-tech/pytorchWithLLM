# 02. 드롭아웃 (교재 8-3-2)

> 출처: 출판사 공식 예제 `chap08/python_8장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#8.3.2 배치 정규화와 드롭아웃`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (9초) — `⏱ 빨리 돌리기` 적용, 데이터·가중치 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter08
if not exist 08_02_dropout.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 08_02_dropout.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter08\08_02_dropout.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter08` → `08_02_dropout.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter08` 폴더를 먼저 만든다.

## 핵심 개념

- **드롭아웃**: 학습할 때 뉴런 일부를 무작위로 꺼서, 특정 뉴런에 지나치게 기대는 **과적합**을 줄인다.
- 이 절: 잡음 섞인 직선 데이터(50개)로 드롭아웃 없는 모델과 있는 모델을 학습해, 테스트 손실과 예측선을 비교한다.

## 준비

- 데이터: 코드가 직접 만든다. 추가 설치 없음.
- 01과 같은 노트북에서 이어서 해도 되고, 새 노트북이면 [셀 1] 앞에 `import torch`와 `import matplotlib.pyplot as plt`를 추가한다(책에 없음).

---

## [셀 1] 데이터 만들기

```python
import torch  # ★ 추가 (책에 없음: 새 노트북에서 필요)
import matplotlib.pyplot as plt  # ★ 추가 (책에 없음: 새 노트북에서 필요)
N = 50
noise = 0.3

x_train = torch.unsqueeze(torch.linspace(-1, 1, N), 1)
y_train = x_train + noise * torch.normal(torch.zeros(N, 1), torch.ones(N, 1))

x_test = torch.unsqueeze(torch.linspace(-1, 1, N), 1)
y_test = x_test + noise * torch.normal(torch.zeros(N, 1), torch.ones(N, 1))
```

- `torch.linspace(-1, 1, N)`: -1~1 사이 50개 점.
- `noise * torch.normal(...)`: 정답 `y = x`에 잡음을 섞는다.
- 훈련용·테스트용을 따로 만든다(잡음이 다르다).

## [셀 2] 데이터 그려 보기

```python
plt.scatter(x_train.data.numpy(), y_train.data.numpy(), c='purple', alpha=0.5, label='train')
plt.scatter(x_test.data.numpy(), y_test.data.numpy(), c='yellow', alpha=0.5, label='test')
plt.legend()
plt.show()
```

보라(훈련)·노랑(테스트) 점 그래프가 나온다.

## [셀 3] 두 모델 정의

```python
N_h = 100
model = torch.nn.Sequential(
    torch.nn.Linear(1, N_h),
    torch.nn.ReLU(),
    torch.nn.Linear(N_h, N_h),
    torch.nn.ReLU(),
    torch.nn.Linear(N_h, 1),
)

model_dropout = torch.nn.Sequential(
    torch.nn.Linear(1, N_h),
    torch.nn.Dropout(0.2),
    torch.nn.ReLU(),
    torch.nn.Linear(N_h, N_h),
    torch.nn.Dropout(0.2),
    torch.nn.ReLU(),
    torch.nn.Linear(N_h, 1),
)
```

- `model`: 1 → 100 → 100 → 1, 드롭아웃 없음.
- `model_dropout`: 같은 구조에 `Dropout(0.2)`를 2번 넣었다(20%를 끈다).

## [셀 4] 옵티마이저와 손실 함수

```python
opt = torch.optim.Adam(model.parameters(), lr=0.01)
opt_dropout = torch.optim.Adam(model_dropout.parameters(), lr=0.01)
loss_fn = torch.nn.MSELoss()
```

- 두 모델 모두 Adam, 학습률 0.01. 손실은 `MSELoss`.

## [셀 5] 학습하며 50번마다 비교 그래프

```python
max_epochs = 200  # ⏱ 변경 (책: max_epochs = 1000)
for epoch in range(max_epochs):    
    pred = model(x_train) 
    loss = loss_fn(pred, y_train)
    opt.zero_grad()
    loss.backward()
    opt.step()
    
    pred_dropout = model_dropout(x_train)
    loss_dropout = loss_fn(pred_dropout, y_train)
    opt_dropout.zero_grad()
    loss_dropout.backward()
    opt_dropout.step()    
    
    if epoch % 50 == 0:        
        model.eval()
        model_dropout.eval()
        
        test_pred = model(x_test)
        test_loss = loss_fn(test_pred, y_test)
        
        test_pred_dropout = model_dropout(x_test)
        test_loss_dropout = loss_fn(test_pred_dropout, y_test)
        
        plt.scatter(x_train.data.numpy(), y_train.data.numpy(), c='purple', alpha=0.5, label='train')
        plt.scatter(x_test.data.numpy(), y_test.data.numpy(), c='yellow', alpha=0.5, label='test')
        plt.plot(x_test.data.numpy(), test_pred.data.numpy(), 'b-', lw=3, label='normal')
        plt.plot(x_test.data.numpy(), test_pred_dropout.data.numpy(), 'g--', lw=3,  label='dropout')
        
        plt.title('Epoch %d, Loss = %0.4f, Loss with dropout = %0.4f' % (epoch, test_loss, test_loss_dropout))
        plt.legend()
        model.train()
        model_dropout.train()        
        plt.pause(0.05)
```

- 두 모델을 같은 데이터로 학습한다.
- `if epoch % 50 == 0`: `eval()`로 바꿔 테스트 손실을 재고, 파랑 실선(normal)·초록 점선(dropout) 예측선을 그린다. 그 뒤 `train()`으로 되돌린다.
- 제목에 두 모델의 테스트 손실이 나온다. 드롭아웃 쪽 손실이 더 작으면 과적합을 줄인 것이다.

> ⏱ **빨리 돌리기 (코드에 이미 적용, `# ⏱ 변경`)**: `max_epochs = 1000` → `max_epochs = 200`로 바꿔 두었다. 50번마다 그래프가 하나씩 나오므로 20개 → 4개로 준다. 정확도·손실·그래프는 책과 달라지지만 실습 확인에는 문제없다.

50 에포크마다 예측선 그래프가 하나씩 나온다.

---
다음: [03-early-stopping.md](03-early-stopping.md)
