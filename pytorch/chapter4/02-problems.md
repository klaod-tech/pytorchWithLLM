# 02. 딥러닝의 문제점과 해결 방안 (드롭아웃, 미니 배치, 옵티마이저) (교재 4-2-3)

> ⚠️ 4장은 공식 예제 저장소에 노트북이 없다. 아래 코드는 책 본문의 코드 조각을 **설명을 바탕으로 같은 동작을 하도록 쓴 코드**이므로 **책과 대조 필요**하다.
> 바로 실행할 수 있도록 `import`와 확인용 줄을 **추가**했고, 추가한 부분에는 "(책에 없음)"이라고 표시했다.
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (8초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter04
if not exist 04_02_problems.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 04_02_problems.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter04\04_02_problems.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter04` → `04_02_problems.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter04` 폴더를 먼저 만든다.

## 핵심 개념

| 문제 | 해결 방법 | 이 절의 코드 |
|---|---|---|
| 과적합 (훈련 데이터만 잘 맞힘) | 드롭아웃: 학습할 때 뉴런 일부를 무작위로 끔 | [셀 2] |
| 기울기 소멸 | 시그모이드 대신 ReLU 사용 | 코드 없음 |
| 학습이 느리거나 불안정함 | 미니 배치 경사 하강법 | [셀 3]~[셀 4] |
| 학습 방향·속도 조절 | 여러 옵티마이저(Adagrad, Adadelta, RMSprop, 모멘텀, 네스테로프, Adam) | [셀 5] |

## 준비

- 추가 설치 없음, 내려받을 파일 없음

---

## [셀 1] 라이브러리 불러오기 (책에 없음)

```python
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
```

- `torch.nn.functional as F`: `F.relu`처럼 함수 형태의 활성화 함수를 쓴다.
- `Dataset`, `DataLoader`: 데이터셋 틀과, 데이터를 배치 단위로 꺼내는 도구이다.

## [셀 2] 드롭아웃을 넣은 모델

```python
class DropoutModel(torch.nn.Module):
    def __init__(self):
        super(DropoutModel, self).__init__()
        self.layer1 = torch.nn.Linear(784, 1200)
        self.dropout1 = torch.nn.Dropout(0.5)
        self.layer2 = torch.nn.Linear(1200, 1200)
        self.dropout2 = torch.nn.Dropout(0.5)
        self.layer3 = torch.nn.Linear(1200, 10)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = self.dropout1(x)
        x = F.relu(self.layer2(x))
        x = self.dropout2(x)
        return self.layer3(x)
```

- `Linear(784, 1200)`: 입력 784개(28×28 이미지를 편 크기) → 1200개이다.
- `Dropout(0.5)`: 학습할 때 값의 50%를 무작위로 0으로 만든다.
- `Linear(1200, 10)`: 마지막 출력은 클래스 10개(예: 숫자 0~9)이다.
- `F.relu(...)`: 층을 지난 값에 ReLU를 적용한다.

## [셀 3] 커스텀 데이터셋 정의

```python
class CustomDataset(Dataset):
    def __init__(self):
        self.x_data = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        self.y_data = [[12], [18], [11]]

    def __len__(self):
        return len(self.x_data)

    def __getitem__(self, idx):
        x = torch.FloatTensor(self.x_data[idx])
        y = torch.FloatTensor(self.y_data[idx])
        return x, y
```

- `class CustomDataset(Dataset)`: 파이토치 `Dataset`을 상속해 내 데이터셋을 만든다.
- `__init__`: 데이터를 준비한다. 위 숫자는 연습용 값이고, 책의 값은 **확인 필요**하다.
- `__len__`: 데이터 개수를 돌려준다.
- `__getitem__(self, idx)`: idx번째 데이터를 텐서로 바꿔 (입력, 정답)으로 돌려준다.

## [셀 4] 미니 배치로 꺼내기

```python
dataset = CustomDataset()
dataloader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True,
)

for x, y in dataloader:
    print(x, y)
```

- `DataLoader(dataset, batch_size=2, shuffle=True)`: 데이터를 2개씩 묶고, 에포크마다 순서를 섞는다.
- `for x, y in dataloader:`: 배치를 하나씩 꺼낸다(책에 없음, 확인용). 데이터가 3개라서 2개짜리 배치 하나와 1개짜리 배치 하나가 나온다.

## [셀 5] 옵티마이저 만들기

```python
model = DropoutModel()

optimizer = torch.optim.Adagrad(model.parameters(), lr=0.01)
optimizer = torch.optim.Adadelta(model.parameters(), lr=1.0)
optimizer = torch.optim.RMSprop(model.parameters(), lr=0.01)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, nesterov=True)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
print(optimizer)
```

- `model = DropoutModel()`: 옵티마이저에 넘길 파라미터가 필요해서 모델을 만든다(책에 없음).
- `Adagrad`: 많이 바뀐 가중치는 학습률을 줄이고, 적게 바뀐 가중치는 키운다.
- `Adadelta`: Adagrad에서 학습률이 너무 작아지는 문제를 보완한다.
- `RMSprop`: 최근 기울기를 더 중요하게 봐서 학습률을 조절한다.
- `SGD(..., momentum=0.9)`: 이전에 움직인 방향을 관성처럼 이어 가는 모멘텀이다.
- `SGD(..., nesterov=True)`: 모멘텀으로 먼저 이동할 위치를 예상해서 기울기를 계산한다(네스테로프).
- `Adam`: 모멘텀과 RMSprop을 합친 방식으로, 가장 많이 쓴다.

책에서는 각 옵티마이저를 따로 소개한다. 한 셀에 모아 두면 마지막 줄(Adam)만 `optimizer`에 남는다.

---
다음: [../chapter5/README.md](../chapter5/README.md)
