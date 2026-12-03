# 03. 특성 맵 시각화 (교재 5-4-1)

> 출처: 출판사 공식 예제 `chap05/python_5장.ipynb` (코드는 노트북 그대로)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (10초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter05
if not exist 05_03_feature_map.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 05_03_feature_map.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter05\05_03_feature_map.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter05` → `05_03_feature_map.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter05` 폴더를 먼저 만든다.

## 핵심 개념

- **특성 맵**: 합성곱층을 지난 결과이다. 층마다 이미지에서 어떤 특징을 보고 있는지 그림으로 확인할 수 있다.
- **포워드 훅(forward hook)**: 특정 층을 데이터가 지나갈 때 그 출력을 가로채 저장하는 기능이다.
- 앞쪽 층은 선·모서리처럼 원본과 비슷한 모양이 보이고, 뒤쪽 층으로 갈수록 알아보기 어려운 추상적인 모양이 된다.

## 준비

**이미지 내려받기** (창 ②, `chapter05` 폴더로 이동한 뒤)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter05
curl -L -o cat.jpg https://github.com/gilbutITbook/080289/raw/main/chap05/data/cat.jpg
cd ..
```

[셀 5]의 경로는 `"cat.jpg"`로 이미 바꿔 두었다(`# ★ 변경`).

**추가 설치**: `cv2`를 쓰므로 아래 [셀 0]에서 `opencv-python`을 설치한다.

---

## [셀 0] 추가 설치 (책에 없음)

```python
%pip install "numpy<2" "opencv-python<4.12"
```

> 이 셀은 **주피터 노트북 셀에 입력한다**(Anaconda Prompt가 아님). 창 ②에서 하고 싶으면 `conda activate 가상환경이름` → `pip install "numpy<2" "opencv-python<4.12"` (앞의 `%`를 뺀다). 결과는 같다.

- `%pip install ...`: 이미지 처리 라이브러리 OpenCV(`cv2`)를 설치한다. 4.12부터는 numpy 2 이상을 요구해서 4.12 미만으로 제한한다.
- `"numpy<2"`: 다른 라이브러리가 numpy를 2.x로 올려 파이토치 1.9.0이 깨지는 것을 막는다.

실행이 끝나면 **Kernel → Restart**를 누르고, 이 셀 맨 앞에 `#`을 붙여 막은 뒤 [셀 1]부터 실행한다.
같은 가상환경에서 이미 설치했다면(앞 절에서 실행했다면) 이 셀은 건너뛴다.

## [셀 1] 라이브러리 불러오기

```python
import matplotlib.pyplot as plt
from PIL import Image
import cv2
import torch
import torch.nn.functional as F
import torch.nn as nn
from torchvision.transforms import ToTensor
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

## [셀 2] 모델 정의

```python
class XAI(torch.nn.Module):
    def __init__(self, num_classes=2):
        super(XAI, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Conv2d(64, 64, kernel_size=3, padding = 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128, kernel_size=3, padding = 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Conv2d(128, 128, kernel_size=3, padding = 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(128, 256, kernel_size=3, padding = 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Conv2d(256, 256, kernel_size=3, padding = 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Conv2d(256, 256, kernel_size=3, padding = 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(256, 512, kernel_size=3, padding = 1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Conv2d(512, 512, kernel_size=3, padding = 1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Conv2d(512, 512, kernel_size=3, padding = 1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(512, 512, kernel_size=3, padding = 1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Conv2d(512, 512, kernel_size=3, padding = 1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Conv2d(512, 512, kernel_size=3, padding = 1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(512, 512, bias=False),
            nn.Dropout(0.5),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(-1, 512)
        x = self.classifier(x)
        return F.log_softmax(x)
```

- `self.features = nn.Sequential(...)`: 합성곱 → 배치 정규화 → ReLU → (드롭아웃) 묶음을 여러 번 쌓은 특징 추출 부분이다. VGG와 비슷한 구조이다.
- `nn.MaxPool2d(kernel_size=2, stride=2)`: 블록이 끝날 때마다 크기를 절반으로 줄인다.
- `self.classifier`: 특징을 받아 클래스 2개로 분류하는 부분이다.
- `x.view(-1, 512)`: 특징 맵을 (배치, 512)로 편다.
- `F.log_softmax(x)`: 출력을 로그 확률로 바꾼다.

## [셀 3] 모델 생성

```python
model=XAI()
model.to(device)
model.eval()
```

`model.eval()`로 평가 모드로 바꿔서 드롭아웃이 동작하지 않게 한다. 학습은 하지 않으므로 **가중치는 무작위 값**이다.

## [셀 4] 특성 맵을 가로채는 클래스

```python
class LayerActivations:
    features=[]
    def __init__(self, model, layer_num):
        self.hook = model[layer_num].register_forward_hook(self.hook_fn)
   
    def hook_fn(self, module, input, output):
        self.features = output.detach().numpy()
 
    def remove(self): 
        self.hook.remove()
```

- `model[layer_num].register_forward_hook(self.hook_fn)`: `layer_num`번째 층에 훅을 건다. 데이터가 이 층을 지나면 `hook_fn`이 호출된다.
- `self.features = output.detach().numpy()`: 그 층의 출력(특성 맵)을 넘파이 배열로 저장한다.
- `self.hook.remove()`: 훅을 뗀다.

## [셀 5] 이미지 불러오기

```python
img=cv2.imread("cat.jpg")     # ★ 변경 (책: "../chap05/data/cat.jpg")
plt.imshow(img)
img = cv2.resize(img, (100, 100), interpolation=cv2.INTER_LINEAR)
img = ToTensor()(img).unsqueeze(0)
print(img.shape)
```

- `cv2.imread(...)`: 이미지를 읽는다. OpenCV는 색 순서가 BGR이라 화면에 파랗게 보일 수 있다.
- `cv2.resize(img, (100, 100), ...)`: 100×100으로 줄인다.
- `ToTensor()(img)`: (3, 100, 100) 텐서로 바꾼다.
- `.unsqueeze(0)`: 배치 차원을 붙여 (1, 3, 100, 100)으로 만든다.

**▼ 출력값**
```
torch.Size([1, 3, 100, 100])
```

## [셀 6] 0번 층의 특성 맵 얻기

```python
result = LayerActivations(model.features, 0)

model(img)
activations = result.features
```

- `LayerActivations(model.features, 0)`: `features`의 0번 층(첫 번째 합성곱층)에 훅을 건다.
- `model(img)`: 이미지를 통과시킨다. 이때 훅이 특성 맵을 저장한다.
- `result.features`: 저장된 특성 맵 (1, 64, 98, 98)이다.

## [셀 7] 특성 맵 16개 그리기

```python
fig, axes = plt.subplots(4,4)
fig = plt.figure(figsize=(12, 8))
fig.subplots_adjust(left=0, right=1, bottom=0, top=1, hspace=0.05, wspace=0.05)
for row in range(4):
    for column in range(4):
        axis = axes[row][column]
        axis.get_xaxis().set_ticks([])
        axis.get_yaxis().set_ticks([])
        axis.imshow(activations[0][row*10+column])
plt.show()
```

- `plt.subplots(4,4)`: 4×4 칸을 만든다.
- `activations[0][row*10+column]`: 첫 번째 이미지의 특성 맵 중 일부(0~3, 10~13, 20~23, 30~33번)를 고른다.
- `set_ticks([])`: 눈금을 지운다.

원본 고양이의 윤곽이 보이는 특성 맵이 나온다.

## [셀 8] 20번 층의 특성 맵 얻기

```python
result = LayerActivations(model.features, 20)

model(img)
activations = result.features
```

## [셀 9] 그리기

[셀 7]과 **코드가 같다**. 그대로 다시 적어 실행한다. 0번 층보다 흐릿하고 추상적인 모양이 나온다.

## [셀 10] 40번 층의 특성 맵 얻기

```python
result = LayerActivations(model.features, 40)

model(img)
activations = result.features
```

## [셀 11] 그리기

[셀 7]과 **코드가 같다**. 더 뒤쪽 층이라 원본을 알아보기 어려운 모양이 나온다.

---
다음: [../chapter6/README.md](../chapter6/README.md)
