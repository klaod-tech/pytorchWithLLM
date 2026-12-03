# 6장 오류와 해결 모음

문서별로 정리했다. 각 문서 맨 위의 "막히면" 링크로 들어온다.

## 01-lenet.md (6-1-1 LeNet-5 (개·고양이 분류))

| 상황 | 설명 |
|---|---|
| 학습 셀에서 분홍색 `UserWarning: Named tensors and all their associated APIs are an experimental feature` | 파이토치 1.9의 `max_pool2d`가 내는 경고이다. 오류가 아니고 학습은 그대로 진행된다(아래에 Epoch 결과가 이어서 나온다). |
| `TqdmDeprecationWarning: This function will be removed in tqdm==5.0.0` | 책 코드가 옛 이름 `tqdm_notebook`을 써서 나오는 경고이다. 지금 버전에서는 정상 동작하므로 그대로 둔다(진행 막대가 이어서 나온다). |
| `ModuleNotFoundError: No module named 'torchsummary'` | `pip install "numpy<2" torchsummary` 후 Kernel → Restart를 한다. |
| `ImportError: IProgress not found` | 주피터 진행 막대용 `ipywidgets`가 없는 것이다. `pip install "numpy<2" ipywidgets` 후 Kernel → Restart를 한다. |
| `TqdmDeprecationWarning` | 공식 노트북에도 나오는 경고이다. 무시해도 된다. |
| [셀 21] 그림 제목이 실제 이미지와 안 맞음 | 책 코드 그대로이다. [셀 20]이 이미지와 상관없이 결과 표에서 **무작위로** 레이블을 고르기 때문이다. |
| 정확도가 60% 안팎 | 훈련 데이터가 400장뿐이기 때문이다. [셀 3]의 주석이 말하듯, 데이터를 늘리면 좋아진다. |
| `Softmax` + `CrossEntropyLoss` | `CrossEntropyLoss`가 안에서 소프트맥스를 한 번 더 계산한다. 책 코드 그대로 두었지만, 학습이 느린 원인 중 하나이다. |
| `relu5`가 정의만 되고 쓰이지 않음 | 책 코드 그대로이다. 실행에는 문제없다. |
| `FileNotFoundError` 또는 레이블이 `None` | 경로를 바꿀 때 `\` 대신 `/`를 썼는지 확인한다. |

## 02-alexnet.md (6-1-2 AlexNet (개·고양이 분류))

| 상황 | 설명 |
|---|---|
| 새 노트북에서 [셀 3]이 `NameError: name 'random' is not defined` | [셀 1]에 `random`이 없기 때문이다. `import random`과 `from matplotlib import pyplot as plt`를 추가한다. |
| [셀 13]에서 `NameError: name 'time' is not defined` | 6-1-1의 [셀 17]에서 불러온 `time`을 쓴다. 새 노트북이라면 `import time`을 추가한다. |
| 정확도가 50% 근처에서 오르지 않음 | 책 코드 그대로의 결과이다. 데이터 400장, 10에포크로는 큰 모델이 거의 학습되지 않는다. |
| `test_dataset`이 검증 데이터로 만들어짐 | [셀 6]의 `test_dataset`은 `val_images_filepaths`를 쓴다. 책 코드 그대로이고, 이후 셀에서 쓰이지 않아 결과에는 영향이 없다. |
| [셀 17] 그림 제목이 이미지와 안 맞음 | 6-1-1과 같은 이유이다(무작위로 레이블을 고름). |

## 03-vggnet.md (6-1-3 VGGNet (개·고양이 분류))

| 상황 | 설명 |
|---|---|
| [셀 19]에서 `NameError: name 'time' is not defined` | [셀 1]에 `time`이 없다. 6-1-1에 이어서 하는 게 아니라면 [셀 1]에 `import time`을 추가한다. |
| [셀 24]에서 `NameError: name 'plt' is not defined` | 같은 이유이다. `import matplotlib.pyplot as plt`를 추가한다. |
| 정확도가 50% 근처 | 책 코드 그대로의 결과이다. 학습률 `1e-7`이 너무 작아 거의 학습되지 않는다. 바꿔 보려면 `lr = 1e-4` 정도로 올린다(책과 다름). |
| [셀 22]에서 맞힌 예제가 4개 미만이면 [셀 25]에서 `IndexError` | 테스트 데이터가 12장뿐이라 생길 수 있다. `N_IMAGES`를 줄인다. |
| 메모리 부족 | VGG는 크고 배치가 128장이다. `BATCH_SIZE`를 32 정도로 줄인다. |

## 04-resnet.md (6-1-5 ResNet (개·고양이 분류))

| 상황 | 설명 |
|---|---|
| `Acc @5`가 항상 100% | 클래스가 2개뿐이고 `k = 2`라서, 2순위 안에 정답이 항상 들어간다. 의미 있는 값은 `Acc @1`이다. 변수 이름의 `5`는 이름일 뿐이다. |
| 정확도가 50% 근처 | 책 코드 그대로의 결과이다. 학습률 `1e-7`이 매우 작고, ResNet50을 처음부터 400장으로 학습하기 때문이다. |
| [셀 24]는 가장 좋은 모델이 아니라 마지막 모델로 예측함 | 저장한 `ResNet-model.pt`를 다시 불러오지 않는다. 가장 좋은 모델로 하려면 [셀 24] 앞에 `model.load_state_dict(torch.load('ResNet-model.pt'))`를 추가한다(책에 없음). |
| [셀 25] 그림 제목이 이미지와 안 맞음 | 6-1-1과 같은 이유이다(무작위로 레이블을 고름). |
| 메모리 부족 | `batch_size`를 16으로 줄인다. |
