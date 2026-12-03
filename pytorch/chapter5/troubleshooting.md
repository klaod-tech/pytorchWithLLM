# 5장 오류와 해결 모음

문서별로 정리했다. 각 문서 맨 위의 "막히면" 링크로 들어온다.

## 01-cnn-fashionmnist.md (5-2 합성곱 신경망 맛보기 (FashionMNIST: DNN vs CNN))

| 상황 | 설명 |
|---|---|
| 학습 셀에서 분홍색 `UserWarning: Named tensors and all their associated APIs are an experimental feature` | 파이토치 1.9의 `max_pool2d`가 내는 경고이다. 오류가 아니고 학습은 그대로 진행된다(아래에 Epoch 결과가 이어서 나온다). |
| [셀 3] 내려받기 실패 (`HTTP Error`, `URLError`) | 인터넷 연결을 확인한다. 파이토치 1.9의 내려받기 주소가 지금도 동작하는지는 **확인 필요**하다. 실패하면 잠시 뒤 다시 실행해 본다. |
| [셀 3] `UserWarning: The given NumPy array is not writeable` | 공식 노트북에도 나오는 경고이고 문제없다. |
| 정확도 숫자가 책과 조금 다름 | 가중치가 무작위로 시작해서 실행할 때마다 조금씩 다르다. |
| `view(100, 1, 28, 28)`에서 크기 오류 | 배치 크기가 정확히 100이어야 한다. `batch_size`를 바꿨다면 이 숫자도 같이 바꾼다. |

## 02-transfer-learning.md (5-3-1 전이 학습: 특성 추출 기법 (ResNet18로 개·고양이 분류))

| 상황 | 설명 |
|---|---|
| [셀 3]·[셀 11]이 멈춘 것처럼 오래 걸리거나 `BrokenPipeError` | 윈도우 주피터에서는 `num_workers`가 0보다 크면 문제가 생길 수 있다. `num_workers=0`으로 바꿔 본다. |
| [셀 3]에서 `NameError: name 'np' is not defined` | [셀 1]에 `import numpy as np`를 추가한다. |
| [셀 18] 예측이 거의 다 틀림 | 책 코드 그대로의 결과이다. 학습한 모델은 `resnet18`인데, 예측에는 학습하지 않은 [셀 8]의 `model`을 쓴다. 학습된 모델로 보려면 `output=model(images)`를 `output=resnet18(images)`로 바꾼다(책과 다름). |
| [셀 18]에서 `NameError: name 'a' is not defined` | `a.set_title(classes[labels[i].item()])` 줄이 [셀 3]의 변수 `a`, `i`를 쓴다. 이 줄은 바로 다음 줄이 제목을 덮어쓰므로 지워도 결과가 같다. |
| [셀 4] 가중치 내려받기 실패 | 인터넷 연결을 확인한다. 한 번 받으면 `C:\Users\사용자이름\.cache\torch`에 저장되어 다시 받지 않는다. |
| `iter(...).next()` 오류 | 파이토치 1.9에서는 동작한다. 더 새 버전에서는 `next(iter(...))`로 써야 한다. |

## 03-feature-map.md (5-4-1 특성 맵 시각화)

| 상황 | 설명 |
|---|---|
| `UserWarning: Implicit dimension choice for log_softmax` | 공식 노트북에도 나오는 경고이다. 없애려면 `F.log_softmax(x, dim=1)`로 쓴다. |
| 그림이 두 개 나오고 하나는 비어 있음 | [셀 7]에서 `plt.figure`를 한 번 더 호출해서 생기는 빈 그림이다. 문제없다. |
| 고양이가 파랗게 보임 | OpenCV의 BGR 순서 때문이다. `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`로 바꾸면 원래 색이 된다(책에 없음). |
| `cv2.imread`가 `None`을 돌려줘서 다음 줄에서 오류 | 경로가 틀린 것이다. `cat.jpg` 위치를 확인한다. |
| 훅이 계속 쌓임 | [셀 6], [셀 8], [셀 10]마다 훅이 하나씩 추가된다. 결과에는 영향이 없지만, 정리하려면 `result.remove()`를 호출한다. |
