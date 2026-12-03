# 5장: 합성곱 신경망 I

> 참고 교재: 딥러닝 파이토치 교과서 (서지영, 길벗), 5장
> 범위: **합성곱 신경망 맛보기(DNN vs CNN) → 전이 학습(특성 추출) → 특성 맵 시각화**
> 이전: [../chapter4/README.md](../chapter4/README.md) / 다음: [../chapter6/README.md](../chapter6/README.md)

> 실습 환경: **Python 3.9 / PyTorch 1.9.0 (CPU) / Jupyter Notebook**. 모든 코드는 공식 예제 `chap05/python_5장.ipynb` 그대로다.

## 문서 읽는 법
- `[셀 N]` 하나 = 주피터 노트북 셀 하나. 위에서부터 그대로 옮겨 적고 **Shift+Enter**로 실행한다.
- 코드 아래 글머리(`- 코드: 설명`)는 그 줄이 하는 일이다. 입력하지 않는다.
- **▼ 출력값** 표시가 붙은 블록은 **실행 결과**다(내 결과와 숫자가 달라도 괜찮다).
- 훈련 셀 아래 `⏱ 빨리 돌리기`가 있으면 에포크 숫자만 줄여 적어도 된다. 정확도·그래프가 책·실행 결과 블록과 달라도 괜찮다(교수님 기준: 정확도는 보지 않음).
- `[셀 0] 추가 설치`가 있으면 먼저 실행 → **Kernel → Restart** → 셀 맨 앞에 `#`을 붙여 막는다. 한 번 설치하면 같은 가상환경에서는 다시 안 한다.
- 코드의 데이터 경로는 **파일 이름만** 쓰도록 이미 바꿔 두었다(`# ★ 변경 (책: ...)`). 데이터는 **노트북과 같은 폴더**에 받는다.

## 진행 순서
| 순서 | 문서 | 내용 | 교재 | 추가 설치 | CPU 소요 |
|---|---|---|---|---|---|
| 1 | [01-cnn-fashionmnist.md](01-cnn-fashionmnist.md) | FashionMNIST를 DNN과 CNN으로 각각 학습해 비교 | 5-2 | 없음 | 훈련 셀마다 수 분 |
| 2 | [02-transfer-learning.md](02-transfer-learning.md) | ResNet18 특성 추출로 개·고양이 분류 | 5-3-1 | [셀 0] opencv | 13에포크, 꽤 김 |
| 3 | [03-feature-map.md](03-feature-map.md) | 포워드 훅으로 층별 특성 맵 그리기 | 5-4-1 | [셀 0] opencv (02에서 했으면 생략) | 짧음 |
| - | [troubleshooting.md](troubleshooting.md) | 문서별 오류와 책 코드 버그 | | | |

## 준비 (데이터)
창 ②에서 (`chapter05` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter05
curl -L -o catanddog.zip https://github.com/gilbutITbook/080289/raw/main/chap05/data/catanddog.zip
mkdir catanddog
tar -xf catanddog.zip -C catanddog
curl -L -o cat.jpg https://github.com/gilbutITbook/080289/raw/main/chap05/data/cat.jpg
cd ..
```
- ZIP 안에 맨 위 폴더가 없어서 `catanddog` 폴더를 먼저 만들고 그 안에 푼다.
- 6장에도 이름이 같은 `catanddog`가 있지만 **내용이 다르다**(5장: 훈련 385 / 테스트 98, 6장: 훈련 529 / 테스트 12). 장별 폴더(`chapter05`, `chapter06`)에 따로 받으므로 섞이지 않는다.
- 01의 FashionMNIST(약 30MB)와 02의 ResNet18 가중치(약 45MB)는 코드가 **자동으로** 내려받는다(인터넷 필요).

## 커밋 지점
각 시점에서 노트북을 저장(Ctrl+S)한 뒤 창 ②에서 커밋·푸시한다(`git add .` → `git commit -m "..."` → `git push`).

| 시점(문서·셀) | 노트북 이름 예시 | 확인할 결과 | 커밋 메시지 예시 |
|---|---|---|---|
| 01 [셀 8] | `05_01_cnn_fashionmnist` | DNN `Iteration: 500 ... Accuracy: 8x%` | `5장 5-2 DNN 학습` |
| 01 [셀 11] | `05_01_cnn_fashionmnist` | CNN `Accuracy: 8x~89%` (DNN보다 높음) | `5장 5-2 CNN 학습` |
| 02 [셀 11], [셀 14] | `05_02_transfer_learning` | 에포크별 `Loss ... Acc ...`, 저장 모델별 테스트 `Acc` | `5장 5-3-1 전이 학습` |
| 03 [셀 7], [셀 9], [셀 11] | `05_03_feature_map` | 0·20·40번 층 특성 맵 4×4 그림 | `5장 5-4-1 특성 맵 시각화` |

## 만들지 않은 절 (책에도 코드 없음)
| 절 | 내용 |
|---|---|
| 5-1 (5-1-1 ~ 5-1-3) | 합성곱·풀링 계산 예시, 1D/2D/3D 합성곱 |
| 5-3-2 | 미세 조정 기법 |
| 5-5 (5-5-1 ~ 5-5-3) | 그래프 합성곱 네트워크 |

> 공식 저장소의 `python_5장(추가실습)_RandomResizedCrop.ipynb`는 **MXNet**을 써서 이 환경에서는 실행되지 않아 정리하지 않았다.
