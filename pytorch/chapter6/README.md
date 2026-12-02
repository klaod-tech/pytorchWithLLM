# 6장: 합성곱 신경망 II

> 참고 교재: 딥러닝 파이토치 교과서 (서지영, 길벗), 6장
> 범위: **이미지 분류용 CNN — LeNet-5 → AlexNet → VGGNet → ResNet (개·고양이 분류)**
> 이전: [../chapter5/README.md](../chapter5/README.md) / 다음: [../chapter7/README.md](../chapter7/README.md)

> 실습 환경: **Python 3.9 / PyTorch 1.9.0 (CPU) / Jupyter Notebook**. 모든 코드는 공식 예제 `chap06/python_6장.ipynb` 그대로다.
> 노트북 안의 절 번호는 책 목차와 다르다(예: 노트북 `6.1.3 AlexNet` = 책 `6.1.2`). 문서는 **책 목차 번호**를 따른다.

## 문서 읽는 법
- `[셀 N]` 하나 = 주피터 노트북 셀 하나. 위에서부터 그대로 옮겨 적고 **Shift+Enter**로 실행한다.
- 코드 아래 글머리(`- 코드: 설명`)는 그 줄이 하는 일이다. 입력하지 않는다.
- **▼ 출력값** 표시가 붙은 블록은 **실행 결과**다(내 결과와 숫자가 달라도 괜찮다).
- 훈련 셀 아래 `⏱ 빨리 돌리기`가 있으면 에포크 숫자만 줄여 적어도 된다. 정확도·그래프가 책·실행 결과 블록과 달라도 괜찮다(교수님 기준: 정확도는 보지 않음).
- `[셀 0] 추가 설치`는 01(LeNet)에서 한 번 하면 6장 전체에 적용된다. 실행 → **Kernel → Restart** → 셀 맨 앞에 `#`.
- "6-1-1의 [셀 2]와 똑같다"처럼 적힌 셀은 01의 그 셀을 다시 적는다(같은 노트북에서 이어서 하면 건너뛰어도 된다).
- 문서마다 새 노트북을 쓴다. 02·03은 원래 01에서 불러온 `random`, `time`, `plt`를 썼는데, 새 노트북에서도 되도록 `[셀 1]`에 `# ★ 추가` 줄을 넣어 두었다.

## 진행 순서
| 순서 | 문서 | 내용 | 교재 | 노트북 제목 | 데이터 | CPU 소요 |
|---|---|---|---|---|---|---|
| 1 | [01-lenet.md](01-lenet.md) | LeNet-5 | 6-1-1 | 6.1.1 LeNet | `dogs-vs-cats` | 10에포크, 약 4분 |
| 2 | [02-alexnet.md](02-alexnet.md) | AlexNet | 6-1-2 | 6.1.3 AlexNet | `dogs-vs-cats` | 10에포크, 약 6분 |
| 3 | [03-vggnet.md](03-vggnet.md) | VGG11 (설정 리스트로 층 구성) | 6-1-3 | 6.1.4 VGGNet | `catanddog` (6장용) | 5에포크, 에포크당 7~8분 |
| 4 | [04-resnet.md](04-resnet.md) | ResNet50 (BasicBlock, Bottleneck) | 6-1-5 | 6.1.6 ResNset | `dogs-vs-cats` | 10에포크, 에포크당 약 4분 |
| - | [troubleshooting.md](troubleshooting.md) | 문서별 오류와 책 코드 버그 | | | | |

## 준비 (데이터)
창 ②에서 `cd /d 작업폴더` 후:
```
curl -L -o dogs-vs-cats.zip https://github.com/gilbutITbook/080289/raw/main/chap06/data/dogs-vs-cats.zip
mkdir dogs-vs-cats
tar -xf dogs-vs-cats.zip -C dogs-vs-cats
curl -L -o catanddog.zip https://github.com/gilbutITbook/080289/raw/main/chap06/data/catanddog.zip
mkdir catanddog
tar -xf catanddog.zip -C catanddog
```
- ZIP 안에 맨 위 폴더가 없어서 폴더를 먼저 만들고 그 안에 푼다.
- 6장 `catanddog`는 5장 것과 **내용이 다르다**. 같은 작업폴더에 5장 `catanddog`가 있으면 먼저 `ren catanddog catanddog5`로 이름을 바꾼다.
- 경로를 바꿀 때 `dogs-vs-cats/Cat/`처럼 **슬래시(`/`)를 유지**한다. 코드가 `/`로 파일 이름을 잘라 개·고양이 레이블을 정한다.
- 03의 VGG11-BN 가중치(약 500MB), 04의 ResNet50 가중치(약 100MB)는 구조 비교용이라 그 셀은 건너뛰어도 된다.

## 캡처·커밋 지점
각 시점에서 **주피터 화면**(실행 결과)을 캡처하고, 노트북을 저장(Ctrl+S)한 뒤 창 ②에서 커밋·푸시한다(`git add .` → `git commit -m "..."` → `git push`).

| 시점(문서·셀) | 노트북 이름 예시 | 화면에 보일 결과 | 커밋 메시지 예시 |
|---|---|---|---|
| 01 [셀 12] | `06_01_lenet` | `torchsummary` 요약표 | `6장 6-1-1 LeNet 모델` |
| 01 [셀 17] | `06_01_lenet` | `Best val Acc: 0.6...` | `6장 6-1-1 LeNet 학습` |
| 02 [셀 13] | `06_02_alexnet` | 에포크별 train/val Loss·Acc | `6장 6-1-2 AlexNet` |
| 03 [셀 20] | `06_03_vggnet` | `Test Loss: ...`, `Test Acc: ...%` | `6장 6-1-3 VGGNet` |
| 04 [셀 23] | `06_04_resnet` | `Train Acc @1`, `Valid Acc @1` | `6장 6-1-5 ResNet` |

## 만들지 않은 절 (책에도 코드 없음)
| 절 | 내용 |
|---|---|
| 6-1-4 | GoogLeNet (인셉션 모듈) |
| 6-2 (6-2-1 ~ 6-2-4) | 객체 인식: R-CNN, SPP, Fast R-CNN, Faster R-CNN |
| 6-3 (6-3-1 ~ 6-3-5) | 이미지 분할: FCN, 역합성곱, U-Net, PSPNet, DeepLabv3 |
