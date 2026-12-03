# 8장: 성능 최적화

> 참고 교재: 딥러닝 파이토치 교과서 (서지영, 길벗), 8장
> 범위: **GPU 환경 확인(8-2-2) → 배치 정규화 → 드롭아웃 → 조기 종료(+ 학습률 스케줄러)**
> 이전: [../chapter7/README.md](../chapter7/README.md) / 다음: [../chapter9/README.md](../chapter9/README.md)

> **8-2-2 GPU(CUDA)**: GPU 전용 환경 `torch_gpu`는 이 PC에 만들어 두었다. 시험 날 [00-gpu-capture.md](00-gpu-capture.md)대로 **창 ②(Anaconda Prompt)에서** `conda env list`로 `torch_gpu` 확인 → `nvidia-smi` → `conda activate torch_gpu` → 확인 명령 → `conda activate 가상환경이름`으로 돌아온다. 노트북은 만들지 않는다.
> 01~03(배치 정규화, 드롭아웃, 조기 종료)은 다른 장처럼 실습용 환경(CPU)에서 한다.

> 실습 환경: **Python 3.9 / PyTorch 1.9.0 (CPU) / Jupyter Notebook**. 01·02는 공식 예제 `chap08/python_8장.ipynb`, 03은 `chap08/es-python_8장.ipynb` 그대로다.
> 노트북 제목은 `8.3.2 배치 정규화와 드롭아웃` 하나지만, 책 목차(8-3-1 배치 정규화, 8-3-2 드롭아웃)에 맞춰 둘로 나눴다.

## 문서 읽는 법
- `[셀 N]` 하나 = 주피터 노트북 셀 하나. 위에서부터 그대로 옮겨 적고 **Shift+Enter**로 실행한다.
- 코드 아래 글머리(`- 코드: 설명`)는 그 줄이 하는 일이다. 입력하지 않는다.
- **▼ 출력값** 표시가 붙은 블록은 **실행 결과**다(내 결과와 숫자가 달라도 괜찮다).
- 훈련 셀 아래 `⏱ 빨리 돌리기`가 있으면 그 숫자만 줄여 적는다. 정확도·그래프가 책과 달라도 괜찮다.
- `[셀 0] 추가 설치`가 있으면 먼저 실행 → **Kernel → Restart** → 셀 맨 앞에 `#`을 붙여 막는다.

## 진행 순서
| 순서 | 문서 | 내용 | 교재 | 데이터 | CPU 소요 |
|---|---|---|---|---|---|
| 0 | [00-gpu-capture.md](00-gpu-capture.md) | **GPU 전용 환경 세팅, `nvidia-smi`·`torch.cuda.is_available()` 확인** | 8-2-2 | 없음 | 몇 분(설치) |
| 1 | [01-batch-norm.md](01-batch-norm.md) | 배치 정규화 있는/없는 모델의 손실 비교 | 8-3-1 | FashionMNIST (자동) | 에포크당 수십 초 |
| 2 | [02-dropout.md](02-dropout.md) | 드롭아웃 있는/없는 모델의 과적합 비교 | 8-3-2 | 코드가 만듦 | 짧음 |
| 3 | [03-early-stopping.md](03-early-stopping.md) | ResNet50 핫도그 분류 + 조기 종료·학습률 스케줄러 | 8-3-3 | `archive.zip` | 에포크당 약 6분 |
| - | [troubleshooting.md](troubleshooting.md) | 문서별 오류와 주의사항 | | | |

## 준비 (데이터)
창 ②에서 (03용, `chapter08` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter08
curl -L -o archive.zip https://github.com/gilbutITbook/080289/raw/main/chap08/data/archive.zip
mkdir archive
tar -xf archive.zip -C archive
mkdir img
cd ..
```
- `archive.zip` 안에 `train/`, `test/`가 바로 들어 있어서 `archive` 폴더를 먼저 만든다.
- `img`: 03의 마지막 셀이 그래프·모델을 저장하는 폴더.

## 커밋 지점
각 시점에서 노트북을 저장(Ctrl+S)한 뒤 창 ②에서 커밋·푸시한다(`git add .` → `git commit -m "..."` → `git push`).

| 시점(문서·셀) | 노트북 이름 예시 | 확인할 결과 | 커밋 메시지 예시 |
|---|---|---|---|
| 00 1절, 3절 | (명령 창) | `nvidia-smi` 표, `1.9.0 10.2 True` / `GeForce GTX 1050` | `8장 8-2-2 GPU 환경 확인` |
| 01 [셀 16] | `08_01_batch_norm` | 노랑(Normal)·파랑(BatchNorm) 손실 그래프 | `8장 8-3-1 배치 정규화` |
| 02 [셀 5] | `08_02_dropout` | normal·dropout 예측선과 테스트 손실 | `8장 8-3-2 드롭아웃` |
| 03 [셀 15], [셀 16] | `08_03_early_stopping` | 에포크별 Train/Val Loss·Acc, (켰다면) `EarlyStopping counter`, 정확도·손실 그래프 | `8장 8-3-3 조기 종료` |

## 만들지 않은 절
| 절 | 이유 |
|---|---|
| 8-1 (8-1-1 ~ 8-1-4) | 데이터·알고리즘·튜닝·앙상블 설명만 있다. |
| 8-2-1 CPU와 GPU | 설명만 있다. |
