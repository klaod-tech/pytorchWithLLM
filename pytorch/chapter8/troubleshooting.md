# 8장 오류와 해결 모음

문서별로 정리했다. 각 문서 맨 위의 "막히면" 링크로 들어온다.

## 01-batch-norm.md (8-3-1 배치 정규화)

| 상황 | 설명 |
|---|---|
| [셀 2] 내려받기 실패 | 인터넷 연결 확인 후 다시 실행한다. |
| `dataiter.next()` 오류 | 파이토치 1.9에서는 된다. 더 새 버전(코랩 등)에서는 `next(dataiter)`로 쓴다. |
| 그래프가 20개나 나옴 | 책 코드가 `for` 안에서 그래프를 그리기 때문이다. 정상이다. |

## 02-dropout.md (8-3-2 드롭아웃)

| 상황 | 설명 |
|---|---|
| 그래프가 20개 나옴 | 50번마다 그리기 때문이다. 정상이다. |
| 새 노트북에서 `NameError: name 'torch'/'plt' is not defined` | 01의 [셀 1]에서 불러온 것을 쓴다. `import torch`, `import matplotlib.pyplot as plt`를 추가한다. |

## 03-early-stopping.md (8-3-3 조기 종료)

| 상황 | 설명 |
|---|---|
| `FileNotFoundError: ... img/accuracy.png` | `img` 폴더가 없다. 창 ②에서 `mkdir img`. |
| 조기 종료 메시지(`EarlyStopping counter`)가 안 나옴 | 주피터에서는 `args`가 모두 False라서 조기 종료가 꺼져 있다(책 코드 그대로). [셀 8] 아래 `args['early_stopping'] = True`를 실행한 뒤 [셀 12]부터 다시 실행한다. |
| 진행 막대가 줄마다 새로 찍힘 | 주피터에서 일반 `tqdm`을 써서 그렇다. 결과에는 문제없다. |
| 너무 오래 걸림 | ResNet50 전체를 CPU로 학습하기 때문이다. `epochs`를 줄인다. |
| `checkpoint.pt`, `.pth`가 깃허브에 안 올라감 | `.gitignore`에서 막아 둔 것이다(용량이 큼). 정상이다. |
| 스크립트로 실행하고 싶을 때 | 공식 저장소의 `es-python_8장.py`를 받아 창 ②에서 `conda activate 가상환경이름` → `python es-python_8장.py --early-stopping` (경로는 파일 안에서 바꿔야 함). |
