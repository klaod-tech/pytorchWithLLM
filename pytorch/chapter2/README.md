# 2장: 실습 환경 설정과 파이토치 기초

> 참고 교재: 딥러닝 파이토치 교과서 (서지영, 길벗), 2장
> 범위: **텐서 다루기 → 데이터 준비 → 모델 정의 → 모델 평가 → 훈련 모니터링 → 파이토치 코드 맛보기(자동차 등급 분류)**
> 이전: [../setting/README.md](../setting/README.md) (환경 세팅) / 다음: [../chapter3/README.md](../chapter3/README.md)

> 실습 환경: **Python 3.9 / PyTorch 1.9.0 (CPU) / Jupyter Notebook**. 세팅이 안 되어 있으면 [../setting/README.md](../setting/README.md)부터 한다.

## 문서 읽는 법
- `[셀 N]` 하나 = 주피터 노트북 셀 하나. 위에서부터 그대로 옮겨 적고 **Shift+Enter**로 실행한다.
- 코드 아래 글머리(`- 코드: 설명`)는 그 줄이 하는 일이다. 입력하지 않는다.
- **▼ 출력값** 표시가 붙은 블록은 **실행 결과**다(내 결과와 숫자가 달라도 괜찮다).
- 훈련 셀 아래 `⏱ 빨리 돌리기`가 있으면 에포크 숫자만 줄여 적어도 된다. 정확도·그래프가 책·실행 결과 블록과 달라도 괜찮다(교수님 기준: 정확도는 보지 않음).
- `[셀 0] 추가 설치`가 있으면 먼저 실행 → **Kernel → Restart** → 셀 맨 앞에 `#`을 붙여 막는다.
- 코드의 데이터 경로는 **파일 이름만** 쓰도록 이미 바꿔 두었다(`# ★ 변경 (책: ...)`). 데이터는 **노트북과 같은 폴더**에 받는다.

## 진행 순서
| 순서 | 문서 | 내용 | 교재 | 코드 출처 |
|---|---|---|---|---|
| 1 | [01-tensor.md](01-tensor.md) | 텐서 생성, 넘파이 변환, 인덱싱, 연산, `view` | 2-2-1 | 공식 노트북 그대로 |
| 2 | [02-data.md](02-data.md) | CSV를 읽어 텐서로 변환 | 2-2-2 | 책 설명 바탕 (책과 대조 필요) |
| 3 | [03-model.md](03-model.md) | `nn.Linear`, `nn.Module` 상속 모델 | 2-2-3 | 책 설명 바탕 (책과 대조 필요) |
| 4 | [04-evaluate.md](04-evaluate.md) | torchmetrics로 정확도 계산 | 2-2-6 | 책 설명 바탕 (책과 대조 필요) |
| 5 | [05-tensorboard.md](05-tensorboard.md) | 텐서보드로 손실 기록 | 2-2-7 | 책 설명 바탕 (책과 대조 필요) |
| 6 | [06-car-evaluation.md](06-car-evaluation.md) | 자동차 등급 분류 (임베딩 + 완전연결층) | 2-4 | 공식 노트북 그대로 |
| - | [troubleshooting.md](troubleshooting.md) | 문서별 오류와 주의사항 | | |

## 준비 (데이터)
창 ②에서 (`chapter02` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter02
curl -L -o car_evaluation.csv https://github.com/gilbutITbook/080289/raw/main/chap02/data/car_evaluation.csv
curl -L -o class2.csv https://github.com/gilbutITbook/080289/raw/main/chap09/data/class2.csv
cd ..
```
- `car_evaluation.csv`: 06에서 쓴다.
- `class2.csv`: 02에서 쓴다. 2장 폴더가 아니라 **9장 폴더**에 있다.

## 커밋 지점
각 시점에서 노트북을 저장(Ctrl+S)한 뒤 창 ②에서 커밋·푸시한다(`git add .` → `git commit -m "..."` → `git push`).

| 시점(문서·셀) | 노트북 이름 예시 | 확인할 결과 | 커밋 메시지 예시 |
|---|---|---|---|
| 01 [셀 5] | `02_01_tensor` | `torch.Size([2, 2])`와 `view` 결과 4개 | `2장 2-2-1 텐서 다루기` |
| 02 [셀 1] | `02_02_data` | (출력 없음) 오류 없이 실행 | `2장 2-2-2 데이터 준비` |
| 03 [셀 2] | `02_03_model` | 0~1 사이 값 하나 (`tensor([[0.6...]])`) | `2장 2-2-3 모델 정의` |
| 04 [셀 2] | `02_04_evaluate` | 배치 10개 정확도 + `Accuracy on all data` | `2장 2-2-6 모델 평가` |
| 05 실행 | `02_05_tensorboard` | 브라우저 `http://localhost:6006`의 Loss 그래프 | `2장 2-2-7 텐서보드` |
| 06 [셀 21] | `02_06_car_evaluation` | 혼동 행렬, `0.7536...` | `2장 2-4 파이토치 코드 맛보기` |

## 만들지 않은 절
| 절 | 이유 |
|---|---|
| 2-1 파이토치 개요 | 이론만 있다. |
| 2-2-4 모델의 파라미터 정의 | 확인한 페이지에 코드가 없다(뒤 페이지에 있는지는 확인 필요). |
| 2-2-5 모델 훈련 | 그림으로만 설명한다. 훈련 순서는 05·06 코드에 나온다. |
| 2-3 실습 환경 설정 | [../setting/README.md](../setting/README.md)와 같은 내용이다. |
