# 11장: 클러스터링

> 참고 교재: 딥러닝 파이토치 교과서 (서지영, 길벗), 11장
> 범위: **K-평균(파이토치) → 가우시안 혼합 모델 → 자기 조직화 지도(SOM)**
> 이전: [../chapter10/README.md](../chapter10/README.md)

> 실습 환경: **Python 3.9 / PyTorch 1.9.0 (CPU) / Jupyter Notebook**. 모든 코드는 공식 예제 `chap11/python_11장.ipynb` 그대로다.
> 12장(강화 학습)·13장(생성 모델)은 시험 범위가 아니어서 만들지 않았다.

## 문서 읽는 법
- `[셀 N]` 하나 = 주피터 노트북 셀 하나. 위에서부터 그대로 옮겨 적고 **Shift+Enter**로 실행한다.
- 코드 아래 글머리(`- 코드: 설명`)는 그 줄이 하는 일이다. 입력하지 않는다.
- **▼ 출력값** 표시가 붙은 블록은 **실행 결과**다(내 결과와 숫자가 달라도 괜찮다).
- `[셀 0] 추가 설치`가 있으면 먼저 실행 → **Kernel → Restart** → 셀 맨 앞에 `#`을 붙여 막는다.

## 진행 순서
| 순서 | 문서 | 내용 | 교재 | 추가 설치 | 데이터 |
|---|---|---|---|---|---|
| 1 | [01-kmeans.md](01-kmeans.md) | `kmeans_pytorch`로 붓꽃 3개 군집 | 11-2-1 | kmeans-pytorch | `iris.csv` |
| 2 | [02-gmm.md](02-gmm.md) | 가우시안 혼합 모델, 확률 등고선 | 11-2-2 | 없음 | `data.npy` |
| 3 | [03-som.md](03-som.md) | MiniSom으로 손글씨 숫자 지도 | 11-2-3 | minisom | sklearn 내장 |
| - | [troubleshooting.md](troubleshooting.md) | 문서별 오류와 주의사항 | | | |

## 준비 (데이터)
창 ②에서 (`chapter11` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter11
curl -L -o iris.csv https://github.com/gilbutITbook/080289/raw/main/chap11/data/iris.csv
curl -L -o data.npy https://github.com/gilbutITbook/080289/raw/main/chap11/data/data.npy
cd ..
```
- 3장 `iris.data`와 다른 파일이다(열 이름이 있는 CSV).

## 커밋 지점
각 시점에서 노트북을 저장(Ctrl+S)한 뒤 창 ②에서 커밋·푸시한다(`git add .` → `git commit -m "..."` → `git push`).

| 시점(문서·셀) | 노트북 이름 예시 | 확인할 결과 | 커밋 메시지 예시 |
|---|---|---|---|
| 01 [셀 13] | `11_01_kmeans` | 군집 색 산점도와 중심 | `11장 11-2-1 K-평균` |
| 02 [셀 2] | `11_02_gmm` | 평균·공분산, 등고선 그림 | `11장 11-2-2 GMM` |
| 03 [셀 2], [셀 3] | `11_03_som` | 거리 지도, 숫자 표시 지도 | `11장 11-2-3 SOM` |

## 만들지 않은 절
| 절 | 이유 |
|---|---|
| 11-1 클러스터링이란, 11-2 (도입) | 설명만 있다. |
