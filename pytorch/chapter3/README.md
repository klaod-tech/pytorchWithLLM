# 3장: 머신 러닝 핵심 알고리즘

> 참고 교재: 딥러닝 파이토치 교과서 (서지영, 길벗), 3장
> 범위: **지도 학습(KNN, SVM, 결정 트리, 로지스틱·선형 회귀) → 비지도 학습(K-평균, PCA + DBSCAN)**
> 이전: [../chapter2/README.md](../chapter2/README.md) / 다음: [../chapter4/README.md](../chapter4/README.md)

> 실습 환경: **Python 3.9 / PyTorch 1.9.0 (CPU) / Jupyter Notebook**. 3장은 scikit-learn만 쓰고 **추가 설치가 없다**.

## 문서 읽는 법
- `[셀 N]` 하나 = 주피터 노트북 셀 하나. 위에서부터 그대로 옮겨 적고 **Shift+Enter**로 실행한다.
- 코드 아래 글머리(`- 코드: 설명`)는 그 줄이 하는 일이다. 입력하지 않는다.
- **▼ 출력값** 표시가 붙은 블록은 **실행 결과**다(내 결과와 숫자가 달라도 괜찮다).
- 코드의 데이터 경로는 **파일 이름만** 쓰도록 이미 바꿔 두었다(`# ★ 변경 (책: ...)`). 데이터는 **노트북과 같은 폴더**에 받는다.
- 모든 코드는 공식 예제 `chap03/python_3장.ipynb` 그대로다.

## 진행 순서
| 순서 | 문서 | 내용 | 교재 | 데이터 |
|---|---|---|---|---|
| 1 | [01-knn.md](01-knn.md) | K-최근접 이웃, 최적의 k 찾기 | 3-1-1 | `iris.data` |
| 2 | [02-svm.md](02-svm.md) | 서포트 벡터 머신 | 3-1-2 | sklearn 내장 |
| 3 | [03-decision-tree.md](03-decision-tree.md) | 결정 트리 (타이타닉 생존 예측) | 3-1-3 | `train.csv` |
| 4 | [04-regression.md](04-regression.md) | 로지스틱 회귀(손글씨 숫자), 선형 회귀(기온) | 3-1-4 | sklearn 내장, `weather.csv` |
| 5 | [05-kmeans.md](05-kmeans.md) | K-평균 군집화, 엘보 방법 | 3-2-1 | `sales data.csv` |
| 6 | [06-pca-dbscan.md](06-pca-dbscan.md) | PCA로 2차원 축소 + DBSCAN 군집화 | 3-2-3 (3-2-2 포함) | `credit card.csv` |
| - | [troubleshooting.md](troubleshooting.md) | 문서별 오류와 주의사항 | | |

## 준비 (데이터)
창 ②에서 (`chapter03` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter03
curl -L -o iris.data https://github.com/gilbutITbook/080289/raw/main/chap03/data/iris.data
curl -L -o train.csv https://github.com/gilbutITbook/080289/raw/main/chap03/data/titanic/train.csv
curl -L -o weather.csv https://github.com/gilbutITbook/080289/raw/main/chap03/data/weather.csv
curl -L -o "sales data.csv" "https://github.com/gilbutITbook/080289/raw/main/chap03/data/sales%20data.csv"
curl -L -o "credit card.csv" "https://github.com/gilbutITbook/080289/raw/main/chap03/data/credit%20card.csv"
cd ..
```
- `sales data.csv`, `credit card.csv`는 이름에 띄어쓰기가 있어서 따옴표로 감싼다.
- 02(SVM) [셀 1]의 `import tensorflow as tf`는 문서 코드에서 이미 `#`으로 막아 두었다(텐서플로 미설치, 이 예제에서 안 씀).

## 커밋 지점
각 시점에서 노트북을 저장(Ctrl+S)한 뒤 창 ②에서 커밋·푸시한다(`git add .` → `git commit -m "..."` → `git push`).

| 시점(문서·셀) | 노트북 이름 예시 | 확인할 결과 | 커밋 메시지 예시 |
|---|---|---|---|
| 01 [셀 6] | `03_01_knn` | `정확도 ... 으로 최적의 k는 ... 입니다.` | `3장 3-1-1 KNN` |
| 02 [셀 3] | `03_02_svm` | `정확도: 0.988889` | `3장 3-1-2 SVM` |
| 03 [셀 7] | `03_03_decision_tree` | 2×2 혼동 행렬 표 | `3장 3-1-3 결정 트리` |
| 04 [셀 6], [셀 13] | `03_04_regression` | 혼동 행렬 히트맵, `평균제곱법`·`루트 평균제곱법` | `3장 3-1-4 로지스틱·선형 회귀` |
| 05 [셀 5] | `03_05_kmeans` | 엘보 그래프 (`Optimal k`) | `3장 3-2-1 K-평균` |
| 06 [셀 5]~[셀 7] | `03_06_pca_dbscan` | `min_samples` 3·50·100 군집 산점도 | `3장 3-2-3 PCA + DBSCAN` |

## 만들지 않은 절
| 절 | 이유 |
|---|---|
| 3-1 지도 학습, 3-2 비지도 학습 (도입) | 설명만 있다. |
| 3-2-2 밀도 기반 군집 분석 | 공식 노트북에 따로 된 코드가 없고, DBSCAN 코드는 06(3-2-3)에 들어 있다. |
