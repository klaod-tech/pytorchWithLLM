# 3장 오류와 해결 모음

문서별로 정리했다. 각 문서 맨 위의 "막히면" 링크로 들어온다.

## 01-knn.md (3-1-1 K-최근접 이웃 (KNN))

| 상황 | 설명 |
|---|---|
| 정확도·최적 k가 책과 다름 | [셀 2]에 `random_state`가 없어서 실행할 때마다 데이터가 다르게 나뉜다. 정상이다. |
| [셀 3] 테스트 데이터에도 `fit_transform` | 원래는 `X_test = s.transform(X_test)`처럼 **훈련 데이터 기준**으로 변환해야 한다. 책 코드는 그대로 두었지만 알아 둔다. |
| `FileNotFoundError` | 경로를 확인한다. 같은 폴더면 `'iris.data'`로 바꾼다. |

## 02-svm.md (3-1-2 서포트 벡터 머신 (SVM))

| 상황 | 설명 |
|---|---|
| `ModuleNotFoundError: No module named 'tensorflow'` | [셀 1]의 `import tensorflow as tf`를 주석 처리한다. 이 예제에서는 쓰지 않는다. |
| [셀 3]을 두 번 실행하면 `AttributeError: 'SVC' object has no attribute 'SVC'` | `svm = svm.SVC(...)`가 모듈 이름 `svm`을 모델 객체로 덮어써서 생긴다. [셀 1]부터 다시 실행한다. |

## 03-decision-tree.md (3-1-3 결정 트리)

| 상황 | 설명 |
|---|---|
| [셀 2]에서 `SettingWithCopyWarning` | 경고일 뿐 결과에는 문제가 없다. 없애려면 첫 줄 끝에 `.copy()`를 붙인다. |
| 정확도가 책과 조금 다름 | 결정 트리는 같은 조건의 질문이 여럿이면 무작위로 고르기 때문에 값이 조금 달라질 수 있다. 고정하려면 `DecisionTreeClassifier(random_state=0)`처럼 쓴다. |

## 04-regression.md (3-1-4 로지스틱 회귀와 선형 회귀)

| 상황 | 설명 |
|---|---|
| [셀 3]에서 `ConvergenceWarning: lbfgs failed to converge` | 반복 횟수가 모자라다는 경고이다. 공식 노트북에도 나오고 결과는 정상이다. 없애려면 `LogisticRegression(max_iter=1000)`으로 쓴다. |
| 정확도가 책과 조금 다름 | sklearn 버전에 따라 조금 다를 수 있다. |
| 로지스틱 "회귀"인데 분류? | 이름만 회귀이고, 실제로는 **분류** 모델이다. |

## 05-kmeans.md (3-2-1 K-평균 군집화)

| 상황 | 설명 |
|---|---|
| [셀 3] 결과가 0/1이 아니라 True/False로 나옴 | 판다스 2.x부터 `get_dummies`가 True/False를 돌려준다. 다음 셀에서 숫자로 바뀌므로 문제없다. |
| `KMeans`에서 `n_init` 관련 FutureWarning | sklearn 버전에 따라 나오는 경고이다. 없애려면 `KMeans(n_clusters=k, n_init=10)`으로 쓴다. |
| inertia는 k가 커질수록 계속 줄어듦 | 그래서 "가장 작은 값"이 아니라 **꺾이는 지점**을 고른다. |

## 06-pca-dbscan.md (3-2-3 주성분 분석 (PCA) + DBSCAN)

| 상황 | 설명 |
|---|---|
| [셀 2]에서 `fillna(method=...)` FutureWarning | 판다스 2.1부터 나오는 경고이고 실행은 된다. 없애려면 `X = X.ffill()`로 쓴다. |
| [셀 5]~[셀 7]에서 `KeyError` | 색 사전에 없는 군집 번호가 나온 경우이다. 공식 노트북에서는 나오지 않았지만, 나오면 사전에 번호와 색을 추가한다(예: `colours[3] = 'c'`). |
| [셀 6]에서 변수 `y`, `k`, `c` | 그래프 견본 변수로 덮어쓰인다. 같은 노트북에서 앞 절의 `y`, `k`를 다시 쓰려면 앞 셀을 다시 실행한다. |
| 3-2-2와 3-2-3이 한 파일인 이유 | 공식 노트북에서 DBSCAN 코드가 PCA 예제 안에 들어 있기 때문이다. |
