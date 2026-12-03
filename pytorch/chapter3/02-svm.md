# 02. 서포트 벡터 머신 (SVM) (교재 3-1-2)

> 출처: 출판사 공식 예제 `chap03/python_3장.ipynb` (코드는 노트북 그대로)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (9초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter03
if not exist 03_02_svm.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 03_02_svm.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter03\03_02_svm.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter03` → `03_02_svm.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter03` 폴더를 먼저 만든다.

## 핵심 개념

- 두 클래스 사이의 **경계(결정 경계)**를 긋되, 경계와 가장 가까운 데이터(서포트 벡터) 사이의 거리(**마진**)가 최대가 되도록 긋는다.
- `kernel`로 경계 모양을 정한다. `linear`는 직선, `rbf`나 `poly`는 곡선 경계이다.

## 준비

- 데이터: sklearn에 들어 있는 붓꽃 데이터 (내려받을 필요 없음)
- 추가 설치 없음. [셀 1]의 `import tensorflow` 줄은 이미 `#`으로 막아 두었다(텐서플로 미설치).

---

## [셀 1] 라이브러리 불러오기

```python
from sklearn import svm
from sklearn import metrics
from sklearn import datasets
from sklearn import model_selection

#import tensorflow as tf  # ★ 변경 (책: 주석 없음) 텐서플로 미설치, 이 예제에서 안 씀
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
```

- `from sklearn import svm`: SVM 모델이 들어 있는 모듈이다.
- `#import tensorflow as tf`: 책에는 있지만 이 예제에서는 **쓰지 않는** 줄이다. 텐서플로가 설치되어 있지 않아 그대로 두면 `ModuleNotFoundError`가 나므로 `#`으로 막아 두었다.
- `os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'`: 텐서플로 경고 메시지를 숨기는 설정이다. 있어도 문제는 없다.

## [셀 2] 데이터 불러오기와 분리

```python
iris = datasets.load_iris()
x_train, x_test, y_train, y_test = model_selection.train_test_split(iris.data, 
                                                                    iris.target, 
                                                                    test_size=0.6, 
                                                                   random_state=42)
```

- `datasets.load_iris()`: sklearn에 내장된 붓꽃 데이터를 불러온다.
- `test_size=0.6`: 60%를 테스트용으로 쓴다. 훈련 데이터가 40%뿐인 점에 주의한다.
- `random_state=42`: 나누는 방식을 고정해서 매번 같은 결과가 나오게 한다.

## [셀 3] SVM 학습과 정확도

```python
svm = svm.SVC(kernel='linear', C=1.0, gamma=0.5)
svm.fit(x_train, y_train)
predictions = svm.predict(x_test)
score = metrics.accuracy_score(y_test, predictions)
print('정확도: {0:f}'.format(score))
```

- `svm.SVC(kernel='linear', ...)`: 직선 경계를 쓰는 SVM 분류 모델을 만든다.
- `C=1.0`: 오분류를 얼마나 허용할지 정한다. 클수록 훈련 데이터에 엄격하게 맞춘다.
- `gamma=0.5`: 곡선 커널(rbf 등)에서 쓰는 값이다. `linear`에서는 쓰이지 않는다.
- `svm.fit(...)` / `svm.predict(...)`: 학습하고 예측한다.
- `'{0:f}'.format(score)`: 정확도를 소수점 6자리로 출력한다.

**▼ 출력값**
```
정확도: 0.988889
```

---
다음: [03-decision-tree.md](03-decision-tree.md)
