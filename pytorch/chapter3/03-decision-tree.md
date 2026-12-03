# 03. 결정 트리 (교재 3-1-3)

> 출처: 출판사 공식 예제 `chap03/python_3장.ipynb` (코드는 노트북 그대로)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (9초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter03
if not exist 03_03_decision_tree.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 03_03_decision_tree.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter03\03_03_decision_tree.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter03` → `03_03_decision_tree.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter03` 폴더를 먼저 만든다.

## 핵심 개념

- "성별이 여성인가?", "나이가 10세 미만인가?"처럼 **질문을 이어 가며** 데이터를 나누는 모델이다.
- 결과가 나무 모양이라 왜 그렇게 판단했는지 해석하기 쉽다.

## 준비

창 ②에서 (`chapter03` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter03
curl -L -o train.csv https://github.com/gilbutITbook/080289/raw/main/chap03/data/titanic/train.csv
cd ..
```
- **경로**: [셀 1]의 `'../chap03/data/titanic/train.csv'` → `'train.csv'` — 코드에 이미 반영함(`# ★ 변경`)
- 추가 설치 없음

---

## [셀 1] 데이터 불러오기

```python
import pandas as pd
df = pd.read_csv('train.csv', index_col='PassengerId')  # ★ 변경 (책: '../chap03/data/titanic/train.csv')
print(df.head())
```

- `index_col='PassengerId'`: 승객 번호 열을 행 번호(인덱스)로 쓴다.
- `df.head()`: 처음 5행을 확인한다.

## [셀 2] 필요한 열 고르기와 전처리

```python
df = df[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Survived']]
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = df.dropna() 
X = df.drop('Survived', axis=1)
y = df['Survived']
```

- `df[['Pclass', ...]]`: 좌석 등급, 성별, 나이, 동승 가족 수, 요금, 생존 여부만 남긴다.
- `.map({'male': 0, 'female': 1})`: 문자로 된 성별을 숫자로 바꾼다.
- `df.dropna()`: 빈 값(주로 나이)이 있는 행을 지운다.
- `df.drop('Survived', axis=1)`: 생존 여부를 뺀 나머지 열을 입력 X로 쓴다.
- `df['Survived']`: 생존 여부(0/1)를 정답 y로 쓴다.

## [셀 3] 훈련/테스트 분리

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=1)
```

`test_size`를 따로 정하지 않으면 25%를 테스트용으로 쓴다.

## [셀 4] 모델 생성

```python
from sklearn import tree
model = tree.DecisionTreeClassifier()
```

## [셀 5] 학습

```python
model.fit(X_train, y_train)
```

**▼ 출력값**
```
DecisionTreeClassifier()
```

## [셀 6] 정확도

```python
y_predict = model.predict(X_test)
from sklearn.metrics import accuracy_score
accuracy_score(y_test, y_predict)
```

**▼ 출력값**
```
0.8379888268156425
```

## [셀 7] 혼동 행렬을 표로 보기

```python
from sklearn.metrics import confusion_matrix
pd.DataFrame(
    confusion_matrix(y_test, y_predict),
    columns=['Predicted Not Survival', 'Predicted Survival'],
    index=['True Not Survival', 'True Survival']
)
```

- `confusion_matrix(y_test, y_predict)`: 실제와 예측을 비교한 2×2 표를 만든다.
- `columns=` / `index=`: 열은 예측, 행은 실제 결과로 이름을 붙인다.

**▼ 출력값**
```
                   Predicted Not Survival  Predicted Survival
True Not Survival                      99                  13
True Survival                          16                  51
```

대각선(99, 51)이 맞힌 개수이다.

---
다음: [04-regression.md](04-regression.md)
