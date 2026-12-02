# 06. 캐글 (Kaggle)

> 교재 부록 A.2 캐글. 브라우저에서 쓰는 서비스라 PC에 설치할 것이 없다. 구글 계정으로 가입한다.
> 1~3절은 책 부록 순서 그대로다. 4절(타이타닉 연습)과 5절(캐글 → 깃허브)은 **책에 없음**. 시험 대비로 넣었다.
> 캐글 데이터를 코랩으로 가져오는 방법(캐글 API)은 [05-colab.md](05-colab.md) 3절.

## 핵심 개념
| 항목 | 내용 |
|---|---|
| 정체 | 데이터 분석 대회 + 데이터셋·코드 공유 사이트 |
| 장점 | 대회 참가·채점, 데이터셋이 노트북에 바로 붙음, 무료 GPU, 패키지 설치 불필요 |
| 주의 | 대회 제출용 노트북은 **인터넷 접근을 꺼야** 제출된다 |
| 주소 | https://www.kaggle.com/ |

- **제출(Submit to Competition)**: 내 노트북이 만든 예측 파일(`submission.csv`)을 대회에 내서, 캐글이 숨겨 둔 정답과 비교해 **점수**를 받는 것이다.
- 캐글 노트북에도 **최신 파이토치(2.x)**가 깔려 있다. `iter(loader).next()`는 `next(iter(loader))`로 바꿔야 한다.

---

## 1. 가입과 대회 참가
1. https://www.kaggle.com/ → **Register** → 구글 계정으로 가입
2. 위 메뉴 **Compete** → 대회 고르기 (상금 `$`가 없는 대회가 입문용)
3. 대회 페이지 → **Join Competition** → 규칙 창에서 **I Understand and Accept**
4. **Overview**(목표), **Evaluation**(채점 방법·제출 파일 형식), **Data**(데이터셋)를 확인한다.
- 책 부록의 Jane Street 대회는 끝났을 수 있다. 연습은 4절의 **Titanic**으로 한다.

## 2. 캐글 노트북에서 코드 작성
1. 대회 페이지 → **Code**(책에서는 Notebooks) → **New Notebook**
2. 처음부터 들어 있는 셀을 실행하면 데이터 파일 경로가 나온다.
```python
import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))
```
3. **+ Code**로 셀을 추가하고, 출력된 경로를 복사해 판다스로 읽는다.
```python
import pandas as pd
train = pd.read_csv('/kaggle/input/대회이름/train.csv')
```
4. 결과는 `/kaggle/working/`에 저장한다(대회가 정한 제출 파일 이름, 예: `submission.csv`).
```python
submission.to_csv('/kaggle/working/submission.csv', index=False)
```
- GPU는 오른쪽 **Settings → Accelerator**에서 켠다(휴대폰 인증이 필요할 수 있다).

## 3. 제출 (Submit to Competition)
1. 노트북에서 제출 파일을 `/kaggle/working/submission.csv`로 저장한다(4절 예시).
2. 오른쪽 **Settings**에서 **Internet**을 **끈다** (켜져 있으면 제출이 안 된다).
3. 오른쪽 위(또는 오른쪽 패널)의 **Submit to Competition** 클릭
   - 버전 저장을 묻는 창이 뜨면 **Save** → 노트북이 처음부터 다시 실행된다(몇 분).
   - 제출할 출력 파일로 `submission.csv`를 고르고 **Submit**.
4. 채점이 끝나면 점수가 나온다. 대회 페이지 **Leaderboard**에서 내 이름과 점수를 확인한다.
- 책 부록은 대회 페이지의 **Submit Predictions** → **Submit**으로 설명한다. 같은 단계다(화면에 따라 버튼 이름이 다르다).
- 버튼 위치는 캐글 화면이 바뀌면 달라질 수 있다(확인 필요). 안 보이면 대회 페이지의 **Submit Predictions**를 쓴다.

## 4. 연습 대회: Titanic (책에 없음, 입문용, 항상 열려 있음)
3장 결정 트리와 같은 데이터다.

1. **Compete** → 검색창에 `Titanic` → **Titanic - Machine Learning from Disaster** → **Join Competition**
2. **Code → New Notebook** 후 셀에 입력하고 실행한다.

```python
import pandas as pd
from sklearn import tree

train = pd.read_csv('/kaggle/input/titanic/train.csv')
test = pd.read_csv('/kaggle/input/titanic/test.csv')

features = ['Pclass', 'Sex', 'SibSp', 'Parch']
X = train[features].copy()
X['Sex'] = X['Sex'].map({'male': 0, 'female': 1})
y = train['Survived']
X_test = test[features].copy()
X_test['Sex'] = X_test['Sex'].map({'male': 0, 'female': 1})

model = tree.DecisionTreeClassifier(max_depth=5, random_state=1)
model.fit(X, y)

submission = pd.DataFrame({'PassengerId': test['PassengerId'],
                           'Survived': model.predict(X_test)})
submission.to_csv('/kaggle/working/submission.csv', index=False)
submission.head()
```
- `features`: 빈 값이 없는 열만 골랐다(3장처럼 `Age`, `Fare`를 쓰면 테스트 데이터의 빈 값을 따로 채워야 한다).
- `.map({'male': 0, 'female': 1})`: 성별을 숫자로 바꾼다(3장 결정 트리와 같음).
- `DecisionTreeClassifier(max_depth=5, ...)`: 3장의 결정 트리. 깊이를 제한해 과적합을 줄인다.
- `submission`: 대회가 정한 형식(`PassengerId`, `Survived` 두 열)으로 만든다. 형식은 **Data** 탭의 `gender_submission.csv`와 같다.
- `/kaggle/working/submission.csv`: 이 위치에 저장해야 제출할 때 파일 목록에 나온다.

3. 3절대로 **Submit to Competition** → 점수(정확도, 0~1)가 나오면 끝이다.

## 5. 캐글 노트북을 깃허브에 올리기 (책에 없음)
- 가장 확실한 방법: 캐글 노트북 메뉴 **File → Download Notebook**으로 `.ipynb`를 받아 작업폴더에 넣고, 창 ②에서 `git add .` → `git commit -m "캐글 타이타닉 제출"` → `git push`.
- 캐글 노트북의 **File → Link to GitHub**로 바로 올리는 기능도 있다(메뉴 이름과 동작은 확인 필요).

## 캡처·커밋 지점
| 시점(절) | 화면에 보일 결과 | 커밋 메시지 예시 |
|---|---|---|
| 1절 | 대회 페이지에 참가 완료 표시 | - |
| 4절 2번 | `submission.head()` 표 (`PassengerId`, `Survived`) | - |
| 3절 | **Submit to Competition** 후 점수 화면, **Leaderboard**의 내 이름 | (5절) `캐글 타이타닉 제출` |

---
다음: [../chapter2/README.md](../chapter2/README.md)
