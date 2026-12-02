# 01. 희소 표현 기반 임베딩 (원-핫 인코딩) (교재 10-1-1)

> 출처: 출판사 공식 예제 `chap10/python_10장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#10.1.1 희소표현(Sparse Representation)`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> 📓 **새 노트북**: 주피터 **New → 가상환경이름** → 위쪽 `Untitled`를 눌러 제목을 `10_01_sparse`으로 바꾼다. 이 문서의 셀은 모두 이 노트북에 적는다.
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (8초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 핵심 개념

- **임베딩**: 단어·문장을 컴퓨터가 계산할 수 있는 숫자 벡터로 바꾸는 것.
- **희소 표현**: 단어마다 자기 자리만 1이고 나머지는 0인 벡터(원-핫). 단어가 많으면 벡터가 길고 대부분 0이며, 단어끼리 비슷한 정도를 나타내지 못한다.
- `LabelEncoder`: 문자 범주를 0, 1, 2… 번호로 바꾼다.

## 준비

창 ②에서 `cd /d 작업폴더` 후:
```
curl -L -o class2.csv https://github.com/gilbutITbook/080289/raw/main/chap10/data/class2.csv
```
- 경로: `"../chap10/data/class2.csv"` → `"class2.csv"`
- 추가 설치 없음.

---

## [셀 1] 레이블 인코딩

```python
import pandas as pd
class2=pd.read_csv("../chap10/data/class2.csv")

from sklearn import preprocessing 
label_encoder = preprocessing.LabelEncoder()
onehot_encoder = preprocessing.OneHotEncoder()

train_x = label_encoder.fit_transform(class2['class2'])
train_x
```

- `preprocessing.LabelEncoder()`: 범주를 번호로 바꾸는 도구.
- `OneHotEncoder()`: 원-핫 벡터로 바꾸는 도구(이 셀에서는 만들기만 한다).
- `fit_transform(class2['class2'])`: `class2` 열의 `N`, `I`, `B`를 알파벳 순서대로 2, 1, 0으로 바꾼다.

**▼ 출력값**
```
array([2, 2, 1, 0, 1, 0])
```

---
다음: [02-count-based.md](02-count-based.md)
