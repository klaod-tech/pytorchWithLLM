# 03. 결측치 확인 (교재 9-2-1)

> 출처: 출판사 공식 예제 `chap09/python_9장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#9.2.1 결측치 확인하기`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (7초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter09
if not exist 09_03_missing_values.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 09_03_missing_values.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter09\09_03_missing_values.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter09` → `09_03_missing_values.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter09` 폴더를 먼저 만든다.

## 핵심 개념

- **결측치**: 비어 있는 값(NaN). 지우거나(`dropna`) 다른 값으로 채운다(`fillna`).

| 방법 | 코드 | 결과 |
|---|---|---|
| 모두 빈 행만 지우기 | `dropna(how='all')` | 한 칸이라도 값이 있으면 남긴다 |
| 빈 칸이 있는 행 지우기 | `dropna()` | 빈 칸이 하나라도 있으면 지운다 |
| 0으로 채우기 | `fillna(0)` | |
| 평균으로 채우기 | `fillna(df['x'].mean())` | 열의 평균으로 채운다 |

## 준비

창 ②에서 (`chapter09` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter09
curl -L -o class2.csv https://github.com/gilbutITbook/080289/raw/main/chap09/data/class2.csv
cd ..
```
- 경로: [셀 1]의 `'../chap09/data/class2.csv'` → `'class2.csv'` — 코드에 이미 반영함(`# ★ 변경`)
- 추가 설치 없음.

---

## [셀 1] 데이터 불러오기

```python
import pandas as pd
df = pd.read_csv('class2.csv')  # ★ 변경 (책: '../chap09/data/class2.csv')
df
```

- 6행짜리 작은 표다. `x`, `y`, `r` 열에 빈 값(NaN)이 있다.

**▼ 출력값**
```
   Unnamed: 0      id tissue class class2      x      y      r
0           0  mdb000      C  CIRC      N  535.0  475.0  192.0
1           1  mdb001      A  CIRA      N  433.0  268.0   58.0
2           2  mdb002      A  CIRA      I    NaN    NaN    NaN
3           3  mdb003      C  CIRC      B    NaN    NaN    NaN
4           4  mdb004      F  CIRF      I  488.0  145.0   29.0
5           5  mdb005      F  CIRF      B  544.0  178.0   26.0
```

## [셀 2] 열마다 결측치 개수

```python
df.isnull().sum()
```

- `df.isnull().sum()`: 빈 값이면 True(1)로 세어 열마다 더한다.

**▼ 출력값**
```
Unnamed: 0    0
id            0
tissue        0
class         0
class2        0
x             2
y             2
r             2
dtype: int64
```

## [셀 3] 결측치 비율

```python
df.isnull().sum() / len(df)
```

- 개수를 전체 행 수로 나눈다. `x`, `y`, `r`이 33%씩 비어 있다.

**▼ 출력값**
```
Unnamed: 0    0.000000
id            0.000000
tissue        0.000000
class         0.000000
class2        0.000000
x             0.333333
y             0.333333
r             0.333333
dtype: float64
```

## [셀 4] 모든 값이 빈 행만 지우기

```python
df = df.dropna(how='all')
print(df)
```

- 모든 칸이 빈 행이 없어서 그대로다.

**▼ 출력값**
```
   Unnamed: 0      id tissue class class2      x      y      r
0           0  mdb000      C  CIRC      N  535.0  475.0  192.0
1           1  mdb001      A  CIRA      N  433.0  268.0   58.0
2           2  mdb002      A  CIRA      I    NaN    NaN    NaN
3           3  mdb003      C  CIRC      B    NaN    NaN    NaN
4           4  mdb004      F  CIRF      I  488.0  145.0   29.0
5           5  mdb005      F  CIRF      B  544.0  178.0   26.0
```

## [셀 5] 빈 칸이 있는 행 지우기

```python
df1 = df.dropna()
print(df1)
```

- 2번, 3번 행이 지워진다.

**▼ 출력값**
```
   Unnamed: 0      id tissue class class2      x      y      r
0           0  mdb000      C  CIRC      N  535.0  475.0  192.0
1           1  mdb001      A  CIRA      N  433.0  268.0   58.0
4           4  mdb004      F  CIRF      I  488.0  145.0   29.0
5           5  mdb005      F  CIRF      B  544.0  178.0   26.0
```

## [셀 6] 0으로 채우기

```python
df2=df.fillna(0)
print(df2)
```

**▼ 출력값**
```
   Unnamed: 0      id tissue class class2      x      y      r
0           0  mdb000      C  CIRC      N  535.0  475.0  192.0
1           1  mdb001      A  CIRA      N  433.0  268.0   58.0
2           2  mdb002      A  CIRA      I    0.0    0.0    0.0
3           3  mdb003      C  CIRC      B    0.0    0.0    0.0
4           4  mdb004      F  CIRF      I  488.0  145.0   29.0
5           5  mdb005      F  CIRF      B  544.0  178.0   26.0
```

## [셀 7] 평균으로 채우기

```python
df['x'].fillna(df['x'].mean(), inplace=True)
print(df)
```

- `df['x'].fillna(df['x'].mean(), inplace=True)`: `x` 열의 빈 값만 평균(500.0)으로 채운다.

**▼ 출력값**
```
   Unnamed: 0      id tissue class class2      x      y      r
0           0  mdb000      C  CIRC      N  535.0  475.0  192.0
1           1  mdb001      A  CIRA      N  433.0  268.0   58.0
2           2  mdb002      A  CIRA      I  500.0    NaN    NaN
3           3  mdb003      C  CIRC      B  500.0    NaN    NaN
4           4  mdb004      F  CIRF      I  488.0  145.0   29.0
5           5  mdb005      F  CIRF      B  544.0  178.0   26.0
```

---
다음: [04-tokenize.md](04-tokenize.md)
