# 02. 가우시안 혼합 모델 (교재 11-2-2)

> 출처: 출판사 공식 예제 `chap11/python_11장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#11.2.2 Gaussian Mixture Model`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (10초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter11
if not exist 11_02_gmm.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 11_02_gmm.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter11\11_02_gmm.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter11` → `11_02_gmm.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter11` 폴더를 먼저 만든다.

## 핵심 개념

- **가우시안 혼합 모델(GMM)**: 데이터가 여러 개의 **정규 분포(가우시안)**가 섞여서 생겼다고 보고, 각 분포의 평균·공분산을 찾는다. K-평균과 달리 군집 모양이 타원일 수 있고, 각 점이 군집에 속할 **확률**을 준다.

## 준비

창 ②에서 (`chapter11` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter11
curl -L -o data.npy https://github.com/gilbutITbook/080289/raw/main/chap11/data/data.npy
cd ..
```
- 경로: `'../chap11/data/data.npy'` → `'data.npy'` — 코드에 이미 반영함(`# ★ 변경`)
- 추가 설치 없음(scikit-learn 사용).

---

## [셀 1] 데이터 불러오기

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
X_train = np.load('data.npy')  # ★ 변경 (책: '../chap11/data/data.npy')
```

- `np.load(...)`: 넘파이 배열 파일(2차원 점들)을 불러온다.

## [셀 2] GMM 학습과 등고선 그리기

```python
gmm = GaussianMixture(n_components=2)
gmm.fit(X_train)

print(gmm.means_)
print('\n')
print(gmm.covariances_)

X, Y = np.meshgrid(np.linspace(-1, 6), np.linspace(-1,6))
XX = np.array([X.ravel(), Y.ravel()]).T
Z = gmm.score_samples(XX)
Z = Z.reshape((50,50))

plt.contour(X, Y, Z)
plt.scatter(X_train[:, 0], X_train[:, 1])
plt.show()
```

- `GaussianMixture(n_components=2)`: 정규 분포 2개로 본다.
- `gmm.means_`, `gmm.covariances_`: 두 분포의 중심과 퍼진 모양.
- `np.meshgrid(...)`: -1~6 범위에 50×50 격자 점을 만든다.
- `gmm.score_samples(XX)`: 격자 점마다 로그 확률 밀도를 구한다.
- `plt.contour(...)`: 확률 밀도 등고선과 원래 점을 함께 그린다.

**▼ 출력값**
```
[[1.60629419 1.3470999 ]
 [3.0363831  3.09828041]]


[[[ 0.75275611 -0.5054196 ]
  [-0.5054196   0.74286061]]

 [[ 0.8465178   0.38644336]
  [ 0.38644336  0.73395863]]]
```

두 군집을 둘러싼 등고선 그림이 나온다.

---
다음: [03-som.md](03-som.md)
