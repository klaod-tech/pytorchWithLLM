# 03. 자기 조직화 지도 (SOM) (교재 11-2-3)

> 출처: 출판사 공식 예제 `chap11/python_11장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#11.2.3 자기조직화 지도 (Self-Organizing Map, SOM)`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (11초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter11
if not exist 11_03_som.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 11_03_som.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter11\11_03_som.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter11` → `11_03_som.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter11` 폴더를 먼저 만든다.

## 핵심 개념

- **자기 조직화 지도(SOM)**: 고차원 데이터를 2차원 격자(지도) 위에 배치한다. 비슷한 데이터는 지도에서 가까운 칸에 모인다.
- 이 절: 손글씨 숫자(8×8 = 64차원)를 16×16 지도에 배치하고, 칸마다 어떤 숫자가 모였는지 그린다.

## 준비

- 데이터: sklearn 내장 `load_digits`(내려받을 필요 없음).
- 추가 설치: `minisom`(아래 [셀 0]).

---

## [셀 0] 추가 설치 (책에 없음)

```python
%pip install "numpy<2" minisom
```

> 이 셀은 **주피터 노트북 셀에 입력한다**(Anaconda Prompt가 아님). 창 ②에서 하고 싶으면 `conda activate 가상환경이름` → `pip install "numpy<2" minisom` (앞의 `%`를 뺀다). 결과는 같다.

- `%pip install ...`: SOM 라이브러리 MiniSom을 설치한다.
- `"numpy<2"`: 다른 라이브러리가 numpy를 2.x로 올려 파이토치 1.9.0이 깨지는 것을 막는다.

실행이 끝나면 **Kernel → Restart**를 누르고, 이 셀 맨 앞에 `#`을 붙여 막은 뒤 [셀 1]부터 실행한다.

## [셀 1] 라이브러리와 데이터

```python
#!pip install minisom
import numpy as np
from sklearn.datasets import load_digits
from minisom import MiniSom  
from pylab import plot,axis,show,pcolor,colorbar,bone

digits = load_digits()
data = digits.data
labels = digits.target
```

- `from pylab import ...`: matplotlib의 그리기 함수들을 바로 쓴다.
- `digits.data`: 1797장 × 64픽셀, `digits.target`: 정답 숫자.

## [셀 2] SOM 학습과 거리 지도

```python
som = MiniSom(16,16,64,sigma=1.0,learning_rate=0.5)
som.random_weights_init(data)
print("SOM 초기화.")
som.train_random(data,10000) 
print("\n. SOM 진행 종료")

bone()
pcolor(som.distance_map().T) 
colorbar()
```

- `MiniSom(16, 16, 64, sigma=1.0, learning_rate=0.5)`: 16×16 지도, 입력 64차원.
- `random_weights_init(data)`: 지도 칸의 가중치를 데이터에서 무작위로 골라 시작한다.
- `train_random(data, 10000)`: 무작위로 뽑은 데이터로 1만 번 학습한다.
- `som.distance_map()`: 이웃 칸과의 거리. 밝을수록 경계(멀리 떨어짐)다.

**▼ 출력값**
```
SOM 초기화.

. SOM 진행 종료
```

흑백 거리 지도와 색 막대가 나온다.

## [셀 3] 칸마다 숫자 표시

```python
labels[labels == '0'] = 0
labels[labels == '1'] = 1
labels[labels == '2'] = 2
labels[labels == '3'] = 3
labels[labels == '4'] = 4
labels[labels == '5'] = 5
labels[labels == '6'] = 6
labels[labels == '7'] = 7
labels[labels == '8'] = 8
labels[labels == '9'] = 9

markers = ['o', 'v', '1', '3', '8', 's', 'p', 'x', 'D', '*']
colors = ["r", "g", "b", "y", "c", (0,0.1,0.8), (1,0.5,0), (1,1,0.3), "m", (0.4,0.6,0)]
for cnt,xx in enumerate(data):
   w = som.winner(xx) 
   plot(w[0]+.5,w[1]+.5,markers[labels[cnt]],    
   markerfacecolor='None', markeredgecolor=colors[labels[cnt]], 
   markersize=12, markeredgewidth=2)
show()
```

- `labels[labels == '0'] = 0` 등: 문자를 숫자로 바꾸려는 줄인데, 레이블이 이미 숫자라 아무 일도 하지 않는다(경고만 난다).
- `som.winner(xx)`: 데이터가 배정된 지도 칸 좌표.
- 숫자마다 다른 모양·색 표시를 칸에 그린다. 같은 숫자끼리 모여 있으면 잘 학습된 것이다.

16×16 지도 위에 숫자별 표시가 모여 있는 그림이 나온다.

---
다음: [README.md](README.md)
