# 딥러닝 파이토치 교과서 실습 환경 세팅 (1~7장)

『딥러닝 파이토치 교과서』(길벗) 1~7장 실습 환경을 세팅하는 순서입니다.
**공통 설치**를 먼저 하고, 공부할 장에 필요한 것만 **장별 설치**에서 골라 설치합니다.

> 📌 문서 안의 `가상환경이름`은 **직접 정할 이름을 넣는 자리**입니다. 실제로 입력할 때는 모두 같은 이름으로 바꿔서 입력합니다.
> 이름은 영어·숫자·밑줄(`_`)로 정하는 것이 안전합니다. 예: `torch_book`, `pytorch_study`

| 항목 | 내용 |
|---|---|
| 가상환경 이름 | `가상환경이름` (직접 정함) |
| 파이썬 | 3.9.0 |
| 파이토치 | 1.9.0 (CPU) |
| 터미널 | Anaconda Prompt |
| 실행 도구 | Jupyter Notebook |
| 작업 폴더 | `C:\Users\사용자이름\pytorch_study` (임의) |

---

## 0. 시작 전 규칙

| 규칙 | 이유 |
|---|---|
| 모든 명령어는 **Anaconda Prompt**에서 실행 | 일반 PowerShell(`PS C:\...`)은 `conda`를 인식하지 못함 |
| 명령어 실행 전 앞부분이 `(가상환경이름)`인지 확인 | 다른 환경(`base`)에 설치되는 것을 방지 |
| pip 설치 명령어에는 항상 `"numpy<2"`를 함께 적기 | 파이토치 1.9.0은 numpy 2.x와 호환되지 않음 |
| 설치 후 주피터에서 **Kernel → Restart** | 열려 있는 노트북은 새 라이브러리를 바로 인식하지 못함 |
| 주피터 실행 창은 닫지 않기 | 닫으면 주피터가 종료됨. 추가 설치는 새 Anaconda Prompt에서 |

---

## 1. 공통 설치 (반드시 먼저)

2장의 실습 환경 설정 내용이며, 1~7장 모두 이 단계가 필요합니다.

| 순서 | 할 일 | 명령어 | 환경 |
|---|---|---|---|
| 1-1 | 가상환경 생성 (중간에 `y` 입력) | `conda create -n 가상환경이름 python=3.9.0` | base |
| 1-2 | 가상환경 활성화 | `conda activate 가상환경이름` | base → 가상환경이름 |
| 1-3 | 파이토치 설치 | `conda install pytorch==1.9.0 torchvision==0.10.0 torchaudio==0.9.0 -c pytorch` | 가상환경이름 |
| 1-4 | 기본 라이브러리 설치 | `pip install "numpy<2" pandas matplotlib seaborn scikit-learn jupyter notebook ipykernel` | 가상환경이름 |
| 1-5 | Pillow 재설치 (DLL 오류 방지) | `pip install --force-reinstall --no-deps pillow` | 가상환경이름 |
| 1-6 | 주피터 커널 등록 | `python -m ipykernel install --user --name 가상환경이름 --display-name "가상환경이름"` | 가상환경이름 |

| 라이브러리 | 용도 |
|---|---|
| pytorch, torchvision, torchaudio | 파이토치 본체, 이미지 데이터셋·모델, 음성 |
| numpy (2 미만), pandas | 수치 계산, 데이터 불러오기 |
| matplotlib, seaborn | 그래프 |
| scikit-learn | 머신 러닝 알고리즘, 데이터 분할·평가 |
| jupyter notebook, ipykernel | 노트북 실행, 커널 등록 |

---

## 2. 장별 설치

공통 설치를 마친 뒤, 공부할 장의 명령어만 실행합니다. 추가 설치가 "없음"인 장은 공통 설치만으로 충분합니다.

| 장 | 주요 내용 | 추가 설치 | 명령어 |
|---|---|---|---|
| **1장** | 머신 러닝과 딥러닝 개념 | 없음 (이론) | - |
| **2장** | 실습 환경 설정, 파이토치 기초 | 없음 (공통 설치가 2장 내용) | - |
| **3장** | KNN, SVM, 결정 트리, 회귀, 군집화, PCA | 없음 (scikit-learn 사용) | - |
| **4장** | 딥러닝 구조와 알고리즘 | 없음 (이론 중심) | - |
| **5장** | 합성곱 신경망, 전이 학습, 특성 맵 시각화 | tqdm, opencv-python | `pip install "numpy<2" tqdm "opencv-python<4.12"` |
| **6장** | LeNet, AlexNet, VGG, ResNet 등 | tqdm, opencv-python (5장과 같음) | `pip install "numpy<2" tqdm "opencv-python<4.12"` |
| **7장** | AR·ARIMA, RNN, LSTM, GRU | statsmodels, tqdm | `pip install "numpy<2" statsmodels tqdm` |

| 라이브러리 | 용도 | 비고 |
|---|---|---|
| tqdm | 학습 진행률 표시 | |
| opencv-python | 이미지 불러오기·처리 | 4.12부터 numpy 2 이상을 요구하므로 4.12 미만으로 제한 |
| statsmodels | AR·MA·ARIMA 시계열 모델 | |

> 5~7장을 모두 할 예정이면 한 번에 설치해도 됩니다.
> `pip install "numpy<2" tqdm "opencv-python<4.12" statsmodels`

> 책 본문에 위 표에 없는 라이브러리가 나오면 `pip install "numpy<2" 라이브러리이름`으로 설치합니다.

---

## 3. 설치 확인

| 순서 | 할 일 |
|---|---|
| 3-1 | `conda activate 가상환경이름` → `jupyter notebook` |
| 3-2 | 작업 폴더로 이동 → **New → 가상환경이름** 으로 노트북 생성 |
| 3-3 | 아래 코드 실행 |

공통 설치 확인:

```python
import torch, torchvision, numpy, pandas, matplotlib, seaborn, sklearn
print(torch.__version__, torchvision.__version__, numpy.__version__)
# 1.9.0 0.10.0 1.x.x 가 나오면 정상
```

장별 설치 확인 (설치한 것만):

```python
import tqdm, cv2        # 5·6장
import statsmodels      # 7장
```

---

## 4. 실습할 때마다

| 순서 | 할 일 |
|---|---|
| 1 | Anaconda Prompt 실행 → `conda activate 가상환경이름` → `jupyter notebook` |
| 2 | 작업 폴더에서 노트북 열기 (커널이 **가상환경이름**인지 확인) |
| 3 | 데이터 파일(csv 등)은 노트북과 같은 폴더에 두고 `pd.read_csv('파일이름.csv')` |

---

## 5. 문제 해결

| 증상 | 해결 |
|---|---|
| `'conda'은(는) ... 인식되지 않습니다` | 일반 PowerShell임. 시작 메뉴에서 **Anaconda Prompt** 실행 |
| `DLL load failed while importing _imaging` | `pip install --force-reinstall --no-deps pillow` 후 Kernel → Restart |
| numpy 관련 오류 (`compiled using NumPy 1.x` 등) | `pip install "numpy<2"` 후 Kernel → Restart |
| 노트북에서 `ModuleNotFoundError` | 커널이 가상환경이름인지 확인, 해당 장의 설치 명령어 실행 후 Kernel → Restart |
| `%%matplotlib inline` 오류 | `%`를 하나만 써서 `%matplotlib inline` |

---

## 6. 자주 쓰는 명령어

| 상황 | 명령어 |
|---|---|
| 환경 목록 보기 (`*` = 현재 환경) | `conda env list` |
| 설치된 버전 확인 | `pip show 라이브러리이름` |
| 등록된 주피터 커널 목록 | `jupyter kernelspec list` |
| 환경 삭제 (처음부터 다시 할 때) | `conda env remove -n 가상환경이름` |
