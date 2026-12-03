# 02. 데이터 준비 (교재 2-2-2)

> ⚠️ 이 절의 코드는 공식 예제 노트북에 없고 책 본문에만 있다.
> 아래 코드는 책 페이지의 **설명을 바탕으로 같은 동작을 하도록 쓴 코드**이다. 변수 이름 같은 세부 내용은 **책과 대조 필요**하다.
> 이 절은 책에서 여러 페이지에 걸쳐 있어, CSV 외에 다른 데이터 준비 코드(예: 커스텀 데이터셋)가 더 있는지도 **확인 필요**하다.
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (8초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter02
if not exist 02_02_data.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 02_02_data.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter02\02_02_data.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter02` → `02_02_data.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter02` 폴더를 먼저 만든다.

## 핵심 개념

- CSV 같은 파일을 판다스로 읽고, 필요한 열을 **텐서로 바꿔야** 모델에 넣을 수 있다.
- 모델 입력은 보통 `float32`이고 모양은 (샘플 수, 특성 수)로 맞춘다.

## 준비

창 ②에서 (`chapter02` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter02
curl -L -o class2.csv https://github.com/gilbutITbook/080289/raw/main/chap09/data/class2.csv
cd ..
```
- `class2.csv`는 2장 폴더가 아니라 **9장 폴더**에 있다.
- **경로**: [셀 1]의 `'../class2.csv'` → `'class2.csv'` — 코드에 이미 반영함(`# ★ 변경`)
- 추가 설치 없음

## [셀 1] CSV를 읽어 텐서로 변환

```python
import pandas as pd
import torch

data = pd.read_csv('class2.csv')  # ★ 변경 (책: '../class2.csv')

x = torch.from_numpy(data['x'].values).unsqueeze(dim=1).float()
y = torch.from_numpy(data['y'].values).unsqueeze(dim=1).float()
```

- `pd.read_csv('../class2.csv')`: CSV 파일을 데이터프레임으로 읽는다. `../`는 노트북보다 한 단계 위 폴더라는 뜻이다.
- `data['x'].values`: x 열을 넘파이 배열로 꺼낸다.
- `torch.from_numpy(...)`: 넘파이 배열을 텐서로 바꾼다.
- `.unsqueeze(dim=1)`: 모양을 (N,)에서 (N, 1)로 바꾼다. 모델 입력 형식에 맞추는 작업이다.
- `.float()`: 자료형을 float32로 바꾼다.

---
다음: [03-model.md](03-model.md)
