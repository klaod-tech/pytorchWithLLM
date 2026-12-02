# 01. 가상환경과 공통 라이브러리 설치 (처음 한 번만)

> 교재 2-3. 새 conda 가상환경에 파이토치 1.9.0(CPU)과 공통 라이브러리를 설치하고, 주피터 커널로 등록한다.
> **창 ①** 하나로 진행한다. 시작 메뉴 → **Anaconda Prompt**를 연다.

## 핵심 개념
- **가상환경**: 프로젝트마다 파이썬과 라이브러리 버전을 따로 두는 공간이다. 예전 `torch_book`은 건드리지 않고 새로 만든다.
- **커널 등록**: 주피터 **New** 메뉴에 이 가상환경이 보이게 하는 작업이다.
- **이 단계는 주피터 안에서 할 수 없다.** 여기서 주피터를 설치하고 커널을 등록해야 주피터를 쓸 수 있다. 장별 추가 설치(tqdm, opencv 등)는 나중에 각 장 문서의 `[셀 0]`에서 주피터로 한다.

---

## 1. 가상환경 만들기
```
conda create -n 가상환경이름 python=3.9.0
```
- 중간에 `Proceed ([y]/n)?`가 나오면 `y`를 입력한다.
- Terms of Service(약관) 동의를 요구하는 메시지가 나오면, 메시지에 나온 `conda tos accept ...` 명령을 실행하고 다시 한다.

## 2. 가상환경 켜기
```
conda activate 가상환경이름
```
- 프롬프트 앞부분이 `(base)`에서 `(가상환경이름)`으로 바뀌면 된다. 이후 설치는 모두 이 상태에서 한다.

## 3. 파이토치 설치 (CPU용)
```
pip install "numpy<2" torch==1.9.0+cpu torchvision==0.10.0+cpu torchaudio==0.9.0 -f https://download.pytorch.org/whl/torch_stable.html
```
- 몇 분 걸린다(약 200MB).
- `+cpu`: **CPU 전용** 파이토치를 설치한다. 파이토치 공식 사이트의 CPU 휠이다.
- `-f ...torch_stable.html`: 파이토치 공식 저장소에서 위 버전을 찾게 한다.
- torchvision은 이미지 데이터셋·모델, torchaudio는 음성용이다.
- 확인: `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` → `1.9.0+cpu False`
- **conda로 설치하지 않는 이유**: `conda install pytorch==1.9.0 ... cpuonly -c pytorch`는 이 PC(GTX 1050 GPU 있음)에서 `cpuonly`를 넣어도 **GPU용**이 설치됐다. 그러면 책 코드가 GPU를 골라 "cpu와 cuda:0이 섞였다"는 오류가 난다(2장 2-4 등). 이 문서는 모두 CPU 기준이다. GPU는 8장 [00-gpu-capture.md](../chapter8/00-gpu-capture.md)처럼 **따로 만든 환경**에서만 쓴다.

## 4. 공통 라이브러리 설치
```
pip install "numpy<2" pandas matplotlib seaborn scikit-learn jupyter notebook ipykernel
pip install --force-reinstall --no-deps pillow
```
- `"numpy<2"`: 파이토치 1.9.0은 numpy 2.x와 맞지 않아서 2 미만으로 묶는다.
- pandas(표 데이터), matplotlib·seaborn(그래프), scikit-learn(3장 머신 러닝), jupyter·notebook(노트북), ipykernel(커널 등록)이다.
- 두 번째 줄: 이미지 라이브러리 Pillow를 다시 설치해서 `DLL load failed while importing _imaging` 오류를 예방한다.

## 5. 주피터 커널 등록
```
python -m ipykernel install --user --name 가상환경이름 --display-name "가상환경이름"
```
- 주피터 **New** 메뉴에 `가상환경이름`이 생긴다.
- 등록됐는지 보려면 `jupyter kernelspec list`.

---
다음: [02-git.md](02-git.md)
