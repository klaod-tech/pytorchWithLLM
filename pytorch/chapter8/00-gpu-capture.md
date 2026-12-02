# 00. GPU 환경 세팅과 캡처 (교재 8-2-2)

> 교재 8-2-2 "GPU를 이용한 성능 최적화". 교수님 안내: **CUDA 실습은 하지 않고, 미리 세팅해 두고 캡처만** 한다.
> 실습용 가상환경(CPU 전용)과 섞이면 오류가 나므로 **GPU 전용 가상환경을 따로** 만든다(이름 예: `torch_gpu`).
> 이 PC: **NVIDIA GeForce GTX 1050**, 드라이버 설치되어 있음.

## 핵심 개념
- 책은 CUDA Toolkit과 cuDNN을 직접 설치하지만, conda로 파이토치를 설치하면 **CUDA 실행 파일(cudatoolkit)이 함께 설치**되어 따로 설치할 필요가 없다. 그래픽 드라이버만 있으면 된다.
- `nvidia-smi`: 그래픽 카드 이름, 드라이버 버전, 지원 CUDA 버전, 메모리 사용량을 보여 주는 명령이다.
- `torch.cuda.is_available()`: 파이토치가 GPU를 쓸 수 있으면 `True`.

---

## 1. GPU 확인 (Anaconda Prompt)
```
nvidia-smi
```
- 표 위쪽에 `Driver Version`, `CUDA Version`, 아래에 `GeForce GTX 1050`과 메모리 사용량이 나온다. **이 화면을 캡처한다**(캡처 1).
- `'nvidia-smi'은(는) ... 아닙니다`가 나오면 그래픽 드라이버가 없는 것이다(이 PC는 설치되어 있다).

## 2. GPU 전용 가상환경 만들기 (처음 한 번, 몇 분)

> **이 PC에는 이미 만들어 두었다(2026-12-02).** 이 절은 건너뛰고 `conda activate torch_gpu`만 한다. PC가 초기화되어 `conda env list`에 `torch_gpu`가 없을 때만 아래 명령으로 다시 만든다.
```
conda create -n torch_gpu python=3.9.0 -y
conda activate torch_gpu
conda install pytorch==1.9.0 torchvision==0.10.0 torchaudio==0.9.0 cudatoolkit=10.2 -c pytorch -y
pip install "numpy<2"
```
- `cudatoolkit=10.2`: 파이토치 1.9.0과 짝이 맞는 CUDA 실행 파일을 함께 받는다(약 1GB 가까이 받으므로 시간이 걸린다).
- `pip install "numpy<2"`: conda가 numpy 2.x를 같이 설치하므로 1.x로 되돌린다.
- 실습용 환경(`가상환경이름`)과는 **다른 이름**으로 만든다.

## 3. 파이토치에서 GPU 확인 (캡처)
같은 창(`(torch_gpu)` 상태)에서:
```
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0)); x=torch.rand(3,3).to('cuda'); print(x.device)"
```
결과(예):
```
1.9.0 10.2 True
NVIDIA GeForce GTX 1050
cuda:0
```
- `True`와 `GeForce GTX 1050`, `cuda:0`이 나오면 GPU를 쓸 수 있는 것이다. **이 화면을 캡처한다**(캡처 2).
- 주피터에서 보여 줘야 하면: `python -m ipykernel install --user --name torch_gpu --display-name "torch_gpu"` → 주피터 **New → torch_gpu** → 같은 코드를 셀에 나눠 실행해 캡처한다.

## 4. 커밋 (선택)
캡처 이미지를 깃허브에 올려야 하면, 이미지를 작업폴더에 저장한 뒤 창 ②에서:
```
git add .
git commit -m "8장 8-2-2 GPU 환경 확인"
git push
```
- `.gitignore`에 `*.jpg`가 있으므로 캡처는 **png**로 저장한다(Win+Shift+S로 찍으면 기본 png).

## 정리 (시험 끝나고 지우려면)
```
conda deactivate
conda env remove -n torch_gpu
jupyter kernelspec uninstall torch_gpu -y
```

---
다음: [01-batch-norm.md](01-batch-norm.md)
