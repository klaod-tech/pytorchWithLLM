# 00. GPU 환경 확인 (교재 8-2-2)

> 교재 8-2-2 "GPU를 이용한 성능 최적화". 교수님 안내: **CUDA 실습은 하지 않고, 미리 세팅해 둔 환경을 확인만** 한다.
> GPU용 가상환경 `torch_gpu`는 **이 PC에 미리 만들어 두었다(2026-12-02).** 실습용 환경(`가상환경이름`, CPU 전용)과는 다른 환경이다.
> 이 PC: **NVIDIA GeForce GTX 1050**, 드라이버 설치되어 있음.
> **노트북은 만들지 않는다.** 모두 **창 ②(Anaconda Prompt)** 에서 한다.

## 핵심 개념
- 책은 CUDA Toolkit과 cuDNN을 직접 설치하지만, conda로 파이토치를 설치하면 **CUDA 실행 파일(cudatoolkit)이 함께 설치**되어 따로 설치할 필요가 없다. 그래픽 드라이버만 있으면 된다.
- `nvidia-smi`: 그래픽 카드 이름, 드라이버 버전, 지원 CUDA 버전, 메모리 사용량을 보여 주는 명령이다.
- `torch.cuda.is_available()`: 파이토치가 GPU를 쓸 수 있으면 `True`.

---

## 1. 가상환경 목록 확인 (창 ②)
```
conda env list
```
- 목록에 `torch_gpu`가 있으면 2절로 간다.
- 없으면(PC 초기화 등) 맨 아래 **(참고) 다시 만들기**를 먼저 한다.

**▼ 출력값** (예)
```
# conda environments:
#
base                     C:\ProgramData\anaconda3
가상환경이름          *  C:\Users\301B-00\.conda\envs\가상환경이름
torch_gpu                C:\Users\301B-00\.conda\envs\torch_gpu
```
- `*`는 지금 켜져 있는 환경이다.

## 2. 그래픽 카드 확인 (창 ②)
```
nvidia-smi
```
- 표 위쪽에 `Driver Version`, `CUDA Version`, 아래에 `GeForce GTX 1050`과 메모리 사용량이 나온다.
- 어느 가상환경 상태에서 쳐도 결과는 같다.

## 3. GPU 환경으로 바꿔서 파이토치 확인 (창 ②)
```
conda activate torch_gpu
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0)); x=torch.rand(3,3).to('cuda'); print(x.device)"
```
- `conda activate torch_gpu`: 창 ②의 가상환경을 GPU용으로 바꾼다. 프롬프트 맨 앞이 `(가상환경이름)` → **`(torch_gpu)`** 로 바뀐다. "torch_gpu 상태"가 이것이다.
- 둘째 줄: 파이토치 버전, CUDA 버전, GPU 사용 가능 여부, 그래픽 카드 이름, 텐서를 GPU로 옮긴 결과를 출력한다.

**▼ 출력값**
```
1.9.0 10.2 True
NVIDIA GeForce GTX 1050
cuda:0
```
- `True`, `GeForce GTX 1050`, `cuda:0`이 나오면 GPU를 쓸 수 있는 것이다.

## 4. 원래 환경으로 돌아오기 (창 ②, 꼭 한다)
```
conda activate 가상환경이름
```
- 프롬프트 맨 앞이 다시 `(가상환경이름)`이 되면 된다. 창 ②는 이어서 curl·git에 쓰므로 GPU 환경에 남겨 두지 않는다.
- 브라우저의 주피터(창 ①)는 영향을 받지 않는다. 8-1부터는 평소처럼 하면 된다.

---

### (참고) `torch_gpu`가 없을 때만: 다시 만들기
`conda env list`에 `torch_gpu`가 없을 때만(PC 초기화 등) 창 ②에서 실행한다. 1GB 가까이 받아서 몇 분 걸린다.
```
conda create -n torch_gpu python=3.9.0 -y
conda activate torch_gpu
conda install pytorch==1.9.0 torchvision==0.10.0 torchaudio==0.9.0 cudatoolkit=10.2 -c pytorch -y
pip install "numpy<2"
```

---
다음: [01-batch-norm.md](01-batch-norm.md)
