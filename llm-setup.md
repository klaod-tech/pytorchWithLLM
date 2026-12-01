# 밑바닥부터 만들면서 배우는 LLM 실습 환경 세팅

『밑바닥부터 만들면서 배우는 LLM』(길벗) 실습 환경을 **장별로** 세팅하는 순서입니다.
공부할 장까지만 차례로 설치합니다. (예: 4장까지 할 거면 공통 → 2장 → 3장 → 4장)

> 📌 `가상환경이름`은 직접 정한 가상환경 이름으로 문서 안의 것을 **모두** 바꿔서 입력합니다. (예: `가상환경이름`)
> 📌 `폴더명`은 예제 코드를 둘 작업 폴더의 전체 경로로 문서 안의 것을 **모두** 바꿔서 입력합니다. (예: `C:\study\llm`)
> 📌 경로나 이름에 띄어쓰기는 넣지 않습니다.

| 항목 | 내용 |
|---|---|
| 가상환경 이름 | `가상환경이름` (임의) |
| 파이썬 | 3.12 |
| 파이토치 | 최신 2.x (CPU) |
| 터미널 | Anaconda Prompt |
| 실행 도구 | Jupyter Notebook |
| 작업 폴더 | `폴더명` |

### 장별 설치 요약

| 장 | 내용 | 추가 라이브러리 | 추가 내려받기 |
|---|---|---|---|
| 1장 | LLM 이해하기 | 없음 (코드 없음) | 없음 |
| 공통 | 2장 이상 할 때 필수 | torch, tiktoken, requests, notebook, ipykernel | 예제 코드, tiktoken 어휘 파일 |
| 2장 | 텍스트 데이터 다루기 | 없음 | 없음 (`the-verdict.txt` 예제 코드에 포함) |
| 3장 | 어텐션 메커니즘 | 없음 | 없음 |
| 4장 | GPT 모델 구현 | matplotlib | 없음 |
| 5장 | 사전 훈련 | tensorflow, tqdm | GPT-2 124M 가중치 (약 500MB) |
| 6장 | 분류 미세 튜닝 | pandas | 스팸 데이터셋 |
| 7장 | 지시 미세 튜닝 | psutil | GPT-2 355M 가중치 (약 1.4GB), Ollama + llama3 (약 4.7GB) |

---

## 0. 시작 전 규칙

| 규칙 | 이유 |
|---|---|
| 모든 명령어는 **Anaconda Prompt**에서 실행 | 일반 PowerShell(`PS C:\...`)은 `conda`를 인식하지 못함 |
| 명령어 실행 전 앞부분이 `(가상환경이름)`인지 확인 | 다른 환경(`base`, `torch_book`)에 설치되는 것을 방지 |
| conda는 환경 생성에만 쓰고, 라이브러리는 **모두 pip**로 설치 | conda·pip 혼용으로 생기는 Pillow DLL 오류 방지. 파이토치 2.6부터는 conda 채널 배포가 중단됨 |
| 기존 `torch_book` 환경은 건드리지 않기 | 파이썬 3.9·파이토치 1.9는 이 책의 요구 버전(파이썬 3.10 이상, 파이토치 2.2.2 이상)보다 낮음 |
| 장 순서대로 설치 | 각 장은 **앞 장까지 설치를 마친 상태**를 전제로 함 (예: 6장은 5장의 tensorflow와 가중치를 사용) |
| 주피터 실행 창은 닫지 않기 | 닫으면 주피터가 종료됨 |

---

## 1장 — 설치 없음

1장은 코드가 없으므로 설치할 것이 없습니다. 2장부터 실습할 때 아래 **공통**부터 진행합니다.

---

## 공통 — 2장 이상 할 때 필수

### 공통-1. 예제 코드 내려받기

| 순서 | 할 일 | 명령어 | 환경 |
|---|---|---|---|
| 1 | 작업 폴더 만들기 | `mkdir 폴더명` | base |
| 2 | 작업 폴더로 이동 | `cd /d 폴더명` | base |
| 3 | 예제 코드 ZIP 내려받기 | `curl -L -o llm.zip https://github.com/rickiepark/llm-from-scratch/archive/refs/heads/main.zip` | base |
| 4 | 작업 폴더에 바로 압축 풀기 | `tar -xf llm.zip --strip-components=1` | base |
| 5 | ZIP 삭제 | `del llm.zip` | base |
| 6 | 확인 (`ch02` ~ `ch07` 폴더가 보이면 정상) | `dir` | base |

> git이 설치되어 있다면 1 ~ 5 대신 `git clone --depth 1 https://github.com/rickiepark/llm-from-scratch.git 폴더명` 한 줄로 대신합니다.
> 브라우저로 받으려면 https://github.com/rickiepark/llm-from-scratch → **Code → Download ZIP** → 압축을 풀고, 안의 `llm-from-scratch-main` 폴더 내용을 `폴더명`으로 옮깁니다.

### 공통-2. 가상환경 만들기

| 순서 | 할 일 | 명령어 | 환경 |
|---|---|---|---|
| 7 | 가상환경 생성 | `conda create -n 가상환경이름 python=3.12 -y` | base |
| 8 | 가상환경 활성화 | `conda activate 가상환경이름` | base → 가상환경이름 |
| 9 | 생성 확인 (`*` 표시가 현재 환경) | `conda env list` | 가상환경이름 |
| 10 | pip 업그레이드 | `python -m pip install --upgrade pip` | 가상환경이름 |

### 공통-3. 기본 라이브러리 설치

```
pip install torch tiktoken requests notebook ipykernel
```

| 라이브러리 | 버전 | 쓰이는 곳 |
|---|---|---|
| torch | 자동 (최신) | 전체 |
| tiktoken | 자동 | 2~7장 GPT-2 토크나이저 |
| requests | 자동 | 데이터·가중치 내려받기 |
| notebook, ipykernel | 자동 | 노트북 실행 |

### 공통-4. 마무리

| 순서 | 할 일 | 명령어 | 환경 |
|---|---|---|---|
| 11 | 주피터 커널 등록 | `python -m ipykernel install --user --name 가상환경이름 --display-name "가상환경이름"` | 가상환경이름 |
| 12 | tiktoken 저장 폴더 고정 | `conda env config vars set TIKTOKEN_CACHE_DIR=폴더명\tiktoken_cache` | 가상환경이름 |
| 13 | 12번 적용 (재활성화) | `conda deactivate` → `conda activate 가상환경이름` | 가상환경이름 |
| 14 | tiktoken 어휘 파일 내려받기 | `python -c "import tiktoken; tiktoken.get_encoding('gpt2'); print('OK')"` | 가상환경이름 |
| 15 | 충돌 검사 | `pip check` | 가상환경이름 |

---

## 2장 — 텍스트 데이터 다루기

공통만 마치면 바로 실습할 수 있습니다. 추가 설치 없음.

---

## 3장 — 어텐션 메커니즘 구현하기

추가 설치 없음.

---

## 4장 — 밑바닥부터 GPT 모델 구현하기

| 순서 | 할 일 | 명령어 | 환경 |
|---|---|---|---|
| 4-1 | 그래프 라이브러리 설치 | `pip install "matplotlib>=3.7.1"` | 가상환경이름 |

---

## 5장 — 레이블이 없는 데이터를 활용한 사전 훈련

| 순서 | 할 일 | 명령어 | 환경 |
|---|---|---|---|
| 5-1 | 라이브러리 설치 (몇 분 걸림) | `pip install tensorflow "tqdm>=4.66.1"` | 가상환경이름 |
| 5-2 | 5장 폴더로 이동 | `cd /d 폴더명\ch05\01_main-chapter-code` | 가상환경이름 |
| 5-3 | 소설 파일 복사 | `copy ..\..\ch02\01_main-chapter-code\the-verdict.txt .` | 가상환경이름 |
| 5-4 | GPT-2 124M 가중치 내려받기 | `python -c "from gpt_download import download_and_load_gpt2; download_and_load_gpt2(model_size='124M', models_dir='gpt2')"` | 가상환경이름 |

| 라이브러리 | 버전 | 쓰이는 곳 |
|---|---|---|
| tensorflow | 자동 | GPT-2 가중치 파일 읽기 (훈련에는 쓰지 않음) |
| tqdm | 4.66.1 이상 | 진행률 표시 |

---

## 6장 — 분류를 위해 미세 튜닝하기

| 순서 | 할 일 | 명령어 | 환경 |
|---|---|---|---|
| 6-1 | 라이브러리 설치 | `pip install "pandas>=2.2.1,<3"` | 가상환경이름 |
| 6-2 | 5장 폴더로 이동 | `cd /d 폴더명\ch05\01_main-chapter-code` | 가상환경이름 |
| 6-3 | 124M 가중치를 6장 폴더로 복사 | `xcopy /E /I gpt2 ..\..\ch06\01_main-chapter-code\gpt2` | 가상환경이름 |
| 6-4 | 6장 폴더로 이동 | `cd /d 폴더명\ch06\01_main-chapter-code` | 가상환경이름 |
| 6-5 | 스팸 데이터셋 내려받기 | `python -c "from pathlib import Path; from gpt_class_finetune import download_and_unzip_spam_data as d; d('https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip', 'sms_spam_collection.zip', 'sms_spam_collection', Path('sms_spam_collection') / 'SMSSpamCollection.tsv')"` | 가상환경이름 |

| 라이브러리 | 버전 | 쓰이는 곳 |
|---|---|---|
| pandas | 2.2.1 이상 3 미만 | 스팸 데이터셋 다루기 (3.x는 큰 변경이 있어 제외) |

---

## 7장 — 지시를 따르도록 미세 튜닝하기

| 순서 | 할 일 | 명령어 | 환경 |
|---|---|---|---|
| 7-1 | 라이브러리 설치 | `pip install psutil` | 가상환경이름 |
| 7-2 | 7장 폴더로 이동 | `cd /d 폴더명\ch07\01_main-chapter-code` | 가상환경이름 |
| 7-3 | GPT-2 355M 가중치 내려받기 | `python -c "from gpt_download import download_and_load_gpt2; download_and_load_gpt2(model_size='355M', models_dir='gpt2')"` | 가상환경이름 |
| 7-4 | 작업 폴더로 이동 | `cd /d 폴더명` | 가상환경이름 |
| 7-5 | Ollama 설치 파일 내려받기 | `curl -L -o OllamaSetup.exe https://ollama.com/download/OllamaSetup.exe` | 가상환경이름 |
| 7-6 | Ollama 설치 실행 | `OllamaSetup.exe` | 가상환경이름 |
| 7-7 | **Anaconda Prompt를 새로 열고** 설치 확인 | `ollama --version` | 아무 환경 |
| 7-8 | 채점용 모델 내려받기 | `ollama pull llama3` | 아무 환경 |

| 라이브러리 / 프로그램 | 쓰이는 곳 |
|---|---|
| psutil | Ollama 실행 여부 확인 |
| Ollama + llama3 | 7장 마지막 절, 미세 튜닝한 모델의 답변 채점 |

> `instruction-data.json`은 예제 코드에 이미 들어 있습니다.

---

## 설치 확인

| 순서 | 할 일 | 명령어 |
|---|---|---|
| 1 | 환경 활성화 | `conda activate 가상환경이름` |
| 2 | 예제 폴더로 이동 | `cd /d 폴더명` |
| 3 | 주피터 실행 | `jupyter notebook` |
| 4 | **New → 가상환경이름** 으로 노트북 생성 후 아래 코드 실행 | |

설치한 장까지의 라이브러리는 버전이, 아직 설치하지 않은 장의 라이브러리는 `미설치`가 나오면 정상입니다.

```python
from importlib.metadata import version

for 장, pkg in [("공통", "torch"), ("공통", "tiktoken"), ("4장", "matplotlib"),
                ("5장", "tensorflow"), ("5장", "tqdm"), ("6장", "pandas"), ("7장", "psutil")]:
    try:
        print(f"{장:4} {pkg:11}", version(pkg))
    except Exception:
        print(f"{장:4} {pkg:11} 미설치")

import tiktoken
print(tiktoken.get_encoding("gpt2").encode("Hello, do you like tea?"))
# [15496, 11, 466, 345, 588, 8887, 30]
```

---

## 실습할 때마다

| 순서 | 할 일 |
|---|---|
| 1 | Anaconda Prompt 실행 → `conda activate 가상환경이름` → `cd /d 폴더명` → `jupyter notebook` |
| 2 | 공부할 장의 `01_main-chapter-code` 폴더로 이동 → **New → 가상환경이름** 으로 노트북 생성 (예: `my_ch03.ipynb`) |
| 3 | 노트북은 반드시 각 장의 `01_main-chapter-code` 폴더 안에 만들기 (3장부터 같은 폴더의 `previous_chapters.py`, `gpt_download.py`, 가중치 폴더를 불러옴) |
| 4 | 7장 평가 실습 때는 Ollama 앱을 먼저 실행 |

---

## 문제 해결

| 증상 | 해결 |
|---|---|
| `'conda'은(는) ... 인식되지 않습니다` | 일반 PowerShell임. 시작 메뉴에서 **Anaconda Prompt** 실행 |
| `'jupyter'은(는) ... 인식되지 않습니다` | `conda activate 가상환경이름` 후 다시 실행 |
| `ModuleNotFoundError: No module named 'matplotlib'` 등 | 그 라이브러리가 필요한 장의 설치를 건너뛴 것. 요약 표에서 해당 장 설치 진행 |
| 노트북에서 `ModuleNotFoundError: No module named 'tiktoken'` 등 | 커널이 가상환경이름인지 확인 (Kernel → Change Kernel → 가상환경이름) |
| `compiled using NumPy 1.x cannot be run in NumPy 2` | torch_book 커널로 실행한 것. 커널을 가상환경이름으로 변경 |
| `No module named 'previous_chapters'` / `'gpt_download'` | 노트북을 해당 장의 `01_main-chapter-code` 폴더로 옮기기 |
| 6-3에서 `gpt2` 폴더를 찾을 수 없음 | 5장 설치(5-4)를 먼저 진행 |
| `DLL load failed while importing _imaging` | `pip install --force-reinstall --no-deps pillow` 후 Kernel → Restart |
| torch import 시 `OSError: [WinError 126]` | Microsoft Visual C++ 재배포 가능 패키지(x64) 최신 버전 설치 |
| `tiktoken.get_encoding`에서 `ConnectionError` | 인터넷 연결 후 공통-4의 14번 다시 실행 |
| `RuntimeError: Ollama not running` | Ollama 앱 실행 또는 별도 Anaconda Prompt에서 `ollama serve` |
| TensorFlow import 시 `oneDNN ...` 메시지 여러 줄 | 안내 메시지라 무시 |
| 훈련 중 메모리 부족으로 종료 | 다른 프로그램 닫기, 코드의 `batch_size` 줄이기 |
| 새로 설치했는데 노트북이 인식 못 함 | Kernel → Restart |

> 나중에 라이브러리를 추가로 설치할 때도 `pip install 라이브러리이름`만 사용합니다. `conda install`은 쓰지 않습니다.

## 자주 쓰는 명령어

| 상황 | 명령어 |
|---|---|
| 환경 목록 보기 | `conda env list` |
| 설치된 버전 확인 | `pip show 라이브러리이름` |
| 버전 충돌 검사 | `pip check` |
| 등록된 주피터 커널 목록 | `jupyter kernelspec list` |
| Ollama 모델 목록 | `ollama list` |
| 커널 등록 삭제 | `jupyter kernelspec uninstall 가상환경이름 -y` |
| 환경 삭제 (처음부터 다시 할 때) | `conda env remove -n 가상환경이름` |
