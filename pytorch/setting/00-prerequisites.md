# 00. 시험 전 확인 (외부 프로그램)

> 교수님 안내: **외부 프로그램은 미리 설치해 둬도 된다.** 가상환경·라이브러리·깃허브(01~04)는 시험 날 문서를 보며 진행한다.
> 이 PC(301B-03)는 아래 프로그램이 모두 준비되어 있다. 시험 날 1절 명령으로 확인만 한다.

## 체크리스트

| 프로그램 | 쓰는 곳 | 이 PC(301B-03) 상태 | 확인 명령 |
|---|---|---|---|
| Anaconda | 전체 | 설치됨 | 시작 메뉴에 **Anaconda Prompt**가 있는지 |
| Git | 세팅 02, 커밋·푸시 | 설치됨 (2.51) | `git --version` |
| Java (JDK) | 9장 KoNLPy | 설치됨 (JDK 17) | `java -version` |
| NVIDIA 드라이버 | 8장 GPU | 설치됨 (582.67, GTX 1050) | `nvidia-smi` |
| GPU 가상환경 `torch_gpu` (CUDA 포함) | 8장 8-2-2 | 만들어 둠 (2026-12-02) | `conda env list`에 `torch_gpu`가 있는지 |

---

## 1. 확인 (Anaconda Prompt)
```
git --version
java -version
nvidia-smi
conda env list
```
- 버전이나 표가 나오고, `conda env list`에 `torch_gpu`가 보이면 된다.
- `torch_gpu`가 없으면(PC가 초기화된 경우) [../chapter8/00-gpu-capture.md](../chapter8/00-gpu-capture.md) 2절로 다시 만든다.
- `java`가 없다고 나오면 [../chapter9/02-libraries.md](../chapter9/02-libraries.md)의 "자바(JDK) 설치"를 한다.
- `nvidia-smi`가 없다고 나오면 그래픽 드라이버가 없는 것이다(이 PC는 있다).


## 2. 시험 날 할 것
| 할 일 | 문서 |
|---|---|
| 실습용 가상환경·공통 설치 | [01-environment.md](01-environment.md) |
| 작업 폴더·깃허브 연동 | [02-git.md](02-git.md) |
| 설치 확인·첫 커밋 | [03-first-commit.md](03-first-commit.md) |
| 장별 실습 (장별 라이브러리는 각 문서 `[셀 0]`) | [04-class-routine.md](04-class-routine.md) |

---
다음: [01-environment.md](01-environment.md)
