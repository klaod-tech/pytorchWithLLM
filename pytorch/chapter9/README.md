# 9장: 자연어 전처리

> 참고 교재: 딥러닝 파이토치 교과서 (서지영, 길벗), 9장
> 범위: **자연어 처리 용어·라이브러리(NLTK, KoNLPy) → 결측치 → 토큰화 → 불용어 → 어간·표제어 추출 → 정규화**
> 이전: [../chapter8/README.md](../chapter8/README.md) / 다음: [../chapter10/README.md](../chapter10/README.md)

> 실습 환경: **Python 3.9 / PyTorch 1.9.0 (CPU) / Jupyter Notebook**. 모든 코드는 공식 예제 `chap09/python_9장.ipynb` 그대로다.
> **KoNLPy(02, 04)는 자바(JDK)가 필요하다.** 설치 방법은 [02-libraries.md](02-libraries.md)의 "준비".

## 문서 읽는 법
- `[셀 N]` 하나 = 주피터 노트북 셀 하나. 위에서부터 그대로 옮겨 적고 **Shift+Enter**로 실행한다.
- 코드 아래 글머리(`- 코드: 설명`)는 그 줄이 하는 일이다. 입력하지 않는다.
- **▼ 출력값** 표시가 붙은 블록은 **실행 결과**다(내 결과와 숫자가 달라도 괜찮다).
- 셀 아래 `⏱ 빨리 돌리기`가 있으면 그 부분만 줄여 적는다. 결과가 책과 달라도 괜찮다.
- `[셀 0] 추가 설치`가 있으면 먼저 실행 → **Kernel → Restart** → 셀 맨 앞에 `#`을 붙여 막는다. 한 번 설치하면 같은 가상환경에서는 다시 안 한다.

## 진행 순서
| 순서 | 문서 | 내용 | 교재 | 추가 설치 | 데이터 |
|---|---|---|---|---|---|
| 1 | [01-nlp-terms.md](01-nlp-terms.md) | NLTK 토큰화, 품사 태깅 | 9-1-1 | nltk 3.8.1 | NLTK 자료 (자동) |
| 2 | [02-libraries.md](02-libraries.md) | NLTK, KoNLPy(Komoran) | 9-1-2 | **JDK** + nltk, konlpy | |
| 3 | [03-missing-values.md](03-missing-values.md) | 결측치 확인·삭제·채우기 | 9-2-1 | 없음 | `class2.csv` |
| 4 | [04-tokenize.md](04-tokenize.md) | 영어 토큰화, 한국어 Okt + Word2Vec | 9-2-2 | nltk, konlpy, gensim | `ratings_train.txt` |
| 5 | [05-stopwords.md](05-stopwords.md) | 불용어 제거 | 9-2-3 | nltk | |
| 6 | [06-stemming.md](06-stemming.md) | 포터·랭커스터 어간 추출, 표제어 추출 | 9-2-4 | nltk | |
| 7 | [07-normalization.md](07-normalization.md) | 정규화 + 당뇨병 이진 분류 | 9-2-5 | 없음 | `diabetes.csv` |
| - | [troubleshooting.md](troubleshooting.md) | 문서별 오류와 주의사항 | | | |

## 준비 (데이터)
창 ②에서 (`chapter09` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter09
curl -L -o class2.csv https://github.com/gilbutITbook/080289/raw/main/chap09/data/class2.csv
curl -L -o ratings_train.txt https://github.com/gilbutITbook/080289/raw/main/chap09/data/ratings_train.txt
curl -L -o diabetes.csv https://github.com/gilbutITbook/080289/raw/main/chap09/data/diabetes.csv
cd ..
```
- `class2.csv`는 2장 2-2-2에서 받은 것과 같은 파일이다(9장 폴더 것은 첫 열 `Unnamed: 0`이 있다).

## 커밋 지점
각 시점에서 노트북을 저장(Ctrl+S)한 뒤 창 ②에서 커밋·푸시한다(`git add .` → `git commit -m "..."` → `git push`).

| 시점(문서·셀) | 노트북 이름 예시 | 확인할 결과 | 커밋 메시지 예시 |
|---|---|---|---|
| 01 [셀 3] | `09_01_nlp_terms` | `[('Is', 'VBZ'), ...]` | `9장 9-1-1 토큰화·품사 태깅` |
| 02 [셀 4] | `09_02_libraries` | Komoran 품사 결과 | `9장 9-1-2 NLTK·KoNLPy` |
| 03 [셀 7] | `09_03_missing_values` | 평균으로 채운 표 | `9장 9-2-1 결측치` |
| 04 [셀 5], [셀 7] | `09_04_tokenize` | Okt 분석 결과, (오류 없이) Word2Vec 저장 | `9장 9-2-2 토큰화` |
| 05 [셀 1] | `09_05_stopwords` | 불용어 제거 전·후 | `9장 9-2-3 불용어` |
| 06 [셀 4] | `09_06_stemming` | 품사 지정 표제어 결과 | `9장 9-2-4 어간·표제어 추출` |
| 07 [셀 9] | `09_07_normalization` | `Train/Test: epoch ... loss ... acc ...` | `9장 9-2-5 정규화` |

## 만들지 않은 절
| 절 | 이유 |
|---|---|
| 9-1 자연어 처리란 (도입) | 설명만 있다. |
