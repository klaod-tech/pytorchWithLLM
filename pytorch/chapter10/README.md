# 10장: 자연어 처리를 위한 임베딩

> 참고 교재: 딥러닝 파이토치 교과서 (서지영, 길벗), 10장
> 범위: **희소 표현 → 횟수 기반(카운트, TF-IDF) → 예측 기반(Word2Vec, FastText) → GloVe → seq2seq·어텐션 → BERT → 한국어 BERT**
> 이전: [../chapter9/README.md](../chapter9/README.md) / 다음: [../chapter11/README.md](../chapter11/README.md)

> 실습 환경: **Python 3.9 / PyTorch 1.9.0 (CPU) / Jupyter Notebook**. 모든 코드는 공식 예제 `chap10/python_10장.ipynb` 그대로다.
> 10장은 **대용량 외부 파일**과 **오래 걸리는 학습**이 많다. 아래 "준비"의 용량 표를 보고, 시간이 없으면 "(선택)" 셀은 건너뛴다.

## 문서 읽는 법
- `[셀 N]` 하나 = 주피터 노트북 셀 하나. 위에서부터 그대로 옮겨 적고 **Shift+Enter**로 실행한다.
- 코드 아래 글머리(`- 코드: 설명`)는 그 줄이 하는 일이다. 입력하지 않는다.
- **▼ 출력값** 표시가 붙은 블록은 **실행 결과**다(내 결과와 숫자가 달라도 괜찮다).
- 훈련 셀 아래 `⏱ 빨리 돌리기`가 있으면 그 숫자만 줄여 적는다. 정확도·결과가 책과 달라도 괜찮다.
- `[셀 0] 추가 설치`가 있으면 먼저 실행 → **Kernel → Restart** → 셀 맨 앞에 `#`을 붙여 막는다.

## 진행 순서
| 순서 | 문서 | 내용 | 교재 | 추가 설치 | 데이터 |
|---|---|---|---|---|---|
| 1 | [01-sparse.md](01-sparse.md) | LabelEncoder (원-핫 준비) | 10-1-1 | 없음 | `class2.csv` |
| 2 | [02-count-based.md](02-count-based.md) | CountVectorizer, TF-IDF 유사도 | 10-1-2 | 없음 | |
| 3 | [03-prediction-based.md](03-prediction-based.md) | Word2Vec(CBOW, Skip-gram), FastText, (선택) 한국어 FastText | 10-1-3 | nltk, gensim | `peter.txt`, (선택) `wiki.ko.vec` |
| 4 | [04-glove.md](04-glove.md) | 사전 학습 GloVe, 유추 | 10-1-4 | gensim | `glove.6B.100d.txt` (외부) |
| 5 | [05-seq2seq.md](05-seq2seq.md) | 영어 → 프랑스어 seq2seq, 어텐션 디코더 | 10-2-1 | 없음 | `eng-fra.txt` |
| 6 | [06-bert.md](06-bert.md) | BERT 미세 조정 (영화 리뷰 분류) | 10-2-2 | pytorch-transformers | `training/validing/testing.txt` |
| 7 | [07-korean-bert.md](07-korean-bert.md) | 다국어 BERT로 한국어 단어 벡터 비교 | 10-3 | transformers 4.30.2 | (자동) |
| - | [troubleshooting.md](troubleshooting.md) | 문서별 오류와 책 코드 버그 | | | |

## 준비 (데이터)
창 ②에서 (공식 저장소에 있는 파일, `chapter10` 폴더로 이동한 뒤 받는다):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter10
curl -L -o class2.csv https://github.com/gilbutITbook/080289/raw/main/chap10/data/class2.csv
curl -L -o peter.txt https://github.com/gilbutITbook/080289/raw/main/chap10/data/peter.txt
curl -L -o eng-fra.txt https://github.com/gilbutITbook/080289/raw/main/chap10/data/eng-fra.txt
curl -L -o training.txt https://github.com/gilbutITbook/080289/raw/main/chap10/data/training.txt
curl -L -o validing.txt https://github.com/gilbutITbook/080289/raw/main/chap10/data/validing.txt
curl -L -o testing.txt https://github.com/gilbutITbook/080289/raw/main/chap10/data/testing.txt
cd ..
```

**외부·자동으로 받는 큰 파일**
| 문서 | 파일 | 크기 | 받는 법 |
|---|---|---|---|
| 03 (선택) | `wiki.ko.vec` | 2.3GB (약 2분 30초) | `curl -L -o wiki.ko.vec https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.ko.vec` |
| 04 | `glove.6B.100d.txt` | zip 약 800MB → 압축 푼 파일 약 330MB | https://nlp.stanford.edu/data/glove.6B.zip 받아서 압축 풀기 |
| 06 | BERT `bert-base-uncased` | 약 440MB | 코드가 자동으로 받음 |
| 07 | BERT `bert-base-multilingual-cased` | 약 680MB | 코드가 자동으로 받음 |

- 100MB가 넘는 파일은 깃허브에 올릴 수 없다. `.gitignore`에 `*.vec`, `glove.6B.*`를 추가해 둔다.

## 커밋 지점
각 시점에서 노트북을 저장(Ctrl+S)한 뒤 창 ②에서 커밋·푸시한다(`git add .` → `git commit -m "..."` → `git push`).

| 시점(문서·셀) | 노트북 이름 예시 | 확인할 결과 | 커밋 메시지 예시 |
|---|---|---|---|
| 01 [셀 1] | `10_01_sparse` | `array([2, 2, 1, 0, 1, 0])` | `10장 10-1-1 희소 표현` |
| 02 [셀 4] | `10_02_count_based` | 3×3 TF-IDF 유사도 행렬 | `10장 10-1-2 횟수 기반 임베딩` |
| 03 [셀 5], [셀 8] | `10_03_prediction_based` | Skip-gram·FastText 유사도 | `10장 10-1-3 Word2Vec·FastText` |
| 04 [셀 5] | `10_04_glove` | `queen: 0.7699` | `10장 10-1-4 GloVe` |
| 05 [셀 11], [셀 12] | `10_05_seq2seq` | 5000번 평균 손실, 번역 예시 | `10장 10-2-1 seq2seq` |
| 06 [셀 9], [셀 12] | `10_06_bert` | 학습 손실, 분류 결과·혼동 행렬 | `10장 10-2-2 BERT` |
| 07 [셀 18] | `10_07_korean_bert` | 두 코사인 유사도 | `10장 10-3 한국어 임베딩` |

## 만들지 않은 절
| 절 | 이유 |
|---|---|
| 10-1 임베딩 (도입), 10-2 트랜스포머 어텐션 (도입) | 설명만 있다. |
