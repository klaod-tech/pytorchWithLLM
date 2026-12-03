# 04. 수업(과제) 때마다

> 01~03을 끝낸 뒤, 수업이나 과제 때마다 반복하는 순서다.
> 예: "2-4 코드를 실행해서 결과를 찍고, 깃허브에 커밋해서 찍어 올리세요"

---

## 1. 주피터 켜기 (창 ①)
```
conda activate 가상환경이름
cd /d 작업폴더
jupyter notebook
```

## 2. 데이터 받기 (창 ②)
Anaconda Prompt를 하나 더 열고, **그 장 폴더로 이동한 뒤** 받는다(예: 3장):
```
cd /d C:\Users\301B-00\pytorchLLM\chapter03
curl -L -o iris.data https://github.com/gilbutITbook/080289/raw/main/chap03/data/iris.data
cd ..
```
- 각 문서 "준비"의 블록에 `cd /d` → `curl` → `cd ..`가 다 들어 있다. **블록 전체를 그대로 붙여 넣으면** 그 장 폴더에 받아진다.
- `cd /d`에서 `지정된 경로를 찾을 수 없습니다`가 나오면 그 장 폴더가 아직 없는 것이다. 먼저 만든다(예: `mkdir C:\Users\301B-00\pytorchLLM\chapter03`).
- 마지막 `cd ..`: 받은 뒤 작업폴더로 돌아온다. 바로 `git add .` → `git commit` → `git push`를 할 수 있다. (cmd에서는 `cd ~`가 안 된다. `~`는 Git Bash 문법이다.)
- 작업폴더가 `C:\Users\301B-00\pytorchLLM`이 아니면(시험 날 새 폴더 등) `cd /d` 줄의 경로 앞부분만 바꾼다.
- 데이터가 필요 없는 문서도 노트북은 그 장 폴더(`chapterNN`) 안에 만든다.

## 3. 노트북 만들고 코드 입력 (브라우저)
1. **새 노트북 만들기**
   - 장별 문서 맨 위 **📓 노트북 만들기** 블록(세 줄)을 창 ②에 붙여 넣는다. 그 장 폴더에 이름까지 붙은 빈 노트북이 생긴다(이미 있으면 덮어쓰지 않는다).
   - 브라우저의 주피터 **Home** → `chapterNN` → 새 노트북을 눌러 연다(안 보이면 F5).
   - (명령 대신 손으로 만들 때) Home → 오른쪽 위 **New ▾ → Notebook** → 커널 **가상환경이름** → **Select** → 위쪽 `Untitled`를 눌러 제목을 바꾼다.
2. 장별 문서에 **`[셀 0] 추가 설치`**가 있으면 먼저 실행 → **Kernel → Restart** → 그 셀 맨 앞에 `#`을 붙여 막는다(아래 5절).
3. 장별 문서의 `[셀 1]`부터 옮겨 적고 **Shift+Enter**. 코드의 데이터 경로는 **파일 이름만** 쓰도록 이미 바꿔 두었으니(`# ★ 변경`) 그대로 적는다.
   - **데이터 파일은 노트북과 같은 폴더에 둔다.** 장별 폴더(예: `chapter02`)에 노트북을 만든다면, 창 ②에서 `cd /d 작업폴더\chapter02`로 들어가서 `curl`로 받는다.
   - 노트북을 열어 둔 채 다른 폴더로 옮겼다면 **Kernel → Restart** 후 `[셀 1]`부터 다시 실행한다(커널이 새 폴더를 기준으로 잡도록).
4. 에포크 숫자는 이미 짧게 바꿔 두었다(`# ⏱ 변경`). 그대로 적는다. 정확도·그래프가 책과 달라도 된다(교수님 기준: 정확도는 보지 않고, 그래프 모양도 같지 않아도 됨). 코드가 끝까지 오류 없이 실행되는 것이 중요하다.

## 4. 저장 → 커밋·푸시
1. **Ctrl+S**로 노트북을 저장한다. 저장하지 않으면 예전 내용이 올라간다.
2. 창 ②:
   ```
   git add .
   git commit -m "2장 2-4 파이토치 코드 맛보기"
   git push
   ```
3. 깃허브 저장소를 새로고침해서 파일과 커밋 메시지가 올라갔는지 확인한다.

- 다른 날 이어서 할 때도 1절부터 하면 된다. 01~03은 다시 하지 않는다.
- 창 ②에서 git만 쓸 때는 `conda activate`를 하지 않아도 된다.

## 5. 주피터에서 추가 설치하기 (`[셀 0]`)
5·6장처럼 공통 설치에 없는 라이브러리가 필요한 절은, 장별 문서 맨 앞에 이런 `[셀 0]`이 있다.
```python
%pip install "numpy<2" tqdm "opencv-python<4.12"
```
- `%pip`: 지금 노트북의 커널(가상환경이름)에 설치한다. `!pip`은 다른 환경에 설치될 수 있어서 쓰지 않는다.
- `"numpy<2"`: 지우지 않는다. 다른 라이브러리가 numpy를 2.x로 올려 파이토치 1.9.0이 깨지는 것을 막는다.
- 설치 후 **Kernel → Restart**. 재시작하면 변수가 지워지니 `[셀 1]`부터 다시 실행한다.
- 실행 후 셀 맨 앞에 `#`을 붙여 막는다. 노트북을 다시 실행할 때마다 설치가 반복되는 것을 막는다.
- 설치는 노트북이 아니라 가상환경에 되므로, 같은 가상환경의 다른 노트북에서는 다시 안 해도 된다.

## 6. 문서별 실제 실행 시간 (이 PC, 2026-12-02 측정)

노트북 하나를 `[셀 1]`부터 끝까지 실행한 시간이다. `⏱ 빨리 돌리기`를 적용했고, 처음 실행할 때의 데이터·가중치 내려받기를 포함한다. **10분이 넘는 문서는 굵게** 표시했다(점심시간에 걸어 두기 좋은 것).

| 장 | 문서 | 시간 |
|---|---|---|
| 2장 | [01-tensor](../chapter2/01-tensor.md) 텐서 다루기 | 1분 미만 (10초) |
| 2장 | [02-data](../chapter2/02-data.md) 데이터 준비 | 1분 미만 (8초) |
| 2장 | [03-model](../chapter2/03-model.md) 모델 정의 | 1분 미만 (8초) |
| 2장 | [04-evaluate](../chapter2/04-evaluate.md) 모델 평가 | 1분 미만 (9초) |
| 2장 | [05-tensorboard](../chapter2/05-tensorboard.md) 훈련 과정 모니터링 | 1분 미만 (9초) |
| 2장 | [06-car-evaluation](../chapter2/06-car-evaluation.md) 파이토치 코드 맛보기 | 1분 미만 (12초) |
| 3장 | [01-knn](../chapter3/01-knn.md) K-최근접 이웃 (KNN) | 1분 미만 (10초) |
| 3장 | [02-svm](../chapter3/02-svm.md) 서포트 벡터 머신 (SVM) | 1분 미만 (9초) |
| 3장 | [03-decision-tree](../chapter3/03-decision-tree.md) 결정 트리 | 1분 미만 (9초) |
| 3장 | [04-regression](../chapter3/04-regression.md) 로지스틱 회귀와 선형 회귀 | 1분 미만 (11초) |
| 3장 | [05-kmeans](../chapter3/05-kmeans.md) K-평균 군집화 | 1분 미만 (11초) |
| 3장 | [06-pca-dbscan](../chapter3/06-pca-dbscan.md) 주성분 분석 (PCA) + DBSCAN | 1분 미만 (11초) |
| 4장 | [01-terms](../chapter4/01-terms.md) 딥러닝 용어 (활성화 함수, 손실 함수) | 1분 미만 (8초) |
| 4장 | [02-problems](../chapter4/02-problems.md) 딥러닝의 문제점과 해결 방안 (드롭아웃, 미니 배치, 옵티마이저) | 1분 미만 (8초) |
| 5장 | [01-cnn-fashionmnist](../chapter5/01-cnn-fashionmnist.md) 합성곱 신경망 맛보기 (FashionMNIST: DNN vs CNN) | 약 3분 (189초) |
| 5장 | [02-transfer-learning](../chapter5/02-transfer-learning.md) 전이 학습: 특성 추출 기법 (ResNet18로 개·고양이 분류) | 약 1분 (61초) |
| 5장 | [03-feature-map](../chapter5/03-feature-map.md) 특성 맵 시각화 | 1분 미만 (10초) |
| 6장 | [01-lenet](../chapter6/01-lenet.md) LeNet-5 (개·고양이 분류) | 1분 미만 (40초) |
| 6장 | [02-alexnet](../chapter6/02-alexnet.md) AlexNet (개·고양이 분류) | 1분 미만 (44초) |
| 6장 | [03-vggnet](../chapter6/03-vggnet.md) VGGNet (개·고양이 분류) | 약 3분 (187초) |
| 6장 | [04-resnet](../chapter6/04-resnet.md) ResNet (개·고양이 분류) | 약 3분 (168초) |
| 7장 | [01-arima](../chapter7/01-arima.md) ARIMA 모델 | 1분 미만 (10초) |
| 7장 | [02-rnn-cell](../chapter7/02-rnn-cell.md) RNN 셀 구현 (RNNCell, IMDB 감성 분류) | 약 4분 (243초) |
| 7장 | [03-rnn](../chapter7/03-rnn.md) RNN 계층 구현 (nn.RNN, IMDB 감성 분류) | 약 9분 (529초) |
| 7장 | [04-lstm-cell](../chapter7/04-lstm-cell.md) LSTM 셀 구현 (MNIST) | 약 1분 (75초) |
| 7장 | [05-lstm](../chapter7/05-lstm.md) LSTM 계층 구현 (스타벅스 주가 예측) | 1분 미만 (10초) |
| 7장 | [06-gru-cell](../chapter7/06-gru-cell.md) GRU 셀 구현 (MNIST) | 1분 미만 (51초) |
| 7장 | [07-gru](../chapter7/07-gru.md) GRU 계층 구현 (스타벅스 주가 예측) | 1분 미만 (9초) |
| 7장 | [08-bilstm](../chapter7/08-bilstm.md) 양방향 LSTM 구현 (스타벅스 주가 예측) | 1분 미만 (10초) |
| 8장 | [01-batch-norm](../chapter8/01-batch-norm.md) 배치 정규화 | 1분 미만 (58초) |
| 8장 | [02-dropout](../chapter8/02-dropout.md) 드롭아웃 | 1분 미만 (9초) |
| 8장 | [03-early-stopping](../chapter8/03-early-stopping.md) 조기 종료 | 약 7분 (409초) |
| 9장 | [01-nlp-terms](../chapter9/01-nlp-terms.md) 자연어 처리 용어와 과정 (토큰화, 품사 태깅) | 1분 미만 (9초) |
| 9장 | [02-libraries](../chapter9/02-libraries.md) 자연어 처리 라이브러리 (NLTK, KoNLPy) | 1분 미만 (11초) |
| 9장 | [03-missing-values](../chapter9/03-missing-values.md) 결측치 확인 | 1분 미만 (7초) |
| 9장 | [04-tokenize](../chapter9/04-tokenize.md) 토큰화 (영어, 한국어 + Word2Vec) | 1분 미만 (15초) |
| 9장 | [05-stopwords](../chapter9/05-stopwords.md) 불용어 제거 | 1분 미만 (9초) |
| 9장 | [06-stemming](../chapter9/06-stemming.md) 어간 추출과 표제어 추출 | 1분 미만 (10초) |
| 9장 | [07-normalization](../chapter9/07-normalization.md) 정규화 (당뇨병 데이터 이진 분류) | 1분 미만 (10초) |
| 10장 | [01-sparse](../chapter10/01-sparse.md) 희소 표현 기반 임베딩 (원-핫 인코딩) | 1분 미만 (8초) |
| 10장 | [02-count-based](../chapter10/02-count-based.md) 횟수 기반 임베딩 (CountVectorizer, TF-IDF) | 1분 미만 (8초) |
| 10장 | [03-prediction-based](../chapter10/03-prediction-based.md) 예측 기반 임베딩 (Word2Vec, FastText) | 1분 미만 (9초) |
| 10장 | [04-glove](../chapter10/04-glove.md) 횟수/예측 기반 임베딩 (GloVe) | 측정 안 함 |
| 10장 | [05-seq2seq](../chapter10/05-seq2seq.md) seq2seq와 어텐션 (영어 → 프랑스어 번역) | **약 1시간 14분 (4434초)** |
| 10장 | [06-bert](../chapter10/06-bert.md) BERT (영화 리뷰 감성 분류) | **약 19분 (1163초)** |
| 10장 | [07-korean-bert](../chapter10/07-korean-bert.md) 한국어 임베딩 (다국어 BERT) | 1분 미만 (32초) |
| 11장 | [01-kmeans](../chapter11/01-kmeans.md) K-평균 군집화 (파이토치) | 1분 미만 (10초) |
| 11장 | [02-gmm](../chapter11/02-gmm.md) 가우시안 혼합 모델 | 1분 미만 (10초) |
| 11장 | [03-som](../chapter11/03-som.md) 자기 조직화 지도 (SOM) | 1분 미만 (11초) |

---
다음: [05-colab.md](05-colab.md) (코랩) / [06-kaggle.md](06-kaggle.md) (캐글) / [../chapter2/README.md](../chapter2/README.md) (2장 실습)
