# 10장 오류와 해결 모음

문서별로 정리했다. 각 문서 맨 위의 "막히면" 링크로 들어온다.

## 01-sparse.md (10-1-1 희소 표현 기반 임베딩 (원-핫 인코딩))

- 원-핫 벡터까지 보고 싶으면(책에 없음) `onehot_encoder.fit_transform(train_x.reshape(-1, 1)).toarray()`를 실행한다.

## 02-count-based.md (10-1-2 횟수 기반 임베딩 (CountVectorizer, TF-IDF))

- `get_feature_names` 관련 오류가 나면 sklearn 버전 차이다. 이 문서 코드에는 그 함수가 없어 해당 없음.

## 03-prediction-based.md (10-1-3 예측 기반 임베딩 (Word2Vec, FastText))

| 상황 | 설명 |
|---|---|
| [셀 6]에서 `TypeError` (`corpus_iterable` ... `str`) | Gensim 버전에 따라 파일 경로 문자열을 바로 못 받는다. `FastText(corpus_file='peter.txt', vector_size=4, window=3, min_count=1, epochs=10)`처럼 `corpus_file=`을 붙인다(책과 다름, 확인 필요). |
| `KeyError: "Key 'hook' not present"` | 그 단어가 학습 데이터에 없다. 경로가 맞는지(파일을 제대로 읽었는지) 확인한다. |
| 03 [셀 9] `FileNotFoundError: ... 'wiki.ko.vec'` | 파일을 아직 안 받았거나 다른 폴더에 받았다. "준비"의 한국어 단어 벡터 블록을 창 ②에서 실행해 `chapter10` 폴더에 받는다(2.3GB). |
| 03 [셀 9]가 오래 걸리거나 메모리 부족 | `limit=300000`을 빠뜨리면 88만 단어를 다 읽어 오래 걸린다. 다른 노트북 커널을 Running 탭에서 꺼서 메모리를 확보한다. |
| 03 [셀 11] `KeyError: "Key '육식동물' not present"` | `limit`을 30만보다 작게 적었다. `limit=300000`으로 [셀 9]를 다시 실행한다. |

## 04-glove.md (10-1-4 횟수/예측 기반 임베딩 (GloVe))

| 상황 | 설명 |
|---|---|
| [셀 1] `FileNotFoundError` (경로에 `gensim\test\test_data` 포함) | `datapath`가 상대 경로를 Gensim 폴더에 붙여서다. `datapath(r'C:\...\glove.6B.100d.txt')`처럼 절대 경로를 쓰거나, `glove_file = 'glove.6B.100d.txt'`로 바꾼다. |
| `%matplotlib notebook`에서 `Javascript Error` | 새 주피터(Notebook 7)에서는 안 된다. `%matplotlib inline`으로 바꾼다(이 절은 그래프가 없어 결과에 영향 없음). |
| `glove2word2vec` DeprecationWarning | Gensim 4 경고다. 결과는 같다. |
| 메모리 부족 | 40만 단어를 불러오므로 메모리가 꽤 필요하다. 다른 프로그램을 닫는다. |

## 05-seq2seq.md (10-2-1 seq2seq와 어텐션 (영어 → 프랑스어 번역))

| 상황 | 설명 |
|---|---|
| [셀 15]에서 `NameError: name 'time' is not defined` | [셀 14] 함수가 `time`을 쓰는데 [셀 1]에 `import time`이 없다. [셀 1]에 `import time`을 추가한다(책에 없음). |
| [셀 3]의 `str.replace` FutureWarning, 결과에 구두점이 남음 | 판다스 2.x는 `str.replace`가 기본으로 정규식을 쓰지 않는다. 책과 같게 하려면 `sentence.str.replace('[^A-Za-z\s]+', '', regex=True)`로 쓴다. |
| 번역이 엉터리 | 학습 횟수가 적어서다. 책 결과도 `je ne pas`만 반복한다. |
| 어텐션 학습 결과가 seq2seq와 똑같음 | 책 코드가 어텐션 디코더 대신 seq2seq 모델(`model`)을 학습하기 때문이다. 그대로 둔다. |

## 06-bert.md (10-2-2 BERT (영화 리뷰 감성 분류))

| 상황 | 설명 |
|---|---|
| `No module named 'pytorch_transformers'` | [셀 0]을 실행하고 Kernel → Restart. |
| [셀 6] 내려받기 실패 | 인터넷 연결 확인. 옛 라이브러리라 내려받기 주소가 바뀌었을 수 있다(확인 필요). 안 되면 10-3(07-korean-bert.md)의 새 `transformers`를 쓴다. |
| `UserWarning: To copy construct from a tensor` / `Implicit dimension choice for softmax` | 공식 노트북에도 나오는 경고. 결과에는 문제없다. |
| 정확도 50%, `UndefinedMetricWarning` | 영어 BERT를 한국어에 써서 한쪽으로만 예측한다. 책 결과도 같다. |
| 너무 오래 걸림 | ⏱ 안내대로 `frac=0.01`, `num_epochs=1`로 줄인다. |

## 07-korean-bert.md (10-3 한국어 임베딩 (다국어 BERT))

| 상황 | 설명 |
|---|---|
| `transformers` 설치가 torch를 바꾸려 함 | 설치를 멈추고 `"transformers==4.30.2"`처럼 버전을 정확히 적었는지 확인한다(확인 필요: 더 낮은 버전이 필요할 수도 있다). |
| `ImportError: ... requires tokenizers` 등 | 설치 후 Kernel → Restart를 했는지 확인한다. |
| [셀 6] `Some weights ... were not used` | 분류용 가중치를 안 쓴다는 안내다. 문제없다. |
| [셀 18] 결과 해석이 이상함 | 책 코드에서 "유사한 의미"와 "다른 의미" 변수가 서로 바뀌어 있다. 그대로 둔다. |
