# 9장 오류와 해결 모음

문서별로 정리했다. 각 문서 맨 위의 "막히면" 링크로 들어온다.

## 01-nlp-terms.md (9-1-1 자연어 처리 용어와 과정 (토큰화, 품사 태깅))

| 상황 | 설명 |
|---|---|
| [셀 1]이 `[*]`로 끝나지 않음 | 책처럼 `nltk.download()`(괄호 안 비움)로 적어서 NLTK Downloader 창이 열려 있다. ① 작업 표시줄에서 **NLTK Downloader** 창을 찾는다 → ② 아무것도 고르지 않고 **X**로 닫는다 → ③ `Resource punkt not found`가 나오면 `nltk.download('punkt')`로 고쳐 다시 실행한다. |
| `Resource punkt_tab not found` | NLTK 3.8.2 이상이 설치됐다. [셀 0]처럼 `"nltk==3.8.1"`로 설치하고 Kernel → Restart. |

## 02-libraries.md (9-1-2 자연어 처리 라이브러리 (NLTK, KoNLPy))

| 상황 | 설명 |
|---|---|
| `JVMNotFoundException` / `No JVM shared library file (jvm.dll) found` | 자바가 없거나 `JAVA_HOME`이 안 잡혔다. JDK 설치 때 **Set JAVA_HOME variable**을 켰는지 확인하고, Anaconda Prompt·주피터를 **모두 껐다 다시 켠다**. |
| `No module named 'konlpy'` | [셀 0]을 실행하지 않았거나 Kernel → Restart를 안 했다. |
| Komoran 결과가 책과 조금 다름 | KoNLPy 버전 차이다. 문제없다. |

## 03-missing-values.md (9-2-1 결측치 확인)

| 상황 | 설명 |
|---|---|
| [셀 7]에서 `FutureWarning` (`inplace` / chained assignment) | 판다스 2.x 경고다. 결과는 같다. 없애려면 `df['x'] = df['x'].fillna(df['x'].mean())`로 쓴다. |

## 04-tokenize.md (9-2-2 토큰화 (영어, 한국어 + Word2Vec))

| 상황 | 설명 |
|---|---|
| [셀 5]가 너무 오래 걸림 | 15만 리뷰를 모두 분석하기 때문이다. ⏱ 안내대로 `rdw[:1000]`으로 줄인다. |
| `Word2Vec.__init__() got an unexpected keyword argument 'size'` | 옛 코드(`size=`)를 본 경우. Gensim 4부터 `vector_size=`다. 이 문서 코드는 이미 `vector_size`다. |
| Gensim `Levenshtein` 경고 | 공식 노트북에도 나오는 경고. 무시한다. |
| 자바 관련 오류 | 02-libraries.md의 "준비"(JDK 설치)를 본다. |

## 05-stopwords.md (9-2-3 불용어 제거)

- `One`처럼 대문자로 시작하는 단어는 불용어 목록(소문자)과 달라서 남는다. 책 코드 그대로다.

## 06-stemming.md (9-2-4 어간 추출과 표제어 추출)

| 상황 | 설명 |
|---|---|
| `Resource omw-1.4 not found` | NLTK 버전에 따라 `wordnet`과 함께 `omw-1.4`도 필요하다. `nltk.download('omw-1.4')`를 한 번 실행한다. |
| [셀 3] 첫 줄 결과가 랭커스터 결과 | 책 코드가 `lemma` 대신 `stemmer`를 썼다. 그대로 둔다. |

## 07-normalization.md (9-2-5 정규화 (당뇨병 데이터 이진 분류))

| 상황 | 설명 |
|---|---|
| 정확도가 책과 다름 | `train_test_split`에 `random_state`가 없어 실행마다 나뉘는 데이터가 다르다. |
| [셀 3]에서 테스트 데이터에 `fit_transform` | 원래는 훈련 기준으로 `transform`만 해야 한다. 책 코드 그대로 두었다(3장 KNN과 같은 문제). |
