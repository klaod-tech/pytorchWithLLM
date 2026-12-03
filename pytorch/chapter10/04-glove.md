# 04. 횟수/예측 기반 임베딩 (GloVe) (교재 10-1-4)

> 출처: 출판사 공식 예제 `chap10/python_10장.ipynb` (코드는 노트북 그대로. 노트북 제목은 `#10.1.4 횟수/예측기반 임베딩`)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간**: 측정 안 함 (외부 대용량 파일이 필요한 문서).

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter10
if not exist 10_04_glove.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 10_04_glove.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter10\10_04_glove.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter10` → `10_04_glove.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter10` 폴더를 먼저 만든다.

## 핵심 개념

- **GloVe**: 말뭉치 전체에서 단어가 함께 나온 **횟수**(횟수 기반)와 Word2Vec 같은 **예측** 방식을 합친 임베딩이다.
- 이 절: 스탠퍼드가 공개한 사전 학습 GloVe(40만 단어, 100차원)를 불러와 비슷한 단어 찾기, 유추(king - man + woman = queen)를 해 본다.

## 준비

**GloVe 파일 받기** (공식 저장소에 없음, **약 800MB**)
1. 브라우저로 https://nlp.stanford.edu/data/glove.6B.zip 을 내려받는다(또는 창 ②에서 `curl -L -o glove.6B.zip https://nlp.stanford.edu/data/glove.6B.zip`).
2. 압축을 풀어 `glove.6B.100d.txt`(약 330MB)만 `C:\Users\301B-00\pytorchLLM\chapter10` 폴더에 둔다.
- `.gitignore`에 `glove.6B.*`를 추가해 깃허브에 올라가지 않게 한다(100MB 넘으면 푸시가 거부된다).
- [셀 1]의 `datapath('../chap10/data/glove.6B.100d.txt')`는 **절대 경로**로 바꾼다: `datapath(r'C:\Users\301B-00\pytorchLLM\chapter10\glove.6B.100d.txt')` (아래 오류 대처 참고).
- 추가 설치: Gensim(앞에서 했으면 생략).

---

## [셀 0] 추가 설치 (책에 없음)

```python
%pip install "numpy<2" gensim
```

> 이 셀은 **주피터 노트북 셀에 입력한다**(Anaconda Prompt가 아님). 창 ②에서 하고 싶으면 `conda activate 가상환경이름` → `pip install "numpy<2" gensim` (앞의 `%`를 뺀다). 결과는 같다.

- `%pip install ...`: 단어 임베딩 라이브러리 Gensim을 설치한다.
- `"numpy<2"`: 다른 라이브러리가 numpy를 2.x로 올려 파이토치 1.9.0이 깨지는 것을 막는다.

실행이 끝나면 **Kernel → Restart**를 누르고, 이 셀 맨 앞에 `#`을 붙여 막은 뒤 [셀 1]부터 실행한다.
같은 가상환경에서 이미 설치했다면(앞 문서에서 실행했다면) 이 셀은 건너뛴다.

## [셀 1] GloVe 파일을 Word2Vec 형식으로 바꾸기

```python
import numpy as np
%matplotlib notebook
import matplotlib.pyplot as plt
plt.style.use('ggplot')
from sklearn.decomposition import PCA
from gensim.test.utils import datapath, get_tmpfile
from gensim.models import KeyedVectors
from gensim.scripts.glove2word2vec import glove2word2vec

glove_file = datapath('../chap10/data/glove.6B.100d.txt')
word2vec_glove_file = get_tmpfile("glove.6B.100d.word2vec.txt")
glove2word2vec(glove_file, word2vec_glove_file)
```

- `%matplotlib notebook`: 그래프를 움직일 수 있게 하는 설정. 이 절에서는 그래프를 그리지 않는다.
- `datapath(...)`: Gensim 시험 자료 폴더 기준 경로를 만든다. **절대 경로를 넣으면 그 경로를 그대로 쓴다.**
- `glove2word2vec(glove_file, word2vec_glove_file)`: GloVe 파일 맨 위에 "단어 수 차원" 줄을 붙여 Word2Vec 형식으로 바꾼다. 결과 `(400000, 100)`.

**▼ 출력값**
```
(400000, 100)
```

## [셀 2] 불러와서 'bill'과 비슷한 단어

```python
model = KeyedVectors.load_word2vec_format(word2vec_glove_file)
model.most_similar('bill')
```

- `KeyedVectors.load_word2vec_format(...)`: 바꾼 파일을 불러온다(1~2분).
- `most_similar('bill')`: 법안(legislation), 제안(proposal) 등이 나온다.

**▼ 출력값**
```
[('legislation', 0.8072139620780945),
 ('proposal', 0.730686366558075),
 ('senate', 0.7142541408538818),
 ('bills', 0.704440176486969),
 ('measure', 0.6958035230636597),
 ('passed', 0.690624475479126),
 ('amendment', 0.6846879720687866),
 ('provision', 0.6845567226409912),
 ('plan', 0.6816462874412537),
 ('clinton', 0.6663140058517456)]
```

## [셀 3] 'cherry'와 비슷한 단어

```python
model.most_similar('cherry')
```

**▼ 출력값**
```
[('peach', 0.688809871673584),
 ('mango', 0.683819055557251),
 ('plum', 0.6684104204177856),
 ('berry', 0.6590359210968018),
 ('grove', 0.658155083656311),
 ('blossom', 0.6503506302833557),
 ('raspberry', 0.6477391719818115),
 ('strawberry', 0.6442098021507263),
 ('pine', 0.6390928626060486),
 ('almond', 0.6379212737083435)]
```

## [셀 4] 'cherry'와 가장 반대인 단어

```python
model.most_similar(negative='cherry')
```

- `negative='cherry'`: 가장 멀리 있는 단어들. 뜻 없는 기호들이 나온다.

**▼ 출력값**
```
[('str94', 0.5899437069892883),
 ('http://www.ecb.int', 0.5723982453346252),
 ('rw95', 0.5641242265701294),
 ('js04bb', 0.5608091354370117),
 ('http://www.opel.com', 0.5586654543876648),
 ('obloquy', 0.5543686151504517),
 ('backstrap', 0.5506628155708313),
 ('disinfects', 0.5451074838638306),
 ('shepherdesses', 0.5444405674934387),
 ('hereros', 0.5441645383834839)]
```

## [셀 5] 유추: woman + king - man

```python
result = model.most_similar(positive=['woman', 'king'], negative=['man'])
print("{}: {:.4f}".format(*result[0]))
```

- 결과 `queen`.

**▼ 출력값**
```
queen: 0.7699
```

## [셀 6] 유추 함수

```python
def analogy(x1, x2, y1):
    result = model.most_similar(positive=[y1, x2], negative=[x1])
    return result[0][0]
analogy('australia', 'beer', 'france')
```

- `analogy('australia', 'beer', 'france')`: 호주에 맥주라면 프랑스에는? → `champagne`.

**▼ 출력값**
```
'champagne'
```

## [셀 7] 유추: tall → tallest, long → ?

```python
analogy('tall', 'tallest', 'long')
```

**▼ 출력값**
```
'longest'
```

## [셀 8] 어울리지 않는 단어 찾기

```python
print(model.doesnt_match("breakfast cereal dinner lunch".split()))
```

- `doesnt_match(...)`: 아침·점심·저녁 중 `cereal`이 어울리지 않는다.

**▼ 출력값**
```
cereal
```

---
다음: [05-seq2seq.md](05-seq2seq.md)
