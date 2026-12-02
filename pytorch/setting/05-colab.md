# 05. 코랩 (Colab)

> 교재 부록 A.1 코랩. 브라우저에서 쓰는 주피터 노트북이라 PC에 설치할 것이 없다. 구글 계정으로 쓴다.
> 1~2절은 책 부록 순서 그대로다. 3~4절(캐글 데이터를 코랩으로, 코랩 → 깃허브)은 **책에 없음**. "연동" 문제 대비로 넣었다.
> 캐글은 [06-kaggle.md](06-kaggle.md).

## 핵심 개념
| 항목 | 내용 |
|---|---|
| 정체 | 구글이 제공하는 브라우저용 주피터 노트북 |
| 장점 | 설치 없음, 무료 GPU, 구글 드라이브 연결 |
| 주의 | 세션이 끝나면 올린 파일이 **사라진다**. 개인 정보 등 클라우드에 올리면 안 되는 데이터는 올리지 않는다 |
| 주소 | https://colab.research.google.com/ |

- 코랩에는 **최신 파이썬·파이토치(2.x)**가 깔려 있다. 이 PC의 1.9.0과 버전이 다르다. 책 코드는 대부분 그대로 되지만, `iter(loader).next()`는 `next(iter(loader))`로 바꿔야 한다.

---

## 1. 새 노트 만들고 파이토치 버전 확인
1. 구글 계정으로 로그인한 상태에서 https://colab.research.google.com/ 접속
2. **새 노트** 클릭
3. 셀에 입력하고 **Shift+Enter** (또는 셀 왼쪽 실행 버튼)
```python
import torch
print(torch.__version__)
```
- 책 버전(1.9.0)과 다른 최신 버전이 나온다. 정상이다.

## 2. 예제 노트 올리고 데이터 올리기
### 2-1. 노트 업로드
1. **파일 → 노트 업로드** (메뉴 이름은 화면에 따라 "노트북 업로드")
2. **파일 선택** → 내 PC의 `.ipynb` 파일 선택 (예: 작업폴더의 `03_01_knn.ipynb`)
- 노트만 올라가고 **데이터 파일은 따로 올려야 한다.**

### 2-2. 데이터 올리기 방법 ① 내 PC에서 업로드
데이터를 읽는 줄 바로 위에 셀을 넣는다.
```python
from google.colab import files
file_uploaded = files.upload()
```
- 실행하면 **파일 선택** 버튼이 나온다. 눌러서 데이터(예: `iris.data`)를 고른다.
- 올린 파일은 현재 폴더(`/content`)에 생기므로, 데이터 경로를 파일 이름만 남기고 바꾼다.
```python
dataset = pd.read_csv('iris.data', names=names)
```
- 세션이 끝나면 올린 파일이 사라진다. 다음에 다시 올린다.

### 2-3. 데이터 올리기 방법 ② 구글 드라이브 연결
1. 구글 드라이브에 폴더를 만들고 데이터를 올려 둔다.
2. 코랩 셀에서:
```python
from google.colab import drive
drive.mount('/content/drive/')
```
- 접근 허용 창이 뜨면 **Google Drive에 연결** → 계정 선택 → **허용**.
- `Mounted at /content/drive/`가 나오면 연결된 것이다.
3. 왼쪽 **폴더 아이콘** → `drive/MyDrive/...`에서 데이터 파일 우클릭 → **경로 복사** → 코드의 데이터 경로에 붙여 넣는다.
```python
dataset = pd.read_csv('/content/drive/MyDrive/폴더이름/iris.data', names=names)
```
- 드라이브에 둔 파일은 세션이 끝나도 남는다.

### 2-4. GPU 켜기
1. **런타임 → 런타임 유형 변경**
2. **하드웨어 가속기**에서 **GPU**(예: T4 GPU) 선택 → 저장
```python
import torch
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
cuda = True if torch.cuda.is_available() else False
print(device)
```
- `cuda:0`이 나오면 GPU를 쓰고 있다. 책 코드의 `device = ...` 줄은 고치지 않아도 GPU를 알아서 쓴다.
- 무료 GPU는 사용 시간 제한이 있다.

### 2-5. 라이브러리 설치
코랩에 없는 라이브러리는 셀에서 설치한다(이미 깔린 것이 대부분이다).
```python
!pip install torchsummary
```
- 코랩에서는 `!pip`도 코랩 환경에 설치되므로 그대로 써도 된다. `"numpy<2"`는 붙이지 않는다(코랩은 최신 파이토치라 numpy 2와 맞는다).

## 3. 캐글 데이터를 코랩으로 가져오기 (책에 없음, 캐글 API)
### 3-1. API 키 받기 (캐글 사이트)
1. 캐글에 로그인([06-kaggle.md](06-kaggle.md) 1절) → 오른쪽 위 프로필 → **Settings** → **API** 항목
2. **Create New Token** (또는 **Create Legacy API Key**)을 눌러 `kaggle.json`을 내려받는다.
- 버튼 이름과 토큰 방식은 캐글 화면에 따라 다를 수 있다(확인 필요). `kaggle.json` 파일이 받아지면 아래 순서대로 하면 된다.
- `kaggle.json`은 비밀번호와 같다. 깃허브에 올리지 않는다(02의 `.gitignore`에 넣어 두었다).

### 3-2. 코랩에서 키 등록하고 내려받기
```python
from google.colab import files
files.upload()
```
- `kaggle.json`을 고른다.
```python
!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json
```
- `~/.kaggle/` 폴더에 키를 두고, 나만 읽을 수 있게 권한을 바꾼다(안 바꾸면 경고가 난다).

데이터셋 내려받기:
```python
!kaggle datasets download -d 아이디/데이터셋이름
!unzip -q 데이터셋이름.zip -d data
```
대회 데이터 내려받기 (캐글에서 **Join Competition**을 먼저 해야 한다):
```python
!kaggle competitions download -c 대회이름
!unzip -q 대회이름.zip -d data
```
- `아이디/데이터셋이름`은 데이터셋 주소 `https://www.kaggle.com/datasets/아이디/데이터셋이름`의 뒷부분이다.
- 대회 이름은 대회 주소 `https://www.kaggle.com/competitions/대회이름`의 뒷부분이다(예: `titanic`).
- 데이터 페이지 오른쪽의 복사 버튼으로 `kaggle ... download` 명령을 바로 복사할 수도 있다.

## 4. 코랩 노트를 깃허브에 올리기 (책에 없음)
1. 코랩 메뉴 **파일 → GitHub에 사본 저장**
2. 처음이면 깃허브 로그인·권한 허용 창이 뜬다 → 허용
3. **저장소**: `klaod-tech/pytorchWithLLM`, **브랜치**: `main`, **파일 경로**: 예 `colab/03_01_knn.ipynb`
4. **커밋 메시지** 입력 (예: `코랩 3장 KNN`) → **확인**
- "Colaboratory 링크 포함"을 체크하면 깃허브에서 코랩으로 바로 여는 버튼이 노트 맨 위에 붙는다.
- 반대로 깃허브의 노트를 코랩에서 열려면 **파일 → 노트 열기 → GitHub** 탭에서 저장소 주소를 넣는다.
- 이렇게 올린 뒤 PC 작업폴더에서 `git push`를 하면 `rejected`가 날 수 있다. 그때는 창 ②에서 `git pull --no-edit`를 먼저 하고 `git push`한다.

## 캡처·커밋 지점
| 시점(절) | 화면에 보일 결과 | 커밋 메시지 예시 |
|---|---|---|
| 1절 | 코랩 셀에 파이토치 버전 | (4절로 올릴 때) `코랩 버전 확인` |
| 2-3 | `Mounted at /content/drive/`, 드라이브 경로로 읽은 데이터 | `코랩 드라이브 연결` |
| 2-4 | `cuda:0` | `코랩 GPU 설정` |
| 3-2 | `kaggle ... download` 진행 표시, `unzip` 후 파일 목록 | `코랩 캐글 데이터 연동` |
| 4절 | 깃허브 저장소의 `colab/...ipynb`와 커밋 메시지 | 4절에서 입력한 메시지 |

---
다음: [06-kaggle.md](06-kaggle.md)
