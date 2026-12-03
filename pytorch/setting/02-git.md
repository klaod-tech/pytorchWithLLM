# 02. 작업 폴더 만들고 깃허브 연동 (처음 한 번만)

> 작업 폴더를 만들어 깃허브 저장소와 연결하고, 첫 푸시까지 한다. 마지막에 창 ②를 띄운다.
> 01에 이어서 **창 ①**에서 진행한다.

## 핵심 개념
- `git init`: 이 폴더를 git이 관리하는 폴더로 만든다.
- `.gitignore`: git에게 "이 파일들은 올리지 마"라고 알려 주는 목록이다. 데이터·가중치 파일이 쌓이면 저장소가 커지고, 깃허브는 **100MB 넘는 파일은 푸시를 거부**하므로 첫 커밋 전에 막아 둔다.
- `git push -u origin main`: 첫 푸시. `-u`로 올릴 곳을 기억시켜서 다음부터 `git push`만 쳐도 된다. (`git push -m`이라는 명령은 없다. 메시지는 `git commit -m`으로 붙인다.)

---

## 1. 작업 폴더 만들기
```
mkdir 작업폴더
cd /d 작업폴더
```
- 이미 있는 폴더를 쓰면 `mkdir`은 건너뛰고 `cd /d 작업폴더`만 한다.
- 이후 명령은 모두 이 폴더 안에서 실행한다.

## 2. git 준비 (이 PC에서 처음 한 번만)
```
git --version
git config --global user.name "klaod-tech"
git config --global user.email "klaod@naver.com"
git config --global init.defaultBranch main
git config --global --list
```
- `git --version`에서 `git version 2.xx...`가 나오면 설치된 것이다. 안 나오면 https://git-scm.com/download/win 에서 설치하고 **Anaconda Prompt를 새로 연다**.
- `user.name`, `user.email`: 커밋에 남는 이름과 이메일(깃허브 아이디·등록 이메일)이다.
- `--global` 설정은 이 PC 사용자 계정 전체에 적용된다. 같은 PC면 다시 안 해도 된다(이 PC는 이미 되어 있다).

## 3. 깃허브 저장소 준비
- https://github.com 에서 **+ → New repository**로 저장소를 만들고, 화면에 나오는 `https://github.com/아이디/저장소이름.git`을 `[저장소]`에 쓴다.
- 이미 있는 저장소(`pytorchWithLLM`)를 쓰면 건너뛴다.

## 4. 작업 폴더를 저장소와 연결
프롬프트에 `작업폴더` 경로가 보이는지 확인한다. 아니면 `cd /d 작업폴더`부터 한다.

### 4-1. 깃 저장소로 만들고 `.gitignore` 작성
```
git init
notepad .gitignore
```
메모장에서 "새 파일을 만드시겠습니까?" → **예** → 아래 내용 전체를 붙여 넣고 **Ctrl+S** → 닫기
```
# 주피터 자동 저장 폴더
.ipynb_checkpoints/

# 데이터 (내려받은 데이터셋, 압축 파일)
data/
catanddog/
catanddog5/
dogs-vs-cats/
*.zip
*.csv
*.data
*.jpg
*.vec
glove.6B.*

# 학습한 가중치·모델 파일
*.pth
*.pt

# 텐서보드 기록
tensorboard/
runs/

# 캐글 API 키 (비밀번호와 같음)
kaggle.json
```
- 파일 이름은 확장자 없이 정확히 `.gitignore`여야 한다. `notepad .gitignore`로 열고 Ctrl+S로 저장하면 `.txt`가 붙지 않는다("다른 이름으로 저장"은 쓰지 않는다).
- `dir /a`로 확인한다. `.gitignore.txt`로 보이면 `ren .gitignore.txt .gitignore`.
- 데이터도 깃허브에 올려야 하면 해당 줄(예: `*.csv`)을 지운다.

### 4-2. 첫 커밋과 첫 푸시
```
git add .
git commit -m "저장소 연동"
git branch -M main
git remote add origin [저장소]
git pull origin main --allow-unrelated-histories --no-edit
git push -u origin main
```
- `git add .` → `git commit`: 지금은 `.gitignore` 하나로 첫 기록을 남긴다.
- `git remote add origin [저장소]`: 깃허브 저장소를 `origin`이라는 이름으로 연결한다.
- `git pull ...`: 깃허브에 이미 있던 파일(README 등)을 받아서 합친다. 저장소가 완전히 비어 있으면 오류가 나는데 무시하고 다음 줄로 간다. `--no-edit`가 없으면 vim 편집기가 열리는데, 그때는 `:wq` + Enter로 빠져나온다.
- `git push -u origin main`: 로그인 창이 뜨면 **Sign in with your browser** → 브라우저에서 승인한다(처음 한 번만).
- 깃허브 저장소를 새로고침해서 `.gitignore`가 보이면 된다.

## 5. Anaconda Prompt 창 ② 띄우기
다음 03에서 창 ①로 `jupyter notebook`을 켜면, 창 ①은 주피터를 돌리느라 명령어를 받지 않는다(닫으면 주피터가 꺼진다). 그래서 주피터가 켜진 동안 명령어를 칠 **창 ②**를 지금 띄워 둔다.

1. 시작 메뉴 → **Anaconda Prompt**를 **한 번 더** 클릭 → 창 ②
2. 창 ②에 입력:
   ```
   cd /d 작업폴더
   ```
   새 창은 기본 폴더(`C:\Users\사용자이름`)에서 시작하기 때문이다.
3. 두 창을 화면 왼쪽·오른쪽에 나란히 둔다(창을 선택하고 **Win+←**, **Win+→**).

| 창 | 이제부터 하는 일 |
|---|---|
| **창 ①** | 주피터 실행. 켠 뒤에는 **닫지 않고 그대로** 둔다. |
| **창 ②** | `git add/commit/push`, 데이터 내려받기(`curl`). `git`, `curl`만 쓸 때는 `conda activate`가 필요 없다. |

- 창 ①인지 ②인지 헷갈리면 마지막 줄을 본다. `[I ... NotebookApp]` 같은 주피터 기록이 나오고 있으면 창 ①이다.

---
다음: [03-first-commit.md](03-first-commit.md)
