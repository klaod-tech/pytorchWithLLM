# 03. 주피터 켜고 설치 확인 → 첫 실습 커밋 (처음 한 번만)

> 주피터에서 설치 확인 노트북을 만들고 커밋·푸시까지 해서, 설치 → 폴더 → git → 주피터 → 푸시가 모두 되는지 한 번에 확인한다.
> 창 ①, 브라우저, 창 ②를 오가며 진행한다.

---

## 1. 주피터 켜기 (창 ①)
```
conda activate 가상환경이름
cd /d 작업폴더
jupyter notebook
```
- 반드시 `cd /d 작업폴더`를 한 다음 켠다. 그래야 노트북이 깃 폴더 안에 저장된다.
- 브라우저에 주피터가 열리면 창 ①은 그대로 둔다.
- `cd /d`에서 `지정된 경로를 찾을 수 없습니다`가 나오면: 폴더 이름만 써서(전체 경로가 아니라서) 지금 폴더 **안에서** 같은 이름을 찾은 것이다. 프롬프트가 이미 `작업폴더>`이면 이 줄은 건너뛰고 `jupyter notebook`을 실행한다.

## 2. 설치 확인 노트북 (브라우저)
1. 주피터 **Home** 화면 오른쪽 위 **New ▾ → Notebook** → 커널 선택 창에서 **가상환경이름** → **Select** (예전 `torch_book`과 헷갈리지 않게 주의)
2. 위쪽 `Untitled`를 클릭해서 제목을 `00_check`로 바꾼다.
3. 아래 코드를 입력하고 **Shift+Enter**
4. **Ctrl+S**로 저장

```python
import torch, torchvision, numpy, pandas, matplotlib, seaborn, sklearn
print(torch.__version__, torchvision.__version__, numpy.__version__)
```
결과:
```
1.9.0+cpu 0.10.0+cpu 1.26.4
```
- `ModuleNotFoundError`가 나면 오른쪽 위 커널 이름이 `가상환경이름`인지 확인한다(Kernel → Change Kernel).

## 3. 첫 실습 커밋 (창 ②)
```
git add .
git commit -m "설치 확인"
git push
```
- 깃허브 저장소를 새로고침해서 `00_check.ipynb`가 보이면 **세팅이 모두 끝난 것이다.**
- `nothing to commit`이 나오면 노트북을 Ctrl+S로 저장했는지 확인한다.

---
다음: [04-class-routine.md](04-class-routine.md)
