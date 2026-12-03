# 01. 텐서 다루기 (교재 2-2-1)

> 출처: 출판사 공식 예제 `chap02/python_2장.ipynb` (책 코드와 같음)
> 막히면 [troubleshooting.md](troubleshooting.md)
> ⏱ **이 PC에서 실제로 걸린 시간 (문서 전체)**: 1분 미만 (10초) — 데이터 내려받기 포함. 2026-12-02 측정.

## 📓 노트북 만들기 (창 ②)

```
cd /d C:\Users\301B-00\pytorchLLM\chapter02
if not exist 02_01_tensor.ipynb echo {"cells":[],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"nbformat":4,"nbformat_minor":5}> 02_01_tensor.ipynb
cd ..
```

- 창 ②(Anaconda Prompt)에 세 줄을 한 번에 붙여 넣는다. 빈 노트북 `chapter02\02_01_tensor.ipynb`가 생긴다.
- `if not exist`: 같은 이름의 노트북이 이미 있으면 **만들지 않는다**(적어 둔 셀이 지워지지 않는다).
- 브라우저의 주피터 **Home** 탭 → `chapter02` → `02_01_tensor.ipynb`를 눌러 연다(안 보이면 F5). 이 문서의 셀은 모두 이 노트북에 적는다.
- 커널(오른쪽 위)이 `가상환경이름`이 아니면 **Kernel → Change Kernel**에서 고른다. 주피터를 가상환경에서 켰으므로 `Python 3`도 같은 환경이다.
- 폴더가 없다는 오류가 나면 `chapter02` 폴더를 먼저 만든다.

## 핵심 개념

- **텐서**: 파이토치의 기본 데이터 단위로, 넘파이 배열과 비슷한 다차원 배열이다.
- 텐서를 만들 때 `device`(CPU/GPU)와 `dtype`(자료형)을 지정할 수 있다.
- 넘파이 배열로 바꿀 수 있고, 인덱싱·슬라이싱·연산·모양 변경(`view`)이 가능하다.

---

## [셀 1] 텐서 생성

```python
import torch
print(torch.tensor([[1,2],[3,4]]))
print('------------------------')
#print(torch.tensor([[1,2],[3,4]], device="cuda:0")) #GPU가 없다면 오류가 발생하므로 주석 처리하였습니다.
print('------------------------')
print(torch.tensor([[1,2],[3,4]], dtype=torch.float64))
```

- `torch.tensor([[1,2],[3,4]])`: 2×2 정수 텐서를 만든다.
- `device="cuda:0"`: GPU에 텐서를 만든다. CPU 환경에서는 오류가 나므로 주석 처리된 그대로 둔다.
- `dtype=torch.float64`: 자료형을 64비트 실수로 지정한다.

**▼ 출력값**
```
tensor([[1, 2],
        [3, 4]])
------------------------
------------------------
tensor([[1., 2.],
        [3., 4.]], dtype=torch.float64)
```

## [셀 2] 텐서를 넘파이 배열로 변환

```python
temp = torch.tensor([[1,2],[3,4]])
print(temp.numpy())
print('------------------------')
#temp = torch.tensor([[1,2],[3,4]], device="cuda:0") #GPU가 없다면 오류가 발생하므로 주석 처리하였습니다.
temp = torch.tensor([[1,2],[3,4]], device="cpu:0")
print(temp.to("cpu").numpy())
```

- `temp.numpy()`: CPU 텐서를 넘파이 배열로 바꾼다.
- `device="cpu:0"`: CPU에 텐서를 만든다.
- `temp.to("cpu").numpy()`: GPU 텐서는 바로 `.numpy()`를 쓸 수 없어서 CPU로 옮긴 뒤 바꾼다.

**▼ 출력값**
```
[[1 2]
 [3 4]]
------------------------
[[1 2]
 [3 4]]
```

## [셀 3] 인덱싱과 슬라이싱

```python
temp = torch.FloatTensor([1, 2, 3, 4, 5, 6, 7])
print(temp[0], temp[1], temp[-1])
print('------------------------')
print(temp[2:5], temp[4:-1])
```

- `torch.FloatTensor([...])`: 1차원 실수(float32) 텐서를 만든다.
- `temp[0]`, `temp[-1]`: 첫 번째 값과 마지막 값을 꺼낸다.
- `temp[2:5]`: 인덱스 2부터 4까지 꺼낸다(5는 포함하지 않음).
- `temp[4:-1]`: 인덱스 4부터 마지막 바로 앞까지 꺼낸다.

**▼ 출력값**
```
tensor(1.) tensor(2.) tensor(7.)
------------------------
tensor([3., 4., 5.]) tensor([5., 6.])
```

## [셀 4] 텐서 연산

```python
v = torch.tensor([1, 2, 3])
w = torch.tensor([3, 4, 6])
print(w - v)
```

- `w - v`: 같은 위치의 값끼리 뺀다. 모양이 같아야 한다.

**▼ 출력값**
```
tensor([2, 2, 3])
```

## [셀 5] 텐서 모양 변경 (view)

```python
temp = torch.tensor([
    [1, 2], [3, 4]
])

print(temp.shape)
print('------------------------')
print(temp.view(4,1))
print('------------------------')
print(temp.view(-1))
print('------------------------')
print(temp.view(1, -1))
print('------------------------')
print(temp.view(-1, 1))
```

- `temp.shape`: 모양을 확인한다. 결과는 `torch.Size([2, 2])`이다.
- `temp.view(4,1)`: 4행 1열로 바꾼다.
- `temp.view(-1)`: 1차원으로 편다. `-1`은 "나머지는 알아서 계산"이라는 뜻이다.
- `temp.view(1, -1)`: 1행으로 만들고, 열 수는 자동으로 계산한다.
- `temp.view(-1, 1)`: 1열로 만들고, 행 수는 자동으로 계산한다.

**▼ 출력값**
```
torch.Size([2, 2])
------------------------
tensor([[1],
        [2],
        [3],
        [4]])
------------------------
tensor([1, 2, 3, 4])
------------------------
tensor([[1, 2, 3, 4]])
------------------------
tensor([[1],
        [2],
        [3],
        [4]])
```

---
다음: [02-data.md](02-data.md)
