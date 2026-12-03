# 2장 오류와 해결 모음

문서별로 정리했다. 각 문서 맨 위의 "막히면" 링크로 들어온다.

## 01-tensor.md (2-2-1 텐서 다루기)

- `view`로 바꾸기 전과 후의 **전체 원소 수가 같아야** 한다. 원소가 4개이면 `view(3, 1)`은 오류가 난다.
- `-1`은 한 번만 쓸 수 있다.

## 02-data.md (2-2-2 데이터 준비)

- `class2.csv`는 공식 저장소의 2장 폴더에는 없고 **`chap09/data/class2.csv`**(또는 `chap10/data/`)에 있다. 내려받아 노트북과 같은 폴더에 두고 경로를 `'class2.csv'`로 바꾼다.
- 이 파일의 열은 `id, tissue, class, class2, x, y, r`이고, x·y 열에 빈 값(NaN)이 있다. 그래서 텐서에도 `nan`이 섞여 나오는데, 오류는 아니다.
- 열 이름(`'x'`, `'y'`)은 CSV 첫 줄의 열 이름과 똑같아야 한다.

## 03-model.md (2-2-3 모델 정의)

- `model.forward(x)`를 직접 부르지 않고 `model(x)`로 호출한다.

## 04-evaluate.md (2-2-6 모델 평가)

- `metric(preds, target)`은 **해당 배치만의** 정확도이고, `metric.compute()`는 **전체 누적** 정확도이다.
- 다음 에포크에서 새로 계산하려면 `metric.reset()`으로 쌓인 값을 지운다.
- `UserWarning: pkg_resources is deprecated as an API` (빨간 상자): torchmetrics 0.10이 옛 기능(`pkg_resources`)을 쓴다는 **경고**일 뿐이다. 아래에 `tensor(0.xxxx)`가 나오면 정상이다. 2-2-7에서 `setuptools==59.5.0`을 설치하면 이 경고도 사라진다.

## 05-tensorboard.md (2-2-7 훈련 과정 모니터링)

- `zero_grad → backward → step` 순서는 2-2-5(모델 훈련)에서 설명한 순서와 같다.
- 셀 2를 실행할 때 `module 'distutils' has no attribute 'version'` 오류가 나면, 파이토치 1.9와 최신 setuptools가 맞지 않아서 생기는 문제로 알려져 있다. `pip install setuptools==59.5.0`으로 설치한 뒤 Kernel → Restart를 해 본다. 이 방법이 이 PC 환경에서도 통하는지는 **확인 필요**하다.
- 위 코드는 배치마다 같은 epoch 번호로 기록해서 한 epoch에 점이 여러 개 찍힌다. 책 코드도 같은지는 **확인 필요**하다.

## 06-car-evaluation.md (2-4 파이토치 코드 맛보기)

| 상황 | 설명 |
|---|---|
| `FileNotFoundError` | CSV 경로가 틀렸다. 노트북과 같은 폴더에 두었다면 `pd.read_csv('car_evaluation.csv')`로 바꾼다. |
| 정확도가 약 0.75에서 크게 오르지 않음 | 책 코드 그대로의 결과이다. [셀 9]에서 원-핫 결과를 `flatten()`해 6912개로 편 뒤, [셀 11]에서 앞의 1728개 기준으로 잘라 쓰기 때문에 정답이 입력 행과 맞지 않는다(0과 1만 남음). 혼동 행렬이 2×2로 나오는 이유도 이것이다. |
| 위 문제를 고쳐 보고 싶을 때 (책에 없음) | [셀 9]를 `outputs = torch.tensor(dataset.output.astype('category').cat.codes.values, dtype=torch.int64)`로 바꾸면 행마다 등급 번호(0~3) 하나가 정답이 된다. 이렇게 하면 결과가 책과 달라진다. |
| [셀 20]에서 `np.argmax` 오류 | 텐서를 넘파이 배열로 바꿔서 넣는다: `y_val = np.argmax(y_val.cpu().numpy(), axis=1)` (공식 Colab 노트북 방식) |
| `print(model)` 때 DeprecationWarning | 공식 노트북에도 나오는 경고이고, 실행에는 문제가 없다. |
