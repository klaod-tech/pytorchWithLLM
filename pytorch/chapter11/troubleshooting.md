# 11장 오류와 해결 모음

문서별로 정리했다. 각 문서 맨 위의 "막히면" 링크로 들어온다.

## 01-kmeans.md (11-2-1 K-평균 군집화 (파이토치))

| 상황 | 설명 |
|---|---|
| `No module named 'kmeans_pytorch'` | [셀 0] 후 Kernel → Restart. PyPI 이름은 `kmeans-pytorch`(하이픈), 불러올 때는 `kmeans_pytorch`(밑줄)다. |
| 군집 번호가 책과 다름 | 시작 중심을 무작위로 골라서다. 번호 자체에는 뜻이 없다. |
| [셀 7] `fit(data)`에 True/False 열 | 판다스 2.x의 `get_dummies`가 True/False를 만든다. 스케일러가 숫자로 바꿔 처리한다. |

## 02-gmm.md (11-2-2 가우시안 혼합 모델)

- 평균·공분산 숫자가 조금 다르거나 두 군집 순서가 바뀔 수 있다. 시작 값이 무작위라서다.

## 03-som.md (11-2-3 자기 조직화 지도 (SOM))

| 상황 | 설명 |
|---|---|
| [셀 3] `FutureWarning: elementwise comparison failed` | 숫자 배열을 문자와 비교해서 나는 경고다. 공식 노트북에도 나온다. 결과에는 문제없다. |
| 그림 배치가 책과 다름 | 시작 가중치가 무작위라서다. |
