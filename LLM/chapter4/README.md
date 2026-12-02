# 4장 밑바닥부터 GPT 모델 구현하기

실습 코드가 있는 절만 정리했습니다. 설치는 [세팅 문서](../setting/llm-setup.md)를 보세요.

| 파일 | 절 | 코드 출처 | 추가 설치 |
|---|---|---|---|
| [chapter01.md](chapter01.md) | 4-1 구조 구현하기 | 공식 노트북 그대로 | matplotlib (세팅 문서 4장 설치) |
| [chapter02.md](chapter02.md) | 4-2 층 정규화로 활성화 정규화하기 | 공식 노트북 그대로 | 없음 |
| [chapter03.md](chapter03.md) | 4-3 GELU 활성화 함수를 사용하는 피드 포워드 네트워크 구현하기 | 공식 노트북 그대로 | 없음 |
| [chapter04.md](chapter04.md) | 4-4 숏컷 연결 추가하기 | 공식 노트북 그대로 | 없음 |
| [chapter05.md](chapter05.md) | 4-5 어텐션과 선형 층을 트랜스포머 블록에 연결하기 | 공식 노트북 그대로 | 없음 |
| [chapter06.md](chapter06.md) | 4-6 GPT 모델 만들기 | 공식 노트북 그대로 | 없음 |
| [chapter07.md](chapter07.md) | 4-7 텍스트 생성하기 | 공식 노트북 그대로 | 없음 |

**만들지 않은 절**

| 절 | 이유 |
|---|---|
| 장 끝 요약 (책의 절 번호 확인 필요) | 코드가 없습니다. |

**옮기지 않은 노트북 셀**

| 셀 | 이유 |
|---|---|
| `!wget https://bit.ly/43BW1j3 -O previous_chapters.py` (4-5) | 예제 폴더에 파일이 이미 있고, 윈도에는 `wget`이 없습니다. |

**순서 주의**

- 4장 전체를 노트북 **하나**에 chapter01 → chapter07 순서대로 옮겨 적는 것을 전제로 했습니다. 뒤 절이 `GPT_CONFIG_124M`, `batch`, `tokenizer`, `LayerNorm`, `GELU`, `FeedForward`, `TransformerBlock`, `model`을 씁니다.
- 4-2 [셀 4]의 `torch.set_printoptions(sci_mode=False)`는 이후 모든 출력에 적용됩니다.

데이터·가중치 파일: 필요 없음. 노트북은 `ch04/01_main-chapter-code/` 폴더에 만듭니다(같은 폴더의 `previous_chapters.py`를 불러옴).
