# 5-2 LLM 훈련하기

> 출처: 공식 예제 `ch05/01_main-chapter-code/ch05.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- 파이토치의 기본 훈련 루프입니다. 에포크마다 모든 훈련 배치에 대해 아래를 반복합니다.

| 순서 | 코드 | 하는 일 |
|---|---|---|
| 1 | `optimizer.zero_grad()` | 이전 배치의 그레이디언트 지우기 |
| 2 | `calc_loss_batch(...)` | 손실 계산 |
| 3 | `loss.backward()` | 그레이디언트 계산 |
| 4 | `optimizer.step()` | 가중치 업데이트 |

- `eval_freq` 스텝마다 훈련·검증 손실을 출력하고, 에포크가 끝날 때마다 샘플 텍스트를 생성해 실력을 확인합니다.
- 데이터가 작아서 10 에포크 뒤에는 훈련 손실은 크게 떨어지지만 검증 손실은 6 근처에 머뭅니다(**과대적합**, 소설을 외워 버림).

## 준비

- 추가 설치 없음(`matplotlib`은 세팅 문서 4장 설치에 포함).
- [chapter01.md](chapter01.md)의 [셀 2]·[셀 3], [chapter03.md](chapter03.md)의 [셀 5](`train_loader`, `val_loader`)·[셀 9](손실 함수)·[셀 10](`device`)을 먼저 실행해야 합니다.
- **CPU에서는 [셀 2]의 훈련이 오래 걸립니다**(컴퓨터 성능에 따라 수 분 ~ 수십 분, 확인 필요). 실행 중에는 셀 왼쪽이 `[*]`로 표시됩니다.

---

## [셀 1] 훈련 함수와 보조 함수

```python
def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                       eval_freq, eval_iter, start_context, tokenizer):
    # 손실과 지금까지 처리한 토큰 수를 추적하기 위해 리스트를 초기화합니다.
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    # 메인 훈련 루프를 시작합니다.
    for epoch in range(num_epochs):
        model.train()  # 모델을 훈련 모드로 설정합니다.

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad() # 이전 배치 반복에서 얻은 손실의 그레이디언트를 초기화합니다.
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward() # 손실의 그레이디언트를 계산합니다.
            optimizer.step() # 손실의 그레이디언트를 사용하여 모델 가중치를 업데이트합니다.
            tokens_seen += input_batch.numel()
            global_step += 1

            # 추가적인 평가 단계
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"에포크 {epoch+1} (Step {global_step:06d}): "
                      f"훈련 손실 {train_loss:.3f}, 검증 손실 {val_loss:.3f}")

        # 각 에포크 후에 샘플 텍스트를 출력합니다.
        generate_and_print_sample(
            model, tokenizer, device, start_context
        )

    return train_losses, val_losses, track_tokens_seen


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model, idx=encoded,
            max_new_tokens=50, context_size=context_size
        )
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(decoded_text.replace("\n", " "))  # 간결한 출력 포맷을 위해
    model.train()
```

| 코드 | 하는 일 |
|---|---|
| `model.train()` | 훈련 모드(드롭아웃 켜짐)로 바꿉니다. |
| `tokens_seen += input_batch.numel()` | 지금까지 본 토큰 수를 셉니다(그래프의 두 번째 x축). |
| `if global_step % eval_freq == 0` | `eval_freq` 스텝마다 손실을 기록하고 출력합니다. |
| `evaluate_model(...)` | 평가 모드로 바꿔 훈련·검증 손실을 `eval_iter`개 배치로 계산한 뒤 훈련 모드로 되돌립니다. |
| `generate_and_print_sample(...)` | 시작 문장 뒤로 토큰 50개를 생성해 한 줄로 출력합니다. |
| `model.pos_emb.weight.shape[0]` | 위치 임베딩 크기(256)로 문맥 길이를 알아냅니다. |

출력 없음.

## [셀 2] 10 에포크 훈련

```python
# 노트:
# 실행 시간을 계산하고 싶다면 다음 주석을 해제하세요.
# import time
# start_time = time.time()

torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)

num_epochs = 10
train_losses, val_losses, tokens_seen = train_model_simple(
    model, train_loader, val_loader, optimizer, device,
    num_epochs=num_epochs, eval_freq=5, eval_iter=5,
    start_context="Every effort moves you", tokenizer=tokenizer
)

# Note:
# 실행 시간을 계산하고 싶다면 다음 주석을 해제하세요.
# end_time = time.time()
# execution_time_minutes = (end_time - start_time) / 60
# print(f"훈련 소요 시간: {execution_time_minutes:.2f}분.")
```

| 코드 | 하는 일 |
|---|---|
| `model = GPTModel(GPT_CONFIG_124M)` | 새 모델을 처음부터 만듭니다. |
| `torch.optim.AdamW(..., lr=0.0004, weight_decay=0.1)` | 학습률 0.0004, 가중치 감쇠 0.1인 AdamW 옵티마이저입니다. |
| `eval_freq=5, eval_iter=5` | 5스텝마다, 배치 5개로 손실을 평가합니다. |
| `# import time` 주석 | 주석을 풀면 훈련 시간을 분 단위로 출력합니다. |

```
에포크 1 (Step 000000): 훈련 손실 9.818, 검증 손실 9.930
에포크 1 (Step 000005): 훈련 손실 8.066, 검증 손실 8.336
Every effort moves you,,,,,,,,,,,,.                                     
에포크 2 (Step 000010): 훈련 손실 6.623, 검증 손실 7.053
에포크 2 (Step 000015): 훈련 손실 6.047, 검증 손실 6.605
Every effort moves you, and,, and,,,,,,, and,.                                   
에포크 3 (Step 000020): 훈련 손실 5.532, 검증 손실 6.507
...
에포크 9 (Step 000080): 훈련 손실 0.858, 검증 손실 6.298
Every effort moves you?"  "Yes--quite insensible to the fact with the last word.    "I looked, and that, and I remember getting off a prodigious phrase about the honour being _mine_--because he's the first
에포크 10 (Step 000085): 훈련 손실 0.627, 검증 손실 6.382
Every effort moves you?"  "Yes--quite insensible to the irony. She wanted him vindicated--and by me!"  He laughed again, and threw back his head to look up at the sketch of the donkey. "There were days when I
```

> 노트북은 GPU 결과입니다. CPU에서는 손실 값과 생성 문장이 조금 다릅니다. 마지막에 **훈련 손실 1 이하, 검증 손실 7 이하**면 정상입니다.

## [셀 3] 손실 그래프

```python
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses):
    fig, ax1 = plt.subplots(figsize=(5, 3))

    # 에포크에 대한 훈련 손실과 검증 손실의 그래프를 그립니다.
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))  # only show integer labels on x-axis

    # 처리한 토큰 수에 대한 두 번째 x 축을 만듭니다.
    ax2 = ax1.twiny()  # y 축을 공유하는 두 번째 x 축을 만듭니다.
    ax2.plot(tokens_seen, train_losses, alpha=0)  # 눈금을 정렬하기 위해 투명한 그래프를 만듭니다.
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()
    plt.savefig("loss-plot.pdf")
    plt.show()

epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)
```

| 코드 | 하는 일 |
|---|---|
| `ax1.plot(...)` | 에포크(아래 x축)에 따른 훈련·검증 손실을 그립니다. |
| `ax1.twiny()` | y축을 공유하는 두 번째 x축(위쪽, 본 토큰 수)을 만듭니다. |
| `alpha=0` | 투명한 선을 그려 위쪽 축 눈금만 맞춥니다. |
| `plt.savefig("loss-plot.pdf")` | 노트북 폴더에 그래프를 PDF로 저장합니다. |
| `torch.linspace(0, num_epochs, len(train_losses))` | 기록한 손실 개수만큼 0~10 사이 에포크 값을 만듭니다. |

> 그래프 1개가 나옵니다. 실행 결과는 직접 확인합니다. 훈련 손실은 계속 내려가고, 검증 손실은 2 에포크쯤부터 6 근처에서 멈춥니다.

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| 훈련이 너무 오래 걸림 | CPU라서 그렇습니다. `num_epochs`를 줄이면 빨라지지만 결과가 문서와 달라집니다. 끝날 때까지 기다리는 것을 권장합니다. |
| 메모리 부족으로 커널이 죽음 | 다른 프로그램을 닫습니다. 그래도 안 되면 5-1-3 [셀 5]의 `batch_size`를 1로 줄입니다(결과는 달라짐). |
| 생성 문장이 소설 문장과 똑같음 | 과대적합으로 소설을 외운 것입니다. 데이터가 아주 작아서 생기는 정상 결과입니다. |
| `NameError: name 'calc_loss_batch' is not defined` | [chapter03.md](chapter03.md)의 [셀 9]를 먼저 실행합니다. |
| 훈련 결과 저장 | 커널을 재시작하면 훈련한 모델이 사라집니다. 5-4에서 파일로 저장하는 방법을 다룹니다. |
