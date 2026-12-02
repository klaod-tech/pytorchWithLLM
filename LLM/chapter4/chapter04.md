# 4-4 숏컷 연결 추가하기

> 출처: 공식 예제 `ch04/01_main-chapter-code/ch04.ipynb` (코드는 노트북 그대로)

## 개념 (짧게)

- **숏컷 연결**(스킵 연결, 잔차 연결): 층의 출력에 그 층의 **입력을 더해** 다음 층으로 넘깁니다(`x = x + layer(x)`).
- 그레이디언트가 층을 건너뛰는 지름길이 생겨서, 깊은 신경망에서 앞쪽 층의 그레이디언트가 사라지는 문제(**그레이디언트 소실**)를 줄입니다.
- 이 절은 5층짜리 작은 신경망으로 숏컷이 있을 때와 없을 때의 그레이디언트 크기를 비교합니다.

## 준비

- 추가 설치 없음.
- [chapter03.md](chapter03.md)의 [셀 1](`GELU`)을 먼저 실행해야 합니다.

---

## [셀 1] 예제 신경망과 그레이디언트 출력 함수

```python
class ExampleDeepNeuralNetwork(nn.Module):
    def __init__(self, layer_sizes, use_shortcut):
        super().__init__()
        self.use_shortcut = use_shortcut
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(layer_sizes[0], layer_sizes[1]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[1], layer_sizes[2]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[2], layer_sizes[3]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[3], layer_sizes[4]), GELU()),
            nn.Sequential(nn.Linear(layer_sizes[4], layer_sizes[5]), GELU())
        ])

    def forward(self, x):
        for layer in self.layers:
            # 현재 층의 출력을 계산합니다.
            layer_output = layer(x)
            # 숏컷 연결을 적용할 수 있는지 확인합니다.
            if self.use_shortcut and x.shape == layer_output.shape:
                x = x + layer_output
            else:
                x = layer_output
        return x


def print_gradients(model, x):
    # 정방향 계산
    output = model(x)
    target = torch.tensor([[0.]])

    # 타깃과 출력의 가까운 정도를 기반으로 손실을 계산합니다.
    loss = nn.MSELoss()
    loss = loss(output, target)

    # 그레이디언트를 계산하기 위한 역전파
    loss.backward()

    for name, param in model.named_parameters():
        if 'weight' in name:
            # 가중치의 그레이디언트의 평균 절댓값을 출력합니다.
            print(f"{name}의 평균 그레이디언트는 {param.grad.abs().mean().item()}입니다.")
```

| 코드 | 하는 일 |
|---|---|
| `nn.ModuleList([...])` | 선형 층 + GELU 묶음 5개를 등록합니다. |
| `if self.use_shortcut and x.shape == layer_output.shape` | 숏컷을 켰고 입출력 모양이 같을 때만 입력을 더합니다. 마지막 층(3 → 1)은 모양이 달라 더하지 않습니다. |
| `nn.MSELoss()` | 출력과 타깃(0)의 평균 제곱 오차를 손실로 씁니다. |
| `loss.backward()` | 역전파로 모든 가중치의 그레이디언트를 계산합니다. |
| `param.grad.abs().mean().item()` | 가중치 그레이디언트의 평균 절댓값을 숫자로 꺼냅니다. |

출력 없음.

## [셀 2] 숏컷 연결이 없을 때

```python
layer_sizes = [3, 3, 3, 3, 3, 1]

sample_input = torch.tensor([[1., 0., -1.]])

torch.manual_seed(123)
model_without_shortcut = ExampleDeepNeuralNetwork(
    layer_sizes, use_shortcut=False
)
print_gradients(model_without_shortcut, sample_input)
```

| 코드 | 하는 일 |
|---|---|
| `layer_sizes = [3, 3, 3, 3, 3, 1]` | 입력 3 → 3 → 3 → 3 → 3 → 출력 1인 5층 신경망입니다. |
| `use_shortcut=False` | 숏컷 없이 만듭니다. |

```
layers.0.0.weight의 평균 그레이디언트는 0.00020173584925942123입니다.
layers.1.0.weight의 평균 그레이디언트는 0.00012011159560643137입니다.
layers.2.0.weight의 평균 그레이디언트는 0.0007152040489017963입니다.
layers.3.0.weight의 평균 그레이디언트는 0.0013988736318424344입니다.
layers.4.0.weight의 평균 그레이디언트는 0.005049645435065031입니다.
```

> 앞쪽 층(layers.0)으로 갈수록 그레이디언트가 아주 작아집니다.

## [셀 3] 숏컷 연결이 있을 때

```python
torch.manual_seed(123)
model_with_shortcut = ExampleDeepNeuralNetwork(
    layer_sizes, use_shortcut=True
)
print_gradients(model_with_shortcut, sample_input)
```

| 코드 | 하는 일 |
|---|---|
| `use_shortcut=True` | 같은 시드로 같은 가중치를 만들고 숏컷만 켭니다. |

```
layers.0.0.weight의 평균 그레이디언트는 0.22169792652130127입니다.
layers.1.0.weight의 평균 그레이디언트는 0.20694108307361603입니다.
layers.2.0.weight의 평균 그레이디언트는 0.3289699852466583입니다.
layers.3.0.weight의 평균 그레이디언트는 0.2665732204914093입니다.
layers.4.0.weight의 평균 그레이디언트는 1.3258541822433472입니다.
```

> 앞쪽 층에서도 그레이디언트가 줄어들지 않습니다.

---

## 헷갈리기 쉬운 점 / 실행 오류 대처

| 상황 | 설명 |
|---|---|
| `NameError: name 'GELU' is not defined` | [chapter03.md](chapter03.md)의 [셀 1]을 먼저 실행합니다. |
| 소수점 뒷자리가 조금 다름 | 컴퓨터(CPU 종류)에 따라 마지막 몇 자리가 다를 수 있습니다. 크기 비교 경향만 같으면 됩니다. |
| 이름이 `layers.0.0.weight`인 이유 | `layers`의 0번 `Sequential` 안의 0번 모듈(`Linear`)의 가중치라는 뜻입니다. |
