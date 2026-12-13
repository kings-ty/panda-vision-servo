import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
if device.type == 'cuda':
    print(torch.cuda.get_device_name(0))
else:
    print("No CUDA device found")

input_data = torch.randn(5,3)
print(input_data)

input_data = input_data.to(device)
print(input_data.device)
model = nn.Linear(3, 1) # 입력 3 -> 출력 1
print(f"\n이동 전 모델 파라미터 위치: {next(model.parameters()).device}")

model.to(device) # 모델 자체를 GPU로 이동
print(f"이동 후 모델 파라미터 위치: {next(model.parameters()).device}")

# 5. 연산 수행 (데이터와 모델이 모두 GPU에 있어야 함)
try:
    output = model(input_data)
    print(f"\n연산 결과 (출력값):\n{output}")
    print(f"결과 데이터 위치: {output.device}")
except RuntimeError as e:
    print(f"에러 발생: {e}")

# 6. 결과를 다시 CPU로 가져오기 (Numpy 변환 등을 위해 필수)
result_cpu = output.cpu()
print(f"\n다시 CPU로 가져온 데이터 위치: {result_cpu.device}")