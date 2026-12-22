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
model = nn.Linear(3, 1) # input 3 -> output 1
print(f"\nmodel parameters before moving: {next(model.parameters()).device}")

model.to(device) # move the model itself to the GPU
print(f"model parameters after moving: {next(model.parameters()).device}")

# 5. compute (data and model must both be on the GPU)
try:
    output = model(input_data)
    print(f"\nresult (output):\n{output}")
    print(f"result device: {output.device}")
except RuntimeError as e:
    print(f"error: {e}")

# 6. bring the result back to the CPU (needed for NumPy conversion etc.)
result_cpu = output.cpu()
print(f"\ndevice after moving back to CPU: {result_cpu.device}")