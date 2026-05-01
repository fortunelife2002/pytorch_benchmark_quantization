import torch
import torchvision.models as models
import time
import os

# 사전학습된 ResNet-18 로드
model_fp32 = models.resnet18(weights='IMAGENET1K_V1')
model_fp32.eval()

# 모델 크기 측정 함수
def get_model_size(model, name):
    torch.save(model.state_dict(), f"{name}.pth")
    size_mb = os.path.getsize(f"{name}.pth") / (1024*1024)
    os.remove(f"{name}.pth")
    return size_mb

# 추론 속도 측정 함수
def measure_inference_time(model, input_tensor, n_runs=100):
    model.eval()
    for _ in range(10):  # warmup
        _ = model(input_tensor)
    start = time.time()
    with torch.no_grad():
        for _ in range(n_runs):
            _ = model(input_tensor)
    return (time.time() - start) / n_runs * 1000  # ms

dummy_input = torch.randn(1, 3, 224, 224)

print(f"FP32 크기: {get_model_size(model_fp32, 'fp32'):.2f} MB")
print(f"FP32 추론: {measure_inference_time(model_fp32, dummy_input):.2f} ms")

# Dynamic Quantization
model_int8 = torch.quantization.quantize_dynamic(
    model_fp32,
    {torch.nn.Linear, torch.nn.Conv2d},
    dtype=torch.qint8
)

print(f"Dynamic INT8 크기: {get_model_size(model_int8, 'dyn'):.2f} MB")
print(f"Dynamic INT8 추론: {measure_inference_time(model_int8, dummy_input):.2f} ms")

# Static Quantization
from torchvision.models.quantization import resnet18 as q_resnet18

model_static = q_resnet18(weights='IMAGENET1K_V1', quantize=False)
model_static.eval()

model_static.qconfig = torch.quantization.get_default_qconfig('fbgemm')
model_static.fuse_model()
torch.quantization.prepare(model_static, inplace=True)

# Calibration
with torch.no_grad():
    for _ in range(10):
        model_static(dummy_input)

torch.quantization.convert(model_static, inplace=True)

print(f"Static INT8 크기: {get_model_size(model_static, 'static'):.2f} MB")
print(f"Static INT8 추론: {measure_inference_time(model_static, dummy_input):.2f} ms")

# QAT (Quantization Aware Training)
from torchvision.models.quantization import resnet18 as q_resnet18
import torch.optim as optim

model_qat = q_resnet18(weights='IMAGENET1K_V1', quantize=False)
model_qat.train()

model_qat.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')
model_qat.fuse_model(is_qat=True)
torch.quantization.prepare_qat(model_qat, inplace=True)

# 간단한 파인튜닝 (더미 데이터로 5 스텝)
optimizer = optim.SGD(model_qat.parameters(), lr=0.0001)
for _ in range(5):
    output = model_qat(dummy_input)
    loss = output.sum()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# INT8 변환
model_qat.eval()
torch.quantization.convert(model_qat, inplace=True)

print(f"QAT INT8 크기: {get_model_size(model_qat, 'qat'):.2f} MB")
print(f"QAT INT8 추론: {measure_inference_time(model_qat, dummy_input):.2f} ms")