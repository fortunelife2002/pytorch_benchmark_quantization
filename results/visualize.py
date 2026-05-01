import matplotlib.pyplot as plt
import numpy as np

models = ['FP32', 'Dynamic INT8', 'Static INT8', 'QAT INT8']
sizes = [44.66, 43.19, 11.29, 11.29]
times = [25.09, 25.41, 9.42, 9.18]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
colors = ['#e74c3c', '#e67e22', '#2ecc71', '#3498db']

# 모델 크기 비교
bars1 = ax1.bar(models, sizes, color=colors, edgecolor='black', linewidth=0.5)
ax1.set_title('Model Size Comparison', fontsize=14, fontweight='bold')
ax1.set_ylabel('Size (MB)')
ax1.set_ylim(0, 55)
for bar, size in zip(bars1, sizes):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{size:.1f} MB', ha='center', va='bottom', fontweight='bold')

# 추론 속도 비교
bars2 = ax2.bar(models, times, color=colors, edgecolor='black', linewidth=0.5)
ax2.set_title('Inference Time Comparison', fontsize=14, fontweight='bold')
ax2.set_ylabel('Inference Time (ms)')
ax2.set_ylim(0, 35)
for bar, t in zip(bars2, times):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{t:.1f} ms', ha='center', va='bottom', fontweight='bold')

plt.suptitle('PyTorch Quantization Benchmark - ResNet18', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('results/benchmark_results.png', dpi=150, bbox_inches='tight')
print("저장 완료: results/benchmark_results.png")
plt.show()