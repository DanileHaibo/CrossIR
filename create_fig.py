import numpy as np
import matplotlib.pyplot as plt

# 设置波长范围 (300nm 到 1100nm)
wavelength = np.linspace(300, 1100, 800)

# 1. 模拟人眼视觉灵敏度曲线 V(lambda) - 峰值在 555nm 的高斯分布
# 在 700nm 处基本降为 0
human_eye = np.exp(-0.5 * ((wavelength - 555) / 45)**2)
human_eye[wavelength > 720] = 0  # 强制长波截止

# 2. 模拟典型 CMOS 传感器的量子效率 (QE) 曲线
# CMOS 在可见光有高峰，但在 700-1000nm 仍有显著响应 (Silicon base response)
cmos_qe = 0.8 * np.exp(-0.5 * ((wavelength - 500) / 150)**2) + \
          0.3 * np.exp(-0.5 * ((wavelength - 850) / 200)**2)

# 绘图
plt.figure(figsize=(10, 6), dpi=120)

# 绘制曲线
plt.plot(wavelength, human_eye, color='forestgreen', label='Human Eye Sensitivity $V(\lambda)$', linewidth=2.5)
plt.plot(wavelength, cmos_qe, color='royalblue', label='CMOS Sensor Quantum Efficiency', linewidth=2.5, linestyle='--')

# 高亮不可见攻击区域 (700nm - 1100nm)
plt.fill_between(wavelength, 0, 1, where=(wavelength >= 700), color='purple', alpha=0.15, label='Invisible IR Attack Zone')
plt.text(880, 0.45, 'Invisible to Human\nActive for Sensor', color='purple', fontweight='bold', ha='center')

# 标注目标攻击波长 (850nm 和 940nm)
plt.axvline(x=850, color='red', linestyle=':', alpha=0.7)
plt.axvline(x=940, color='red', linestyle=':', alpha=0.7)
plt.text(850, 0.92, 'Target IR Attack $\lambda$ (850/940nm)', color='red', rotation=0, ha='center', fontsize=9)

# 设置坐标轴
plt.xlim(300, 1100)
plt.ylim(0, 1.05)
plt.xlabel('Wavelength ($\lambda$) [nm]', fontsize=12)
plt.ylabel('Normalized Sensitivity / Quantum Efficiency', fontsize=12)
plt.title('Spectral Contrast: Human Vision vs. CMOS Sensor', fontsize=14, pad=15)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='upper right')

plt.tight_layout()
plt.show()