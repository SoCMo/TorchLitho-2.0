# 圆形光源 Hopkins 的紧凑频率网格

当光学系统只传递少量低频分量时，每个相干模式都在全图上求光场会产生大量重复工作。
启用 `compact_fft=True` 后，各模式在较小的网格上计算光强。每个焦面先合并光强，
再把结果还原到原始分辨率。输入掩模仍在完整网格上做傅里叶变换。

```python
from pylitho import Hopkins

model = Hopkins(2048, 1, sigma=.1, circular_source=True, mode_chunk=2,
                compact_fft=True, cache_device=True)
print(model.circular.fft_side)  # 64
```

默认关闭。仅适用于圆形光源 Hopkins。设备缓存可单独关闭。若有效频率接近全图范围，
代码自动使用原网格。模式较少时额外的频率转换可能抵消收益，建议在目标设备上对照。

## 为什么小网格能保留原始分辨率

若每个轴上光场的有效频率在 [−r, r]，光强由光场与其共轭相乘得到，差频范围可达
[−2r, 2r]。因此每轴至少需要 4r+1 个点。实现选取满足这个条件的最小二次幂 k，
若 k 不小于原图边长 n 则直接使用 n。只在频率索引之间映射，不裁切版图或丢弃额外模式。

使用 PyTorch 默认归一化时，k×k 逆变换的光场振幅是对应全图采样的 (n/k)² 倍。
对光强做正变换后，将频谱乘 (k/n)²，再按正负频率填回 n×n 网格并逆变换。
测试覆盖干涉产生的倍频、奇偶尺寸、单一直流分量、全图回退、批量、多焦面和重计算。

## 单卡实测

RTX 4060 Laptop，PyTorch 2.0.1+cu118，FP32，ICCAD M1_test1，2048×2048，
batch 1，分块 2。两边均开启设备缓存。每组预热 3 次，测 5 次，交替执行 6 组，
共 30 次同步计时取中位数。不计初始化和版图读取。基线为同一圆形 Hopkins 的全网格路径。

| sigma / 模式 | 网格边长 | 仅前向 ms（全图 → 紧凑） | 前向与反向 ms（全图 → 紧凑） | 含反向加速比 | 含反向峰值 MiB |
|---|---:|---:|---:|---:|---:|
| 0.05 / 1 | 64 | 3.298 → 2.637 | 8.749 → 7.591 | 1.15× | 224 → 192 |
| 0.10 / 9 | 64 | 22.721 → 2.553 | 56.356 → 8.870 | 6.35× | 656 → 193 |
| 0.20 / 25 | 128 | 61.861 → 3.941 | 151.969 → 14.128 | 10.76× | 1424 → 197 |

在 [20 步 ILT 对照](ILT.md) 中，sigma 为 0.1，三个焦面各三个剂量，设备缓存保持关闭。
两张版图的 Hopkins 单步中位耗时分别从 185.12 降到 41.49 ms、178.83 降到 41.92 ms。
峰值均从 672 降到 240 MiB。损失轨迹和最终掩模通过脚本检查。上述结果不代表其他硬件的速度。

## 复测

从仓库根目录运行。后两份 JSON 需要使用未占用的文件名。ILT 开关仅改变 Hopkins 路径。

    python -m unittest test_compact_fft
    python check_compact_fft.py
    python check_reference.py --device cuda
    python check_reference.py --device cuda --cases 1 --focus 0 --sigma 0.2
    python check_ilt.py --output full.json
    python check_ilt.py --compact-fft --output compact.json
    python compare_ilt_runs.py full.json compact.json

与[独立 FP64 参考](REFERENCE.md)比较，sigma 0.1 的两版图、两焦面中，
紧凑路径的光强和梯度最大相对峰值误差分别为 8.497e-7 和 8.702e-7。
sigma 0.2 的第一张版图、零离焦下分别为 1.209e-6 和 1.056e-6，均低于 2e-5。

吞吐量测试可用以下命令。多卡运行先确认[设备拓扑](A800.md)，保持两次用卡顺序一致。

    python bench_scale.py --model Hopkins --cache-device --backward --rounds 20
    python bench_scale.py --model Hopkins --cache-device --compact-fft --backward --rounds 20

[返回中文目录](../README.md)
