# 显存不够时，怎样用时间换空间？（SOC-6）

算梯度要用到成像过程中的中间结果。默认把它们留在显存里。打开重计算后，用到时再算一遍，因此显存占用下降，耗时通常增加。

以表中 Abbe 为例，峰值从 720 降到 368 MiB，少用约 49% 的显存，整步从 53.65 增到 76.38 毫秒，多花约 42% 的时间。如果显存够用，先保持关闭。只算图像时也无需打开。

## 如何对照

在仓库根目录用同一张 CUDA 显卡执行前两条命令，文件名要未被占用。比较 off 和 on 两份报告的整步耗时与峰值显存。第三条另测自动选择参数时的吞吐量。

仅对二维 Abbe（source_chunk）和圆形 Hopkins（circular_source=True）使用 recompute=True。
不保存每块的完整光场，反向时利用同一输入重新生成。关闭梯度时跳过重计算。
默认关闭，优先在显存不足时试用。只支持确定性分块，前向至反向之间不要修改光学参数。

    python profile_optics.py --output off.json
    python profile_optics.py --recompute --output on.json
    python bench_scale.py --model Abbe --chunk auto --batch auto --backward --recompute

4060 Laptop 单卡，M1_test1，2048×2048，sigma 0.1，分块 2，FP32，30 步。
时间为含同步的整步中位数，显存为 PyTorch 峰值分配。

| 模型 | 默认 MiB | 重计算 MiB | 默认 ms | 重计算 ms |
|---|---:|---:|---:|---:|
| Abbe | 720 | 368 | 53.65 | 76.38 |
| Hopkins | 592 | 304 | 47.95 | 65.88 |

CPU 双精度验证覆盖两张掩模、两焦面、非整除分块、随机上游权重和有限差分。
GPU 数据用于显存和时间评估，未实测 A800。高显存设备仍应先测默认路径。


[返回中文目录](../README.md)
