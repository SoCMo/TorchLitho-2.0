# 如何让 Abbe 和 Hopkins 在同样的光照下比较？

Abbe 逐个计算光源点再合并。Hopkins 先把光学作用拆成若干模式，再合并各模式的成像贡献。两种方法要对照，先让它们使用相同的照明范围、焦面、掩模和采样间距。仅给两边传一样的 sigma 还不够。

## 第一步　选对两个模型

原版 Hopkins 使用中心点光源。为保留旧结果，只有显式设置 circular_source=True 时才使用新模型。

    from pylitho import Abbe, Hopkins
    a = Abbe(2048, 1, sigma=.1, source_chunk=2)
    h = Hopkins(2048, 1, sigma=.1, circular_source=True, mode_chunk=2,
                tcc_dir="./modes")

上例的 2048 是画布边长，1 是像素间距，单位均为纳米。两个 2 分别指每次处理两个光源点、两个模式。两边的分组大小不必相同。

## 第二步　确认输入和输出形状

H 和 W 分别表示高度和宽度，B 是掩模张数，1 是单通道，F 是焦面数。例如设 `defocus=[0, 30]`，一张二维掩模得到两张图，形状是 `[2,H,W]`。一批三张单通道掩模得到 `[3,2,H,W]`。详见[边界和形状修复](REVIEW.md)。

## 原理和缓存（可跳过）

新路径接受 HW 或 B1HW 实值掩模。sigma 在 0 到 1 之间，圆内采样点等权。
按焦平面分别构造平移光瞳，每行除以光源数的平方根得到矩阵 A。
若 A = U S Vᴴ，左侧酉变换保持各像素的场强总和，因此直接使用 S Vᴴ 作为相干模式。
只存储有效频率，按浮点精度剔除数值零奇异值。避免显式构造完整的四维 TCC。
大规模分解有尺寸限制，可改用分块 Abbe。反向传播仍需保存中间量。

tcc_dir 可省略。磁盘缓存按版本、尺寸、像素、sigma、NA、波长和焦平面分开，
使用不含 pickle 的 NPZ 和原子替换。请指定可信可写目录，按需清理旧文件。
cache_tcc 和 clear_tcc_cache 仅针对旧算法的进程内缓存。

## 第三步　运行对照

在仓库根目录运行第一条 CPU 测试，再用 CUDA 显卡运行后两条。两次都应输出 PASS。图像误差衡量成像差异，梯度误差衡量调整掩模时的差异。两项都要看。

    python -m unittest test_circular test_optics test_abbe_vjp test_hopkins_batch test_bench_summary
    python check_circular.py --sigma 0.1 --cache ./modes
    python check_circular.py --sigma 0.2 --cache ./modes

RTX 4060 Laptop，M1_test1，2048×2048，FP32，随机上游梯度。
误差为最大绝对差除以 Abbe 参考绝对峰值。

| sigma | 模式数 | 图像误差 | 梯度误差 |
|---|---:|---:|---:|
| 0.1 | 9 | 4.02e-7 | 2.07e-7 |
| 0.2 | 25 | 5.78e-7 | 1.42e-7 |

九模式首次构造 28.2 ms，第二个进程读取缓存 4.6 ms，各测一次。
这些数据只说明相同离散假设下两种算法一致，不能代替工艺标定。


[返回中文目录](../README.md)
