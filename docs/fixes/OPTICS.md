# 光源方向为什么重要？什么时候该缓存？

这里有两个独立的选择。第一个改变成像的计算方法，第二个减少重复准备工作。

| 目的 | 选项 | 要注意什么 |
|---|---|---|
| 区分从左侧和上方照来的光 | Abbe 设置 `source_chunk` | 会切换到二维频移算法。数值表示每组光源点数 |
| 反复新建相同的旧版 Hopkins 模型 | `cache_tcc=True` | 只省下重复初始化时间，同一模型反复调用本来就会复用 |
| 让 Hopkins 也使用圆形多点光源 | `circular_source=True` | 见[圆形光源对照](CIRCULAR.md)，磁盘缓存参数是 `tcc_dir` |

光瞳决定能通过光学系统的空间频率。TCC 是 Hopkins 模型描述不同频率如何共同影响成像的一组系数。SVD 是把这些信息分解成可分别计算的模式的方法。

以下是 Python 片段。先执行 `from pylitho import Abbe, Hopkins`。

## Abbe

原版先求频率模长再减去光源模长，同半径的不同方向会产生相同光瞳。
新增的可选模式先做二维向量差，再按距离筛选圆形光瞳。光源在离散圆内等权取样。
仅中心光源时两种算法一致。多光源下不应要求新旧结果一致。

    model = Abbe(canvas=2048, pixel=1, sigma=0.1, source_chunk=3)

source_chunk 是每次处理的光源点数，设置后取代 parallel 控制。省略则保留旧行为。
分块限制同时处理的光源数量，每张图的傅里叶变换（FFT）分辨率不变，反向传播仍可能保留所有分块的中间量。
仅验证了实值输入，未校准具体工艺。参考测试使用五个方向采样点（含中心），
独立构造移位圆盘，并通过 NumPy FFT 比对。另有离焦梯度检查。

## Hopkins

    model = Hopkins(canvas=2048, pixel=1, cache_tcc=True)
    Hopkins.clear_tcc_cache()

进程内只保存最近一组参数的 CPU TCC。键包括 pixel、canvas、NA、波长和有序焦平面。
原版 Hopkins 只取中心光源，不使用 sigma，本次没有改变这个限制。
缓存复用首次随机 SVD 的结果。每个实例取得独立副本，增加主存占用。
同一实例反复模拟本来就无需重算 TCC。跨进程、重启或首次构造均不能命中。

## 验证

在仓库根目录运行。第一条是 CPU 测试，末尾应显示 OK。第二条需要 CUDA 显卡。比较构造耗时前，先确认图像与梯度检查通过。

    python -m unittest test_optics test_abbe_vjp test_hopkins_batch test_bench_summary
    python check_optics.py

RTX 4060 Laptop 上 M1_test1 的九光源 Abbe 分块 1、3、8 输出及梯度通过容差检查。
Hopkins 两次构造耗时分别为 13.7690 秒及 0.0233 秒，输出和梯度完全一致。
只测了同一进程内的一对构造调用，耗时不代表完整仿真速度。


[返回中文目录](../README.md)
