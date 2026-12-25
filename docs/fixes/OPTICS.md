# 多光源频移与 TCC 缓存

## Abbe

原版先求频率模长再减去光源模长，同半径的不同方向会产生相同光瞳。
新增的可选模式先做二维向量差，再按距离筛选圆形光瞳。光源在离散圆内等权取样。
仅中心光源时两种算法一致。多光源下不应要求新旧结果一致。

    model = Abbe(canvas=2048, pixel=1, sigma=0.1, source_chunk=3)

source_chunk 是每次处理的光源点数，设置后取代 parallel 控制。省略则保留旧行为。
分块限制一次 FFT 的尺寸，反向传播仍可能保留所有分块的中间量。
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

    python -m unittest test_optics test_abbe_vjp test_hopkins_batch test_bench_summary
    python check_optics.py

RTX 4060 Laptop 上 M1_test1 的九光源 Abbe 分块 1、3、8 输出及梯度通过容差检查。
Hopkins 两次构造耗时分别为 13.7690 秒及 0.0233 秒，输出和梯度完全一致。
只测了同一进程内的一对构造调用，耗时不代表完整仿真速度。
