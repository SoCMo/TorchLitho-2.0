# 如何确认 TorchLitho 在本机运行正常

先检查计算是否正确，再测速度。以下命令在仓库根目录执行。请使用已经装好项目依赖的 Python 环境。基础依赖包括 PyTorch、NumPy、OpenCV、Matplotlib 和 scikit-learn。运行这些测试无需联网。

## 第一步　没有显卡也能做的检查

```bash
python -m unittest test_abbe_vjp test_hopkins_batch test_bench_summary
python -m unittest discover
```

第一条快速检查 Abbe 掩模梯度、Hopkins 批量处理和汇总计算。第二条运行仓库的自动化测试。看到末尾的 `OK` 表示所运行的测试通过。若出现 `FAILED`，先保留失败测试名和第一段报错。若出现 `ModuleNotFoundError`，先确认当前 Python 环境是否装有缺少的模块。

如果修改了光源、光瞳、傅里叶变换或反向传播，请先运行 [独立参考对照](REFERENCE.md)。小尺寸测试已纳入自动化测试，全尺寸对照需单独执行。

## 第二步　有 NVIDIA 显卡时检查实际运行

```bash
python bench_info.py
python benchmark.py --steps 30
python benchmark.py --model Hopkins --batch 2 --steps 10
```

先看环境信息是否符合预期。接着跑默认测试，再让 Hopkins 一批处理两张图。记录 Git 版本、GPU 型号、测试版图、批量大小、最后的汇总行和警告。两条命令参数不同，不能直接拿耗时判断哪种模型更快。

比较不同 GPU 数量的性能时，请参考[单机多 GPU 吞吐量测试](A800.md)。增大光源数量或增加焦面前，先记录峰值显存。

## 哪些结果已经验证

| 版本 | 当时的证据 | 能说明什么 |
|---|---|---|
| `44a22fc` | 7 项 CPU 测试通过，RTX 4060 Laptop、PyTorch 2.0.1+cu118 下两个模型通过 ICCAD 第 1 张版图检查 | 当时的基础计算通过。计时不含 Hopkins 初始化 |
| `f49c3c7` | 69 项测试通过，4060 上两张版图的 20 步 ILT 回归通过，单卡四组各完成 16 个任务 | [光学接口和计时变更](../fixes/REVIEW.md)通过了对应的单卡和模拟测试 |

Abbe 公开接口使用 PyTorch 自动求导。Hopkins 在每个空间平面分别做归一化。旧版测试脚本的缓存和现在公开接口的可选缓存需要分开看，详见 [基准说明](../../BENCHMARK.md) 和 [光学缓存](../fixes/OPTICS.md)。

这些单卡结果无法预测多卡扩展效率，也不能证明量产版图能收敛。

[返回中文目录](../README.md)
