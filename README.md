<p align="center">
  <img src=".assert/torchlitho.png" alt="logo" />
</p>

# TorchLitho 2.0: Ultrafast Differentiable Lithography Simulation Engine

TorchLitho 2.0 is a lightweight and user-friendly lithography simulation engine designed for full-chip scale mask optimization.
It includes two optical models, Abbe and Hopkins, with results that are well-aligned.
This fork uses PyTorch autograd for mask gradients.

[图解仿真原理与加速](docs/OPTICS_WALKTHROUGH.md) · [中文使用指南](docs/README.md) · [运行参数](#运行参数) · [Python API](#python-api) · [性能实测](docs/handoff/COMPACT_FFT.md)

## Install

To set up the project, follow these steps:

1. **Install the required dependencies**
   Ensure that the requirements.txt file is in the current directory, then run the following command:
   
   ```sh
   pip install -r requirements.txt
   ```

2. **Install the TorchLitho 2.0 project**
   Run the following command to install the project:

```sh
python setup.py install
```

## 运行参数

在仓库根目录运行。先用 CPU 检查数学参考模型。性能测试需要 NVIDIA GPU 和支持 CUDA 的 PyTorch。

```bash
python -m unittest test_reference test_compact_fft
python bench_info.py
python bench_scale.py --help
```

### 单卡测速

每个模型各有两条命令，仅改变 FFT 网格大小。可在同一模型内直接对照。

```bash
python bench_scale.py --model Hopkins --sigma 0.1 --chunk 2 --cache-device --backward --rounds 20
python bench_scale.py --model Hopkins --sigma 0.1 --chunk 2 --cache-device --compact-fft --backward --rounds 20
python bench_scale.py --model Abbe --sigma 0.1 --chunk 2 --cache-device --backward --rounds 20
python bench_scale.py --model Abbe --sigma 0.1 --chunk 2 --cache-device --compact-fft --backward --rounds 20
```

每轮处理 8 张 ICCAD 版图，20 轮应看到 `verified=160`。`masks/s` 是总吞吐量，越高越快。
`peakMiB` 是对应设备的 PyTorch 峰值显存。计时不含初始化、预热和自动调优。

### bench_scale.py 参数表

| 参数 | 默认值 | 用途 |
|---|---|---|
| `--model` | `Hopkins` | `Hopkins` 使用圆形光源，`Abbe` 使用二维光源频移 |
| `--sigma` | `0.1` | 光源范围，取 0 到 1。修改它会改变成像条件 |
| `--backward` | 关闭 | 加入损失和掩模梯度计算。省略时仅测前向 |
| `--compact-fft` | 关闭 | 对所选模型缩小中间频率网格，保留全尺寸输出。[原理和对照](docs/handoff/COMPACT_FFT.md) |
| `--chunk` | `2` | 每次处理的光源点或模式数，正整数或 `auto` |
| `--batch` | `1` | 每卡一批处理几张掩模，正整数或 `auto` |
| `--recompute` | 关闭 | 反向时重新计算中间量以降低显存占用 |
| `--memory-fraction` | `0.75` | 自动调优的额外显存预算占可用显存的比例，范围 (0, 1]，试跑可能超出预算 |
| `--cache-device` | 关闭 | 在 GPU 上复用频率坐标或模式数据 |
| `--cache-mib` | `128` | 每卡输入缓存预算，单位 MiB。设为 0 时从主存传输 |
| `--cache DIR` | 无 | Hopkins 在指定目录存取模式文件 |
| `--rounds` | `5` | 重复轮数，正整数 |
| `--gpus` | `1` | 可选 1、2、4、8，每张卡一个进程 |
| `--devices` | 前 N 张可见卡 | 按顺序给出 CUDA 逻辑编号，例如 `0,3,4,6`，数量与 `--gpus` 一致 |
| `--schedule` | `static` | 静态分配，或用 `dynamic` 让空闲卡继续领取任务 |
| `--json-line` | 关闭 | 额外输出以 `RESULT` 开头的 JSON 记录 |

### 多卡运行

多卡并行处理不同掩模。比较两种方案时，保持用卡顺序、批量、光学参数和反向开关一致。

```bash
python bench_scale.py --model Hopkins --gpus 8 --schedule dynamic --compact-fft --backward --rounds 20
python offline_matrix.py --output run1.jsonl
```

`offline_matrix.py` 先逐卡核对图像和梯度，再测两个模型、两种调度策略及可用卡数组合。
默认 `--rounds 20`，必须提供未占用的 `--output` 文件名。它固定使用完整网格，
测试紧凑 FFT 请用 `bench_scale.py`。CUDA 编号与拓扑表编号可能不同。
仅当八张卡分为两组、每组四张且跨组均为 SYS 时，才使用以下自动分组命令。

```bash
nvidia-smi topo -m
python offline_matrix.py --topology --output grouped.jsonl
```

手动指定可见顺序时改用 `--devices`，不能和 `--topology` 同用。[分组与读数说明](docs/handoff/A800.md)

### 正确性与 ILT 回归

```bash
python check_reference.py --device cuda --cases 1 2 --focus 0 30 --sigma 0.1 --dose 1
python check_ilt.py --steps 20 --output full.json
python check_ilt.py --steps 20 --compact-fft --output compact.json
python compare_ilt_runs.py full.json compact.json
```

第一条对照独立 FP64 参考，`--device` 默认 `cpu`，其余示例参数为默认值。
`--cases` 接受 1 至 8 的版图编号，`--focus` 单位为 nm，`--dose` 是正的相对剂量。
后面三条需要 CUDA，使用新的输出文件名。`check_ilt.py` 中的 `--compact-fft` 仅改变 Hopkins，
`--abbe-compact-fft` 仅改变 Abbe。可以同时指定。
[参考模型说明](docs/handoff/REFERENCE.md) · [ILT 结果解读](docs/handoff/ILT.md)

## Python API

以下示例直接运行一次成像并求掩模梯度。使用 CPU 也能运行。

```python
import torch
from pylitho import Hopkins

device = "cuda" if torch.cuda.is_available() else "cpu"
mask = torch.rand(2048, 2048, device=device, requires_grad=True)
model = Hopkins(canvas=2048, pixel=1, sigma=0.1, circular_source=True,
                mode_chunk=2, compact_fft=True, cache_device=True)
image = model(mask)
image.mean().backward()
print(image.shape, mask.grad.shape)
```

**Python 构造函数和测速脚本的默认值不同。** 使用 Abbe 时可将上面的模型替换为
`Abbe(canvas=2048, pixel=1, sigma=0.1, source_chunk=2, compact_fft=True)`，并先执行 `from pylitho import Abbe`。

| 构造参数 | 默认值 | 含义 |
|---|---|---|
| `canvas`、`pixel` | 必填 | 画布边长与采样间距，单位 nm。输入每边为 `canvas // pixel` 个像素，必须整除 |
| `sigma` | `0.05` | 归一化光源半径。旧版中心光源 Hopkins 不使用该参数 |
| `NA`、`wavelength` | `1.35`、`193` | 数值孔径、波长（nm） |
| `defocus` | `None` | 离焦位置列表（nm），例如 `[0, 30, 60]` |
| `batch`、`parallel` | `False` | 旧版 Abbe 批量和光源并行选项。向量 Abbe 通过 `source_chunk` 控制分组 |
| `source_chunk` | `None` | Abbe 设为正整数后启用二维光源频移，可能改变多光源结果 |
| `circular_source`、`mode_chunk` | `False`、`1` | Hopkins 圆形光源开关及每组模式数 |
| `compact_fft` | `False` | Abbe 需设置 `source_chunk`，Hopkins 需设置 `circular_source=True` |
| `cache_device`、`recompute` | `False` | 向量 Abbe 或圆形 Hopkins 的设备缓存、反向重计算 |
| `tcc_dir`、`cache_tcc` | `None`、`False` | 圆形 Hopkins 的磁盘缓存目录、旧版 Hopkins 的进程内缓存开关 |

## Example

The example shows the simulation results of the ICCAD13 benchmark using a canvas size of $2048 \times 2048$ and a pixel size of 1.

<p align="center">
  <img src=".assert/example.png" alt="example" />
</p>

## Citation

If you find this project helpful in your research, please consider citing our paper:

```latex
@MISC{TorchLitho,
  title = {TorchLitho 2.0: Ultrafast Differentiable Lithography Simulation Engine},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/OpenOPC/TorchLitho-Lite}}
}
```

## Fork validation

[中文使用指南](docs/README.md) | [Benchmark](BENCHMARK.md) | [Abbe gradient fix](docs/fixes/ABBE_VJP_REPORT.md) | [Local validation](docs/handoff/VALIDATION.md)

[Independent FP64 reference](docs/handoff/REFERENCE.md) | [Circular Hopkins validation](docs/fixes/CIRCULAR.md) | [Offline multi-GPU runs](docs/handoff/A800.md)
