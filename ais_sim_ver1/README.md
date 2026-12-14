# 从 168 位数据到一帧 AIS 信号，再把它收回来

## 当前接收机 · 4Rs

**[打开四倍速接收机离线报告](results/rx4/report.html)** · [配对结果](results/rx4/paired.csv) · [检测与虚警](results/rx4/detection.csv) · [实中频复核](results/rx4/ais_if.csv) · [单帧耗时](results/rx4/timing.csv)

发射与 CIC 输出仍为 8 点/符号，接收入口用 `to_four` 转为 38.4 kHz。默认链路使用 1T 差分自相关、带上限的 CA-CFAR、Mengali–Morelli 估频、已知前缀辅助的前馈分数定时和 4 点联合差分非相干 Viterbi。8 dB 时，5,000 帧配对 PER 从差分峰直接切帧的 15.74% 降至 12.82%。只保留平滑后的每符号末点为 33.60%。50,000 个纯噪声窗口有 35 个触发。

运行以下命令可在 `runs/rx4` 复现本次报告。快速检查可缩小帧数和窗口数。若 PowerShell 禁止脚本且找不到系统 Python，可以在终端逐行使用本机 Codex 运行时。

```powershell
$framework = Get-Content "$env:USERPROFILE\.cache\codex-runtimes\codex-primary-runtime\selected-framework" -TotalCount 1
$python = Join-Path $framework 'dependencies\python\python.exe'
& $python main_rx4.py
& $python main_ais.py --frames 500 --seed 67301 --workers 3 --out runs/rx4
& $python bench_rx4.py runs/rx4
& $python make_rx4_report.py runs/rx4
```

允许执行 PowerShell 脚本时也可一键运行。

```powershell
.\run.ps1 -Rx4 -RealFrames 500 -CompareFrames 5000 -NoiseWindows 50000 -Workers 6
```

`receive` 和 `receive_baseband` 默认 `method="mm", strategy="fine", phase=None, factor=15`。切换 `strategy="peak"` 或 `"integer"` 比较定时，设置 `phase=0..3` 对比单点。旧的八倍速时频搜索对照使用 `method="fft_mm"`。拒检时返回 `check.reason == "no_detection"`，没有位判决。默认 `rx.sync.start` 使用 4Rs 样点，建议通过 `rx.delay_s` 读取秒数。本文下方的学习手册、算法说明和 `results/` 根目录数据保留为旧版对照。

本项目用 Python 和 NumPy 模拟一帧信号从组帧、调制、实中频传输到同步、差分 Viterbi 解调及 CRC 验证的过程。建议先跟着一帧看懂输入输出，再看多帧统计。所有操作都在本地数组上进行，无需射频设备。

**只想看代码时**，从 [main_ais.py](main_ais.py) 的 `demo` 函数开始。**准备讲解 Viterbi 时**，从 [main_experiment.py](main_experiment.py) 和 [ais/teaching.py](ais/teaching.py) 的 `walk_trellis` 开始。**要直接调用收发机时**，看 [ais/link.py](ais/link.py) 的 `transmit` 和 `receive`。

[离线中文手册](学习手册.html) · [算法说明与逐步算例](算法说明.md) · [19 步实中频日志](results/demo_ais.txt) · [分支竞争算例](results/demo_viterbi.txt) · [仿真图表](results/report.html) · [32 条分支](results/trellis.csv)

## 1　第一次运行，先看一帧

解压后进入同时含有 `main_ais.py` 和 `ais` 文件夹的目录。可在该目录打开 PowerShell 或 IDE 终端。需要 Python 3.10 以上版本和 NumPy。随包结果使用 Python 3.12.16 和 NumPy 2.3.5。无需安装 SciPy、Matplotlib 或额外的通信工具箱。

```sh
python --version
python -m pip install -r requirements.txt
python main_ais.py --demo
python main_experiment.py --demo
```

若本机的 python 命令指向 Windows 应用商店，可以直接使用随附启动脚本。它先检查本机 Codex 随附的 Python，找不到时再使用系统命令。也可以给脚本加 `-PythonExe` 指向已安装 NumPy 的解释器。

```powershell
.\run.ps1 -Demo
```

两个演示采用同一个例子，默认种子 42、Es/N₀ 为 8 dB、时延 7.31 ms、频移 −3900 Hz、附加初相 1.7 rad。不要把演示的一帧当成 BER 曲线。如果你只想检查自己的接收模块，可直接读取 [已保存的低速数组](results/demo_ais.npz)。

### 第一个入口会看到什么

| 观察点 | 这个例子的结果 | 先问自己什么 |
|---|---|---|
|01–03　生成载荷和 FCS|168 + 16 = 184 位，填 4 个零后为 188 位|填充零是否会改变 CRC 的输入？|
|04–05　组帧与 NRZI|256 位，起始标志下标 32，结束标志下标 228|为什么填充后整个时隙仍为 256 位？|
|06–08　GMSK|2048 个复样点，33 个高斯系数|幅度几乎不变，信息藏在什么地方？|
|09–12　实中频链路|发射 918398 点，观测 1376256 点，抽取后 3070 点|为什么观测比发送长？|
|13–16　同步|4Rs 粗起点 281，细化至约 280.645 点，估计频偏 −3894.039 Hz|能否直接从第 281 点开始取 1024 点？|
|17–19　解调与验帧|分支表 252×32，验帧 ok，整帧无误位|为什么只有 252 行却能恢复 256 位？|

CRC 只使用填充前的原始数据。每多一个填充位，缓冲区少一个位置。GMSK 的信息在连续相位变化中。接收窗口要容纳未知到达时刻和前后噪声。整数起点会留下小数定时误差，默认用插值修正。最后，前四个上升段电平已经用于确定初态，剩余 252 个逐步判决。

### 第二个入口怎样说明 Viterbi

默认这一帧中，1T 判错 2 个原始数据位，2T 和联合度量均未判错。演示从联合度量的最终回溯路径中选取下标 k=43，打印两条进入状态 11 的候选路径。仅比较当步分支时，分支 27 分数较高。加入此前累计值，分支 11 以 322.95 对 303.21 胜出。

如果使用调试器，可在 `ais/teaching.py` 的 `if low_total >= high_total` 行设置条件断点 `step == 39 and target == 11`。观察 `low_source`、`high_source`、`history`、`low_total` 和 `high_total`。电平下标比表的行下标大 4，原因正是初始状态占据四位。

### 在浏览器中观察路径选择

打开 [Viterbi 逐步演示](results/trellis_demo.html)，页面默认展示 k=43、目标状态 11。用左右按钮切换电平下标，或指定某个状态，观察两条入边各自的历史分、分支分和累计分。“跟随最终路径”会把目标状态切回整帧回溯实际经过的状态。它使用本项目保存的 8 dB 单帧结果，支持离线打开。

要换自己的数据，先执行 `python main_ais.py --demo --snr 10 --out runs`，再执行 `python make_trellis_demo.py runs`。浏览器打开 `runs/trellis_demo.html`。默认导出的分数是联合度量，指定 `--mode 1T` 或 `--mode 2T` 后也可观察对应的网格。

## 2　怎样查看中间信号

演示文件 `demo_ais.txt`、`demo_viterbi.txt` 记录终端讲解，`demo_ais.npz` 保存数组。每次运行的文件默认写入 `runs/`。项目附带的 `results/` 作为对照，只有显式指定 `--out results` 才会覆写相应文件。完整中频长数组在程序中可见，NPZ 只保存用于检查的低速数组。

```python
import numpy as np

# 先执行 python main_ais.py --demo
with np.load("runs/demo_ais.npz") as data:
    for key in data.files:
        print(key, data[key].shape, data[key].dtype)
    print("起始标志", data["frame"][32:40])
    print("结束标志", data["frame"][228:236])  # 仅适用于示例 K=4 的情况
    print("第一个符号的 4 个复点", data["aligned"].reshape(256, -1)[0])
    print("两条分支当步得分", data["scores"][39, [11, 27]])
    print("整帧错误下标", np.flatnonzero(data["frame"] != data["received"]))
```

| NPZ 中的名字 | 默认形状 | 如何理解 |
|---|---|---|
|payload、fcs、stuffed|168、16、184+K|依次是原始数据、校验位、带填充的受保护部分|
|frame、levels|各 256|先是数据位，后是 NRZI 传输电平|
|rect、taps、shaped|2048、33、2048|矩形波、高斯系数、平滑后的瞬时频率控制量|
|base|2048|发送复包络，可用 `np.abs` 看模长，用 `np.unwrap(np.angle(...))` 看连续相位|
|raw、window、aligned|3070、1535、1024|CIC 输出、4Rs 窗口、切帧且补偿频偏后的接收波形|
|mode|标量字符串|该次运行采用的分支度量名称|
|scores|252×32|每行对应一个新电平，每列对应一条分支，尚未加历史分数|
|decided、received|各 256|前者与 levels 比，后者与 frame 比，别混用|

## 3　从演示转到批量仿真

```text
main_ais.py --demo          → 展开一帧，保存讲解日志和中间样点
main_experiment.py --demo   → 同一帧对比三种度量，逐状态检查回溯
main_ais.py                 → 高速实波形，统计每档 BER/PER
main_experiment.py          → 低速等效前端，配对对比三种度量和同步估计
make_report.py runs         → 读取前两个批量入口写出的 CSV 和 JSON
```

小规模练习可先跑两个信噪比。以下四条命令按顺序执行。只跑演示不会产生统计 CSV。

```sh
python -m unittest discover -s tests -v
python main_ais.py --frames 20 --snr 6 10 --workers 2
python main_experiment.py --frames 100 --snr 6 10 --workers 2
python make_report.py runs
```

打开 `runs/report.html` 可离线查看图表。要在新接收机上按原有三种分支度量做八档对比，使用下列三行。两组默认种子分别为 20261213 和 20261214，默认信噪比为 4.5、6、8、9、10、12、15、20 dB。

```sh
python main_ais.py --frames 600 --workers 4 --out runs
python main_experiment.py --frames 5000 --workers 5 --out runs
python make_report.py runs
```

Windows 也可运行 `.\run.ps1` 完成测试、小规模批量仿真和报告生成。内存有限时用 `--workers 1`。每帧根据种子、信噪比和帧号派生随机数流，修改进程数不改变同一帧的随机输入。

## 4　改参数时要注意什么

| 命令行或配置项 | 默认值 | 用途及联动关系 |
|---|---|---|
|`--initial`、`--first`|0、0|分别控制前一电平和训练首位。两端用同一配置，模板和网格初态自动重建|
|`--sps`|8|发射和 CIC 输出的每符号点数。默认接收检测与解调固定为 4 点|
|`--bt`、`--span`|0.4、4|BT 越小通常平滑越强，span 是总跨度。解调器固定 16 状态，较长记忆可能需要扩充模板|
|`--stages`、`--ratio`|3、448|CIC 级数和倍率。降低倍率时，应先检查新实采样率能否容纳中频通带|
|`--if-hz`|7975000|实载波频率，单位 Hz。若靠近零频或奈奎斯特频率，先核对镜像误差|
|`--mode`|joint|实中频入口可选 1T、2T、joint。实验入口固定对比全部三种|
|`--snr`|8 档|这里是每调制符号 Es/N₀，单位 dB。演示只接受一档|
|`--frames`、`--workers`|20 或 100、1|前者是每档的帧数。进程数只控制并行度|
|`--seed`、`--out`|分入口指定、runs|固定随机流和输出目录。不同配置建议写到不同目录，方便交叉比较|
|`Config.rate`、`Config.bandwidth`|9600、25000|符号率和带内噪声总宽度。用 Python 接口调整，单位分别为 Bd、Hz|
|`Config.delay_min/max`、`max_cfo`|0.003、0.0117、4500|实际字段为 delay_min、delay_max、max_cfo。时延用秒，频偏用 Hz|
|`RX_BT`、`RX_SPAN`|0.55、4|在 ais/viterbi.py 中设置接收平滑，模板与收到的 IQ 都会经过它|

修改示例。下列命令切换首位和初态，并看 10 dB 下的 2T 结果。

```sh
python main_ais.py --demo --snr 10 --mode 2T --initial 1 --first 1 --out runs2
```

## 5　以函数方式调用收发机

```python
import numpy as np
from ais import Config, Channel
from ais.frame import generate_payload
from ais.link import transmit, receive
from ais.channel import propagate

rng = np.random.default_rng(42)
cfg = Config(initial=1, first=0)
p = generate_payload(rng)
tx = transmit(p, cfg)
ch = Channel(esn0=12, delay=0.00731, cfo=-3900, phase=1.7)
real_samples = propagate(tx, ch, rng)
rx = receive(real_samples, cfg, mode="joint", method="mm")
print(tx.real_if.shape, rx.delay_s*1e3, rx.sync.cfo, rx.check.reason)
if rx.sync.detected:
    print("256 位中错误的索引", np.flatnonzero(rx.frame != tx.frame))
if rx.check.ok:
    print("原始数据是否一致", np.array_equal(rx.check.payload, p))
```

`tx.frame` 为 256 位，`tx.levels` 为 NRZI 电平，`tx.base` 为 2,048 个复数样点，`tx.envelope` 为插值后的复包络，`tx.real_if` 为实数发射波形。信道使用保留的正交分量完成频移，发射实数波形也参与运算。接收器无需发射副本。时延从接收窗口的第 0 点算起，指向 8 位上升段的第一位。

## 6　按任务查找源码

| 文件 | 用途 |
|---|---|
| [ais/config.py](ais/config.py) | 速率、滤波、训练序列、时延搜索界限及多普勒 |
| [ais/frame.py](ais/frame.py) | 数据生成、FCS、填充、NRZI 和帧解析 |
| [ais/wave.py](ais/wave.py) | 矩形脉冲、高斯成形、MSK、CIC 与上下混频 |
| [ais/channel.py](ais/channel.py) | 实中频信道、带限白噪声、低速等效前端 |
| [ais/sync.py](ais/sync.py) | 模板、联合搜索、差分检测、M&M、局部谱峰及插值 |
| [ais/viterbi.py](ais/viterbi.py) | 网格、路径模板、分支度量、加比选和整帧回溯 |
| [ais/link.py](ais/link.py) | transmit、receive、frontend、receive_baseband、decode |
| [ais/experiment.py](ais/experiment.py) | 按帧配对、误包原因、置信区间、同步统计 |
| [tests/test_ais.py](tests/test_ais.py) | 协议、波形、估计器、穷举对照和端到端测试 |
| [ais/teaching.py](ais/teaching.py) | 单个分支的直接计算、逐状态回溯和历史分数表 |
| [tests/test_teaching.py](tests/test_teaching.py) | 演示和正式接口、逐状态与向量化实现一致性检查 |

## 7　旧版 8 点接收机的历史结果

每档实中频 600 帧，等效链路每档 5,000 帧。两组种子不同。表中 BER 统计 168 个原始数据位，PER 包含缺标志、非法填充、长度异常、CRC 错误和未检出错包。比较列的三种度量共用每帧噪声和同步值。

| Es/N₀ dB | 实中频 BER | 实中频错包 | 实中频 PER | 配对 1T PER | 配对 2T PER | 配对联合 PER |
|---:|---:|---:|---:|---:|---:|---:|
|4.5|0.036419|579/600|96.50%|99.90%|98.90%|96.90%|
|6|0.011498|403/600|67.17%|92.52%|78.02%|67.26%|
|8|0.001448|77/600|12.83%|33.30%|16.82%|12.32%|
|9|0.000357|22/600|3.67%|10.28%|5.00%|3.50%|
|10|9.921e-5|6/600|1.00%|2.44%|0.76%|0.56%|
|12|9.921e-6|1/600|0.17%|0.12%|0/5000|0/5000|
|15|0|0/600|0%|0/5000|0/5000|0/5000|
|20|0|0/600|0%|0/5000|0/5000|0/5000|

8 dB 时配对 BER 分别为 0.004188、0.001832 和 0.001358。联合方案比单独 2T 少错 225 包，比 1T 少错 1,049 包。4.5 dB 的大部分帧虽能正确捕获，仍因数据或标志错误而无法通过验帧。12 dB 的两组结果相差一个错包，不能断言达到零误码。零错包时双侧 95% Wilson 区间的上限为 0.636%（600 帧）和 0.0768%（5,000 帧）。

## 8　怎样读表和排查问题

当前版本新增 `no_detection` 和 `detected`。未检出计为错包，BER 和同步 RMSE 的分母只包含已检出帧。下面的统计说明适用于旧版 8 点数据。

- [ais_if.csv](results/ais_if.csv) 为真实采样率下逐点生成的实中频链路仿真。[compare.csv](results/compare.csv) 为低速等效前端的同帧配对结果。[sync.csv](results/sync.csv) 为同步算法对照。两个 JSON 文件记录运行参数。
- `ber168` 对所有帧按发送端数据所在位置取接收硬判决，以免漏标志和去填充失败的帧从分母消失。这个位置映射只用于计分。若要统计去填充后有效载荷是否完整正确，请看 PER。误码可成对出现，尤其是单个 NRZI 电平错误造成相邻两个数据位翻转时。
- `ber256` 比较整帧，包含已知的前四个初始电平及缓冲区。`start/end/stuff/length/crc/undetected` 按首次失败归类，其和等于 `packet_errors`。标志在固定起点和合法长度内查找，遇到提前出现的伪结束标志也归入 end。缓冲区或训练区单独出错不直接导致 PER。
- `miss` 以时延误差达到 0.5T 为标准，独立于验帧结果。`*_us` 含失锁，`*_locked_us` 仅统计各方法锁定的帧，`*_hz` 包含全部帧，`*_over100` 是频偏绝对误差超过 100 Hz 的帧数。
- 本项目处理一个固定窗口内已知存在的一帧。未给出纯噪声虚警率，未模拟碰撞、多径、采样钟漂移、时变多普勒或硬件量化。与真实设备互通还要统一消息字段位序、幅度包络及缓冲期行为。

### 旧版的核验结果

相同种子和参数下重新仿真 4,800 帧完整实中频和 40,000 帧等效前端。与上一版逐字段对照，ais_if.csv、compare.csv、sync.csv、trellis.csv 均一致。单帧日志和网页仅作讲解，不额外计入这 44,800 帧。

### 按现象定位

| 现象 | 先检查哪一步 |
|---|---|
|窗口比 256T 长|这是预期行为，真正需要 256T 的变量是 aligned|
|收发波形几乎一致，但数据完全不对|先比 levels 和 decided，再比 frame 和 received，检查是否重复了 NRZI 解码|
|时延相差约 8T|核对起点定义。这里从上升段开始，训练首位比它晚 8T|
|频移方向相反|核对下变频、频偏补偿的负号，差分应使用后一个点乘早一个点的共轭|
|验帧返回 start 或 end|检查分数峰、定时和标志区域，先不要去改 CRC|
|验帧返回 stuff 或 length|检查位置和连续 1 的计数。数据与 FCS 边界不应清零计数器|
|验帧返回 crc|若无噪声仍失败，核对反射多项式、初值、FCS 位序和去填充顺序|
|报告找不到 CSV 或 JSON|检查是否两条批量命令都运行到结束、是否指定了同一个输出目录|
|一个信噪比跑完没有错包|看样本数和置信区间。少量帧无法验证极低误包率|

[测试日志](results/tests.txt) 包含协议、波形、同步和教学代码的核验。若修改了某个模块，建议先执行单元测试，再运行两个演示，最后重跑需要的信噪比。
