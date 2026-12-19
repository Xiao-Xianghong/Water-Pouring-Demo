# PiPER 倒水 Demo · Water Pouring

A demo about pouring water without spilling out the water. Dynamic robotic tasks, time-aware

在 Isaac Sim 里使用 AgileX PiPER 从随机摆位的水瓶向接水容器倒水。机器人靠视觉定位和液位读数决定何时回正。静置后，留在接水容器内的水达到满口容积的 85% 且低于 95% 为通过。

[v3](scene/WaterPouring_v3.usda) 可切换不透明圆柱杯和透明窄口 PET 瓶。[v2](scene/WaterPouring_v2.usda) 保留原来的杯子场景。两版都只用一台斜俯视 RGB-D 相机。

## v3 倒水演示

两段 GIF 均以约 2 倍速循环播放。左侧是 Isaac Sim 仿真，右侧先显示供水瓶分割、主轴、抓取中点和接水口，再切换到液面特写。蓝线表示容积占比的滑动均值，黄线表示动态停止阈值。机械臂回正时，右侧保留触发这一动作的画面。最后显示的静置结果由仿真粒子统计，仅用于验收。

### 不透明圆柱杯

从杯口测量液面深度，按液面高度占有效杯高的比例估算水量。

![PiPER 向不透明水杯倒水，右侧同步显示分割、液面高度、上涨速度和回正判断](docs/media/pouring-cup.gif)

### 透明矿泉水瓶

从瓶身两侧观察液面，结合空瓶轮廓换算容积占比，计入瓶肩和瓶颈收窄的影响。

![PiPER 向透明窄口瓶倒水，右侧同步显示双瓶分割、液面高度、上涨速度和回正判断](docs/media/pouring-bottle.gif)

<details>
<summary>查看原演示</summary>

<img width="960" height="527" alt="Pouring_Water_5x" src="https://github.com/user-attachments/assets/67052e9e-6771-407b-837a-406539813f10" />

</details>

## 准备环境

需要 Linux、NVIDIA CUDA GPU、Isaac Sim 6.1（目录内提供 `python.sh`）、Python 3.10 及其 `venv` 模块、`curl` 和 `tar`。从本项目根目录执行：

```bash
./setup.sh /path/to/isaac-sim
```

脚本下载 PiPER USD、松灵 SDK、Grounding DINO 和 SAM 2，并在项目内安装依赖。首次运行会下载视觉模型和 CUDA 版 PyTorch。上游资产、模型与许可见 [第三方来源](THIRD_PARTY_NOTICES.md)。

## 在 Isaac Sim 里运行 v3

1. 打开 `scene/WaterPouring_v3.usda`，允许本地场景脚本执行。
2. 在停止状态下，从 **Water Pouring Vision | v3** 的 **Receiver** 选择 **Opaque cup** 或 **Clear PET water bottle**。杯子可调总高和内半径，单位为毫米。选瓶时尺寸固定。点 **Apply** 后检查容量，再点 **Play**。
3. 上图显示分割、供水瓶主轴和接水口。下图显示液位读数和回正判断。点 **Stop** 会重新随机摆位，同一窗口内切回杯子时保留之前输入的尺寸。

供水瓶装有 235 mL 水，因此接水瓶采用标称 200 mL 的小瓶。模型高 137 mm，最大外径 54 mm，瓶口内径 22.6 mm，按内腔积分的满口容积约 216.6 mL。静置比例按满口容积计算。空瓶质量 8.5 g，采用独立动态刚体和开口 SDF 碰撞壳，能滑动或翻倒。瓶壁按刚体近似。外形为程序建模，质量参考 [200 mL 矿泉水瓶瓶胚规格](https://www.indiamart.com/proddetail/200ml-empty-mineral-water-pet-bottle-22211201112.html)，尺寸量级参考 [200 mL PET 包装规格](https://www.chemcogroup.com/packaging/household-and-industrial/200ml-standard-bottle/)。

**两种容器共用同一套倾倒动作和回正判断**。出水时，供水瓶口的目标位置在接水口上方 45 mm，水平向桌面中线偏 14 mm。倾角超过 80° 后以约 6°/s 继续倾转，最大倾角 110°。控制器只接收视觉估计的容积占比和时间，窗口中的容器选项用于建模和选择观测方法。

- 不透明圆柱杯从杯口测量深度，液面高度占有效杯高的比例就是容积占比。
- 透明瓶模式分割两只瓶子，以观测到的高度区分较高的供水瓶和较矮的空瓶。用初始深度拟合接水瓶轮廓，再从瓶身两侧相对空瓶图像的颜色变化估计液位，按各高度的截面积换算容积占比。液体需要可辨，瓶身需要可见并基本保持原位。

为排除空底读数，只使用占比达到 25% 的观测。用这些读数拟合上升速度，并将最近 10 次读数的均值与动态阈值比较。阈值取 78% 和「100% 减去按当前速度一秒内上升的比例」中的较小值。例如每秒上升 35 个百分点时，均值达到 65% 就开始回正。窗口保留触发帧，避免回正时供水瓶遮挡接水口。静置验收另用仿真粒子计算。

随机摆位没有按机械臂可达性筛选，抓取前如果提示不可达，可点 **Stop** 重新摆位。

命令行使用 `"$isaac/python.sh" "$PWD/scripts/v3/demo.py" --receiver bottle --seed 1 --gpu 0 --output "$PWD/runs/v3-bottle-1"`。改用 `--receiver cup` 可配合下文的杯子尺寸参数。

## 在 Isaac Sim 里运行 v2

1. 用 **File → Open** 打开 `scene/WaterPouring_v2.usda`。首次打开时允许本地场景脚本执行，再点 **Play**。
2. 在 **Water Pouring Vision** 窗口查看抓前分割、瓶轴、杯口，以及倾倒时的液位和回正触发。**Pause** 暂停本轮。**Stop** 重置并随机摆放下一轮的瓶和杯。Console 中的 `WATER_LAYOUT` 记录随机种子。
3. 在 **Stop** 状态，可修改杯子总高和内半径（mm）后点 **Apply**。杯子的外形和碰撞同步更新。窗口显示杯内有效容积和初始装水量。默认总高 57 mm、内半径 33 mm，杯容积约 184.7 mL，瓶内初始装水 235 mL。Stop 后保留所设尺寸，保存 USD 可跨会话保留。

## 命令行复跑

在项目根目录设置 Isaac Sim 路径，再运行 v2：

```bash
isaac=/path/to/isaac-sim
"$isaac/python.sh" "$PWD/scripts/v2/demo.py" --gpu 0 --seed 1 --output "$PWD/runs/v2-seed1"
```

支持 `--dry` 空瓶测试和 `--seed` 重放摆位。可加 `--cup-height-mm 63 --cup-radius-mm 31.5` 调整杯尺寸。每次使用一个新的输出目录，里面会有初始 USD、相机帧和 `episode.json`。

## v2 杯子模式的控制与评测

- 用 Grounding DINO + SAM 2 分割瓶和杯并反投影深度，估计桌面、瓶轴、瓶高、抓取宽度和杯口。PiPER 用视觉估计的瓶身中点进行水平抓取，再用关节反馈与固定抓持关系推算瓶口位置。出水时瓶口中心尽量保持在杯口上方 65 mm，向桌面中线偏 22 mm，给水流留出水平飞行距离。倾转途中按瓶身尺寸抬高瓶口以避开杯沿。
- 从杯口和观测桌面估计杯高，内底可见时进一步修正。倾倒时从杯内深度点找足够宽的近水平面。液面初期被杯壁挡住时可以继续，始终没有有效液位时由倾倒时间上限触发回正。
- 根据视觉估计的杯口半径和杯高粗估容量，将最大倾角限制在 92° 到 108° 之间。小杯限流，大杯允许更深的倾角。用最近 0.32 秒的液位估算上升速度，预测液位达到 84% 时开始回正。通常向前预测 0.45 秒。最大倾角超过 105° 时，每增加 1° 缩短 0.05 秒，最短 0.30 秒，减少大杯倒水末段对余流的高估。验收仍看静置水量。
- 夹持和倾倒通过松灵 `pyAgxArm` 和虚拟 CAN 控制，仿真步频为 480 Hz。液位、相机标定和机器人反馈进入控制。场景的精确物体位姿和水粒子只用于摆场、显示或评测。
- 瓶子采用刚体外壳，水用 PhysX PBD 粒子。真实塑料瓶夹持变形、清水的有效深度和实际回正余流仍需真机验证。
