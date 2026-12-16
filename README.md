# PiPER 倒水 Demo · Water Pouring

A demo about pouring water without spilling out the water. Dynamic robotic tasks, time-aware

在 Isaac Sim 里使用 AgileX PiPER 从随机摆位的水瓶向杯中倒水。机器人靠视觉定位和液位读数决定何时回正。静置后，留在杯内的水达到杯容积的 85% 且低于 95% 为通过。

打开 [WaterPouring_v2.usda](scene/WaterPouring_v2.usda)。场景使用不透明圆柱杯和一台斜俯视 RGB-D 相机。相机用于定位物体，也透过杯口测量液面。

<img width="960" height="527" alt="Pouring_Water_5x" src="https://github.com/user-attachments/assets/67052e9e-6771-407b-837a-406539813f10" />

## 准备环境

需要 Linux、NVIDIA CUDA GPU、Isaac Sim 6.1（目录内提供 `python.sh`）、Python 3.10 及其 `venv` 模块、`curl` 和 `tar`。从本项目根目录执行：

```bash
./setup.sh /path/to/isaac-sim
```

脚本下载 PiPER USD、松灵 SDK、Grounding DINO 和 SAM 2，并在项目内安装依赖。首次运行会下载视觉模型和 CUDA 版 PyTorch。上游资产、模型与许可见 [第三方来源](THIRD_PARTY_NOTICES.md)。

## 在 Isaac Sim 里运行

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

## 控制与评测

- 用 Grounding DINO + SAM 2 分割瓶和杯并反投影深度，估计桌面、瓶轴、瓶高、抓取宽度和杯口。PiPER 用视觉估计的瓶身中点进行水平抓取，再用关节反馈与固定抓持关系推算瓶口位置。出水时瓶口中心尽量保持在杯口上方 65 mm，向桌面中线偏 22 mm，给水流留出水平飞行距离。倾转途中按瓶身尺寸抬高瓶口以避开杯沿。
- 从杯口和观测桌面估计杯高，内底可见时进一步修正。倾倒时从杯内深度点找足够宽的近水平面。液面初期被杯壁挡住时可以继续，始终没有有效液位时由倾倒时间上限触发回正。
- 根据视觉估计的杯口半径和杯高粗估容量，将最大倾角限制在 92° 到 108° 之间。小杯限流，大杯允许更深的倾角。用最近 0.32 秒的液位估算上升速度，预测液位达到 84% 时开始回正。通常向前预测 0.45 秒。最大倾角超过 105° 时，每增加 1° 缩短 0.05 秒，最短 0.30 秒，减少大杯倒水末段对余流的高估。验收仍看静置水量。
- 夹持和倾倒通过松灵 `pyAgxArm` 和虚拟 CAN 控制，仿真步频为 480 Hz。液位、相机标定和机器人反馈进入控制。场景的精确物体位姿和水粒子只用于摆场、显示或评测。
- 瓶子采用刚体外壳，水用 PhysX PBD 粒子。真实塑料瓶夹持变形、清水的有效深度和实际回正余流仍需真机验证。
