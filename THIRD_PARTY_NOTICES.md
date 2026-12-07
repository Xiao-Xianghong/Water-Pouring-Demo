# 第三方来源

| 组件 | 来源与许可 |
| --- | --- |
| 瓶身外观 | 由 [RoboTwin 2.0](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) 的 `114_bottle/visual/base2.glb` 转换，保留瓶身、标签和瓶口。附带 [RoboTwin MIT 许可](assets/RoboTwin-LICENSE.txt)。转换脚本位于 [assets/convert_bottle.py](assets/convert_bottle.py)。 |
| PiPER USD | [AgileX agx_arm_sim](https://github.com/agilexrobotics/agx_arm_sim/tree/10eb262ca3456da124c9eac08410277eece9b319) 的 `piper_girpper_D435`。上游 README 标注 MIT。由安装脚本下载。 |
| 松灵 SDK | [pyAgxArm](https://github.com/agilexrobotics/pyAgxArm/tree/d90e234ba8e408cfa964b38aa9120b3131fc9f85)，LGPL-3.0。由安装脚本安装。 |
| 虚拟 CAN | [python-can](https://github.com/hardbyte/python-can)，LGPL-3.0。由安装脚本安装。 |
| 文本检测 | [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) 的公开权重，Apache-2.0。 |
| 实例分割 | [Meta SAM 2](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4) 和 SAM 2.1 Hiera Tiny 权重，Apache-2.0。 |
| 仿真运行时 | [NVIDIA Isaac Sim](https://github.com/isaac-sim/IsaacSim)，单独安装。 |
