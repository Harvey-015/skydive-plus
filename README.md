# skydive-plus

让通用大模型（GPT、Claude、Qwen、本地或自部署模型）像 Skydive 那样直接控制机械臂：每一轮看到最新的相机画面和机器人状态，直接给出下一步动作，执行后再看、再修正。先在仿真中运行，之后接入真实相机和真实机械臂（AgileX PiPER）。模型、机械臂、末端、仿真后端、场景、感知、传感器、动作格式、执行层、安全层、提示词、记录、微调、算力位置都设计成可替换模块。

## 当前状态
Franka、UR5e、PiPER 用同一套代码在 MuJoCo 中抓起方块；另有放盘子、堆叠、分拣、推动四个任务和对比表命令；双臂机器人 ALOHA 2 能在仿真里完成两只手之间的递交和一起抬长条；Web 界面有实时画面、自然语言指令、大按钮控制面板和模块切换。详见 `docs/PROGRESS.md`。

**还没有验证过**（以上结果都来自 Linux 仿真和脚本基线，不是大模型的表现）：
- 真实大模型：GPT、Claude、Qwen、Ollama 的适配器只对本地假服务器测过，从未调用真实模型。
- Windows：安装、仿真和界面在一台电脑上跑通过；`--viewer` 窗口和界面流畅度没有专门试过。
- 真实摄像头：只用视频文件代替测过。
- Skydive：专用页面只用浏览器自动化、看截图操作的方式测过，没有用真的 Skydive 操作过。
- PiPER 真机：驱动只对软件模拟测过，从未连过机械臂。请先不要用它控制真机。
- ALOHA 2：只在仿真里用脚本基线和网页按钮试过，没有大模型操作过，也没有真机驱动。
- PiPER 在仿真里只跑过近处方块的抓取，其他任务的方块超出它的工作范围。

## 安装与最短验证
需要 git 和 conda（没有 conda 时可用 Python 3.11 的 venv：`pip install -e ".[dev]"`）。

```
git clone https://github.com/Harvey-015/skydive-plus.git
cd skydive-plus
conda env create -f environment.yml
conda activate skydive-plus
python scripts/fetch_assets.py   # 下载机械臂模型到 assets/
skydive list                     # 列出所有模块类别和已有实现
pytest -q                        # 全部通过
skydive run                      # Franka 抓红色方块，结果在 runs/
skydive run --viewer             # 同时打开 MuJoCo 窗口观看
skydive run arm=ur5e             # 换机械臂
skydive run arm=piper end_effector=piper_gripper scene=tabletop_pick_near model.lift_cm=12
skydive run scene=tabletop_stack # 其他任务：tabletop_place / tabletop_sort / tabletop_push
skydive bench --episodes 5       # 模型 × 任务成功率对比表
skydive ui model=panel           # 浏览器打开 http://127.0.0.1:8000 ，用按钮控制
```

如果 `conda env create` 长时间停在读取频道（Windows 上遇到过超过 7 分钟），可以中断，在 `skydive-plus` 文件夹里改用下面三步，其余步骤不变：

```
conda create -n skydive-plus python=3.11
conda activate skydive-plus
pip install -e ".[dev]"
```

### 双臂机器人（ALOHA 2）
两只手臂面对面，各带一个腕部摄像头。所有命令加 `--config configs/aloha.yaml`，不加就是原来的单臂：

```
python scripts/fetch_assets.py                                   # 以前下载过模型的，再运行一次以补上 ALOHA
skydive run --config configs/aloha.yaml                          # 左手拿起长条，空中递给右手，放进绿色区域
skydive run --config configs/aloha.yaml scene=dual_lift          # 双手一起抬起长条，保持水平
skydive ui --config configs/aloha.yaml model=panel               # 网页控制，可选左手 / 右手 / 双手
skydive ui --skydive --config configs/aloha.yaml                 # Skydive 操控页
```

命令框里用 `left:`、`right:`、`both:` 指定手臂：`left: x+3 right: z-5` 同时动，中间加 `;` 则先后动。

### 用 Skydive 控制机械臂
Skydive 没有 API，它看屏幕、用鼠标和键盘操作。所以平台给它准备了一个专用网页：

1. 运行 `skydive ui --skydive`，浏览器会打开 http://127.0.0.1:8000/skydive 。
2. 把浏览器窗口最大化，点“给 Skydive 的说明”，复制里面的文字。
3. 在 ChatGPT 桌面版里打开 Skydive，把文字发给它。

页面一屏放下三个实时画面（前、侧、夹爪）、大按钮、快捷键和命令框（如 `x+3 y-2 ; z-5 ; close`）。仿真一直运行，操作排队执行，HALT 立即停下。人也可以直接用这个页面。Skydive 实际操作还没有人试过。

其他任务或机械臂照常加在后面，如 `skydive ui --skydive scene=tabletop_stack`。

### 看模型怎么想
两个网页上都有“思路窗口”，也可以直接打开 `/thoughts`。它逐步显示模型看到的画面、写下的理由、动作和结果，最新的在最上面。

- API 模型每次决策都会自带理由。
- 从网页操作的一方（Skydive、Claude 或人）要自己写：Skydive 页在命令后加 `# 理由`，如 `x+3 y-2 # 方块在右前方`；普通面板填按钮上方的“理由”框。不写也能操作。
- 理由是模型自己写下的说明，不是它内部的完整思考过程。

没有图形界面的 Linux 先设 `MUJOCO_GL=egl`（有 GPU 驱动）或 `MUJOCO_GL=osmesa`（装 `libosmesa6`）。

界面没有登录，默认只允许本机访问，并拒绝其他网站发来的请求。请用 `localhost`、IP 地址或本机电脑名打开。需要别的电脑访问时加 `--host 0.0.0.0`，只在可信网络里这样做。

## 计划中的环境（见 `docs/REQUIREMENTS.md`）
- 开发机：Windows 或 Linux，NVIDIA GPU（本地跑视觉模型建议 12 GB 显存）；Python 环境用 conda（Python 3.11）
- 仿真：MuJoCo
- 远程算力：能用 SSH 登录的 GPU 服务器
- 真机控制：Linux（PiPER 走 CAN 总线）

## 名称说明
本项目是独立的开源项目，与 OpenAI 及其产品 Skydive 没有关联。

## 文档
- `CLAUDE.md`：开发规则与文档索引（人和 AI 共用）
- `docs/REQUIREMENTS.md`：需求与验收条件
- `docs/ARCHITECTURE.md`：架构（已实现 / 尚未实施）
- `docs/PROGRESS.md`：进度与下一步
- `docs/ROADMAP.md`：里程碑
- `docs/TESTING.md`：测试
- `docs/DECISIONS.md`：重要决定

## 许可证
本项目代码使用 [Apache-2.0](LICENSE) 许可证。Copyright 2026 Harvey-015。

机械臂模型不在本仓库里，由 `scripts/fetch_assets.py` 从 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) 下载，各有自己的许可证：Franka 为 Apache-2.0，UR5e 为 BSD-3-Clause，PiPER 为 MIT，ALOHA 2 为 BSD-3-Clause。
