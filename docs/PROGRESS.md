# 进度

更新：2026-12-22

## 当前阶段
不需要真模型、真硬件的部分已完成并合并：里程碑 1–4 全部，里程碑 5–8 中能用假服务器、视频文件、模拟驱动验证的部分。里程碑 5 暂不接付费 API，先用订阅账户通过界面操控。剩余工作都需要真实模型、摄像头或机械臂。

## 已验证成果
- 本地 Linux 容器、Python 3.11、mujoco 4.2.0：`pytest -q` 40 项通过（含仿真抓取测试；EGL 和 OSMesa 渲染都跑过）。
- `skydive run`（Franka、脚本基线、种子 0）：抓起红色方块，约 20 次决策，生成 `config.yaml`、`decisions.jsonl`、`frames/`、`summary.json`、`video.mp4`；抽查画面确认机械臂抓起红色方块。
- `skydive eval --episodes 2`：2/2 成功。
- 里程碑 2 的 PR 在 GitHub CI 上通过：下载 193 个模型文件，40 项测试通过（仿真测试实际运行）。
- 里程碑 3：`pytest -q` 43 项通过。用 Playwright 在浏览器里只点面板按钮（18 次）抓起红色方块，摘要显示成功；在页面输入中文指令后“当前指令”随之更新；页面上把模型切到 `scripted` 后运行成功；切到不存在的机械臂时显示错误并保留原配置。
- 里程碑 4：`pytest -q` 47 项通过。脚本基线 `skydive eval`：Franka 5/5、UR5e 5/5、PiPER 5/6（种子 0–5，第 5 个种子夹取后没有抬起方块）。直通执行层（`controller=direct`）下 Franka 抓取成功；关节动作空间 + 关节执行层按指令转动关节。
- 里程碑 6（部分）：`pytest -q` 52 项通过。`skydive bench --episodes 5`（脚本基线，Franka，种子 0–4）：抓起、放盘子、堆叠、分拣、推动各 5/5；渲染画面确认盘子和彩色区域可见。
- 里程碑 7（部分）：`pytest -q` 55 项通过；视频文件代替摄像头，画面进入模型提示和界面。
- 里程碑 5（部分）：模型适配器对本地假服务器的 5 项测试通过（openai 3.74.1、anthropic 2.23.0 SDK）。
- 里程碑 8（部分）：`pytest -q` 68 项通过（含 PiPER 真机后端的软件模拟驱动测试、微调导出测试）。
- UR5e（2026-12-21，`skydive bench --episodes 3 arm=ur5e`，脚本基线，种子 0–2）：抓起、放盘子、堆叠、分拣、推动各 3/3。
- Skydive 操控页：在 Chromium（1280×720）里只看页面截图，用命令框、按钮和快捷键抓起红色方块，页面显示 SUCCESS；HALT 后机械臂停住、排队清空。`pytest -q` 96 项通过。
- Windows + Python 3.11（一台电脑，2026-12-22）：`skydive run` 成功；测试 96 项通过 95 项，失败的一项是模型名带冒号时建不了记录文件夹，已修复，并在同一台电脑上确认有效。更新后发现拒绝跨站请求的测试时好时坏（5 次里失败 2 次）：请求仍被拒绝，但服务没读完请求体就关连接，Windows 会丢掉回复；已修复，还没在 Windows 上重跑。普通面板和 `/skydive` 页面都能打开、有反应。
- Claude 在 Windows 上看画面点普通面板的按钮，抓起了红色方块（按画面和夹爪接触读数判断；中途指令被改，系统没有自动判定成败）。
- 思路窗口：在 Chromium 里从两个操作页各发带理由的动作，窗口实时显示画面、理由、动作和结果；没有用真实大模型或真的 Skydive 测过。
- gitleaks v8.24.2：仓库无泄露。

## 未验证项
- PiPER 只在近处方块场景（`scene=tabletop_pick_near`）验证过；默认场景的方块超出它的工作范围，抓起任务 0/3，放盘子、堆叠、分拣、推动还没有 PiPER 版本的场景。
- 对比表里还没有真实大模型（需要里程碑 5）。
- 真实 USB 摄像头（Windows 上的 OpenCV 后端）：未接过。
- PiPER 的参数（工具中心点 14 cm、夹爪开合值、执行层增益）只在仿真里调过，和真机是否一致未知。
- `driver: sdk` 从未连过真机（按 piper_sdk 0.6.2 源码写的）。控制真机属于 L3，第一次上真机前要维护者授权，并先低速、空桌面试关节运动。
- 界面在 Windows 浏览器、有 GPU 的机器上的流畅度：未试（容器里 CPU 渲染，开界面时仿真明显变慢）。
- 真的 Skydive 操作 `/skydive` 页面：未试（没有 API，只能在装了 ChatGPT 桌面版的电脑上试）。
- `--viewer` 窗口：未在 Windows 上试过。
- `perception/webcam.py`：没有接过真实摄像头。
- 模型适配器从未调用过真实 API 或真实 Ollama（暂不接付费 API）；只对假服务器测过请求格式。
- `ssh_tunnel` 从未连过真实服务器。
- 只测过 mujoco 4.2.0（`pyproject.toml` 写的是 `>=3.3`）。

## 阻塞
无。

## 下一步
1. 在 Windows 上运行 `skydive ui --skydive`，让 Skydive 抓一次红色方块，记录它看错方向、点错或等太久的地方，再改页面。
2. 接一个真实 USB 摄像头，确认画面进入界面（`perception=webcam`）。
3. 有 API Key 或本机 Ollama 后，补里程碑 5 的真实模型对比表（调用付费 API 属于 L3）。
5. PiPER 真机：维护者授权后，先低速、空桌面试关节运动（L3）。

## 已知技术债
- 界面每次按键都按“一轮决策”记录，按键很多时 `max_time`（仿真秒）可能先到；需要时用 `run.max_time=` 调大。
- 配置目录按仓库路径定位（`configs/` 在包外），只支持 `pip install -e` 方式安装。
- `arm=piper` 必须同时写 `end_effector=piper_gripper`，否则报 “arm has no attachment site None”，提示不够直白。
- PiPER 在这个模型里腕部关节范围有限，工具无法在常用高度竖直朝下，所以保持约 17° 倾角，并用更近的方块场景（`scene=tabletop_pick_near`）。
