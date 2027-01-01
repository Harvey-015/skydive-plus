# 测试

## 准备
```
conda env create -f environment.yml    # 或：python -m venv .venv && pip install -e ".[dev]"
conda activate skydive-plus
```

下载仿真模型（约几十 MB，放到被忽略的 `assets/`）：
```
python scripts/fetch_assets.py
```
没有图形界面的 Linux 上需要 `MUJOCO_GL=egl`（有 GPU 驱动）或 `MUJOCO_GL=osmesa`（装 `libosmesa6`）。Windows 不用设。

ROS 2 程序的容器测试（`tests/test_ros2_container.py`）需要 Docker 和镜像，没有镜像时跳过，设 `SKYDIVE_REQUIRE_ROS2=1` 则改为必须运行（CI 已设）：
```
docker build -t skydive-ros2 skydive_plus/code_runners/ros2_image
```

## 命令
| 命令 | 预期 |
| --- | --- |
| `skydive list` | 每行一类模块；已实现的列出名字，未实现的显示 `(none yet)` |
| `pytest -q` | 全部通过；没下载模型时仿真测试显示 skipped，设 `SKYDIVE_REQUIRE_ASSETS=1` 则改为报错 |
| `skydive run` | Franka + 脚本基线抓起红色方块，打印的摘要中 `"success": true`，退出码 0，在 `runs/` 下生成一次运行的目录 |
| `skydive run run.mode=realtime` | 同上，实时模式 |
| `skydive eval --episodes 5` | 跑 5 次（不同种子），打印每次结果和成功率 |
| `skydive eval --episodes 5 arm=ur5e` | UR5e 抓取，成功率 100% |
| `skydive eval --episodes 5 arm=piper end_effector=piper_gripper scene=tabletop_pick_near model.lift_cm=12` | PiPER 抓取；6 个种子实测 5 次成功 |
| `skydive run scene=tabletop_sort` | 脚本基线把红、蓝方块分别放进同色区域（其他任务：`tabletop_place`、`tabletop_stack`、`tabletop_push`） |
| `skydive bench --episodes 5 recorder.video=false` | 打印模型 × 任务成功率表（默认只有脚本基线、5 个任务），并写入 `runs/bench_*.md` |
| `skydive ui model=panel perception=webcam` | 界面多出 `webcam` 画面（USB 摄像头 0）；换成视频文件：加 `perception.device=路径` |
| `skydive ui --skydive` | 浏览器打开 `/skydive`；按 START 后按钮、快捷键和命令框都能移动机械臂，HALT 立即停下，抓起红色方块后显示 SUCCESS |
| `skydive ui model=panel` | 打开 http://127.0.0.1:8000 ，能看到前、侧相机画面；按“开始”后面板按钮可用，可以只靠按钮抓起红色方块 |
| `skydive eval --config configs/aloha.yaml --episodes 10` | 双臂递交，脚本基线 10/10；加 `scene=dual_lift` 为双手抬长条，10/10 |
| `skydive ui --config configs/aloha.yaml model=panel` | 四个画面（前、顶、左右腕部）；控制面板多出“左手 / 右手 / 双手” |
| `gitleaks git . --redact` | 输出 `no leaks found`（需要单独安装 gitleaks；CI 中用 Docker 镜像运行） |

## 覆盖范围
注册表、配置合并与覆盖、全部配置文件里的 `type` 都已注册、动作 JSON 解析（含错误格式）、安全层裁剪、提示词历史、脚本基线输出可被解析、算力模块（改写地址、SSH 命令拼法、隧道启动与失败）、命令行。里程碑 2 加入：Franka 脚本基线在同步（种子 0）和实时（种子 1）模式下抓取成功，并生成决策日志、画面和视频（`tests/test_sim_pick.py`）。里程碑 3 加入（`tests/test_ui.py`，通过 HTTP 操作）：页面和相机画面可取到；界面输入的指令出现在模型收到的提示词里，运行中改指令后下一轮生效；只用按钮大小的动作（1/2/5/10 cm、±15°、开合夹爪）完成抓取。

里程碑 4 加入：UR5e、PiPER 脚本基线抓取（种子 0），直通执行层抓取，关节动作空间转动关节。

`tests/test_ui_security.py`：界面拒绝其他网站发来的请求（不需要下载模型）。

里程碑 6 加入：四个新任务各用种子 0 由脚本基线完成；`skydive bench` 写出对比表。

里程碑 7 加入（`tests/test_camera.py`，用生成的视频文件代替摄像头）：画面尺寸和颜色通道正确、视频循环播放、打不开时报错、画面和仿真视图一起进入模型并在界面实时显示。

里程碑 5 加入（`tests/test_model_adapters.py`）：三种模型适配器对本地假服务器的请求内容和返回处理；经 HTTP 模型的闭环控制。不调用任何付费 API。

里程碑 8 加入：`tests/test_piper_real.py`（软件模拟驱动：未授权时拒绝真机驱动、末端移动传到驱动、指令限速、关节范围裁剪）、`tests/test_finetune_export.py`；抓取测试检查两根手指各有力读数且抓取时能感到接触。

Skydive 操控页（`tests/test_commands.py`、`tests/test_skydive_page.py`）：短命令解析和报错、只用短命令抓起方块、HALT 停住并清空排队、辅助线与渲染画面对得上、夹爪相机能看到指尖下的方块。没有用真的 Skydive 测过。

思路窗口（`tests/test_thoughts.py`）：理由、动作、结果和画面逐步对应，单独的理由只附到下一个动作，新运行清空，非网页模型显示它实际收到的画面。

双臂（`tests/test_dual_arm.py`）：两个双臂任务各用种子 0 由脚本基线完成，没有递交就放下不算成功，单手和双手同时动作，两臂相撞前停住且能再分开，两只 PiPER 用同一套代码，网页按钮和命令框只动选中的手臂。

没有 GPU 的机器（如 CI、云容器）画面用 CPU 渲染，界面刷新会明显拖慢仿真；测试里把界面刷新率降到 2 帧/秒。

## CI
`.github/workflows/ci.yml`：每次推送和 PR 都跑 gitleaks 扫描全部提交历史，并在 Python 3.11 下安装 `libosmesa6`、设 `MUJOCO_GL=osmesa`、下载模型（缓存），设 `SKYDIVE_REQUIRE_ASSETS=1` 后跑 `skydive list` 和 `pytest`，仿真测试不能被跳过。
