# 架构

## 已实现（里程碑 1）
- `skydive_plus/core/registry.py`：15 类模块的注册表。`register(kind, name)` 注册实现；`build(kind, cfg)` 按 `cfg["type"]` 实例化，其余键作为参数；`type: 包.模块:类名` 加载外部插件。
- `skydive_plus/core/config.py`：读取 `configs/default.yaml`；`defaults` 从 `configs/<组>/<名>.yaml` 选模块；命令行 `组=名` 整组替换，`a.b=值` 改单项（值按 YAML 解析）。
- `skydive_plus/core/types.py`：`Observation`（时间、图像、状态、传感器、真值）、`EEGoal` / `JointGoal`（执行层目标）、`Decision`。
- 各类模块的抽象接口：`models/base.py`、`sim/base.py`、`scenes/base.py`、`perception/base.py`、`sensors/base.py`、`action_spaces/base.py`、`controllers/base.py`、`safety/base.py`、`recorders/base.py`、`finetune/base.py`、`prompts/base.py`；机械臂和末端是数据类（`arms/base.py`、`end_effectors/base.py`），新型号只写 YAML。
- 不依赖仿真的实现：动作空间 `ee_delta`、`joint_delta`；安全层 `workspace`、`none`；提示词 `default`；记录 `episode_dir`、`none`；微调导出 `sft_jsonl`；算力 `local`、`remote_url`、`ssh_tunnel`；模型 `scripted`、`human`、`openai`、`openai_compatible`、`anthropic`（模型适配器只写了代码，未调用过真实 API）。
- `skydive_plus/cli.py`：`skydive list`、`skydive show`、`skydive export`。

- `skydive_plus/compute/`：算力模块决定模型在哪里运行。控制循环先调用 `start()`（如建立 SSH 端口转发），再用 `configure_model()` 改写模型的 `base_url`，结束时调用 `stop()`。只对 `openai` / `openai_compatible` 类型的模型生效。把整套程序放到服务器上运行属于部署方式，不归这个模块管。


## 已实现（里程碑 2）
- `sim/mujoco_backend.py`：用 MjSpec 组装世界、机械臂（挂到世界坐标系）和末端（挂到机械臂的 `attachment_site`，加 TCP 点）；PiPER 这类自带夹爪的机械臂用 `tcp_body`。无界面时用 `MUJOCO_GL=egl`（CI 用 `osmesa`），导入 mujoco 前设置。只在需要时导入 mujoco（`sim/__init__.py` 的工厂函数）。
- `scenes/tabletop.py`：桌面 + 随机摆放的彩色方块，前、侧、顶三个相机；任务 `pick`（抓起指定颜色方块）。
- `perception/sim_camera.py`（仿真相机）、`perception/webcam.py`（USB 摄像头，代码已写，未接真摄像头测试）。
- `sensors/builtin.py`：`joint_state`、`finger_contact`。
- `controllers/diff_ik.py`：阻尼最小二乘微分逆解，工具朝下；`interpolate: false` 即直通（配置 `direct`）。`controllers/joint_position.py`：关节目标。
- `core/session.py`：控制循环。`sync` 模式下模型思考时仿真暂停；`realtime` 模式下模型在后台线程，渲染留在物理线程。控制 100 Hz，物理步长 2 ms。每步调用记录器，按 `wants_frame` 决定是否录视频帧。`close()` 关闭感知、仿真和算力模块。
- `recorders/builtin.py`：每次运行一个目录，含 `config.yaml`、`decisions.jsonl`、`frames/`、`summary.json`、`video.mp4`（默认前相机）。
- 命令行：`skydive run`（成功退出码 0，否则 1；`--viewer` 打开 MuJoCo 窗口）、`skydive eval --episodes N`。
- `scripts/fetch_assets.py`：从 mujoco_menagerie 固定提交下载 Franka、UR5e、PiPER 模型到 `assets/`（不进仓库）。

## 已实现（里程碑 3）
- `skydive_plus/ui/server.py`：Web 界面服务，只用标准库（`http.server`），默认只监听 `127.0.0.1:8000`，没有登录。为防止其他网站借用户的浏览器操作界面，请求的 `Host` 必须是 IP、`localhost`、本机电脑名或 `--host` 的值，`Origin`（如有）必须与 `Host` 一致，POST 必须是 `application/json`，否则返回 403。一个工作线程独占 Session（OpenGL 上下文和 MuJoCo 数据都在这个线程）；HTTP 线程只读已发布的状态（画面 JPEG、日志、状态），或交出线程安全的命令（停止、新指令、面板按键）。
- 接口：`GET /`（页面）、`GET /frame/<相机>.jpg`、`GET /api/state`、`GET /api/options`；`POST /api/start|stop|reset|instruction|panel|configure`（JSON 请求体）。
- 自然语言指令：`Session.set_task()` 随时改指令。模型下一轮的提示词带上新指令，运行中修改还会附一句“操作者改了指令”。模型正在思考的那一轮仍用旧指令。自定义指令没有自动成功判定（`success` 为 `null`），运行在模型说完成、到达上限或按停止时结束。
- 控制面板：模型选 `panel`（类型 `human`）时，每次按键生成一条 `ee_delta` 格式的回复，经过与大模型相同的解析、安全层和执行层。也可以直接发动作 JSON。按钮带英文 `aria-label`，便于 Skydive 或 Claude 电脑操控识别。
- 模块切换：页面上按组选择配置（model、arm、end_effector 等）并加其他覆盖项，停止后重建 Session；失败时保留原来的 Session 并显示错误。
- 命令行：`skydive ui [覆盖项] --host --port`。

## 已实现（里程碑 4）
- 三款机械臂用同一套代码抓取：Franka（`arm=franka`）、UR5e（`arm=ur5e`，装 Franka 夹爪）、PiPER（`arm=piper end_effector=piper_gripper scene=tabletop_pick_near`）。
- 机械臂配置新增 `tool_down`（能否让工具竖直朝下；PiPER 为 false，执行层保持初始倾角）和 `controller_hints`（该机械臂的执行层参数，控制器配置里写了同名参数时以控制器配置为准）。
- `controllers/diff_ik.py`：偏航绕工具自身轴转；关节目标在上一次指令上累加（弱伺服不会停住），但最多领先实际关节 `max_lead` 弧度。
- 场景 `tabletop_pick_near`：方块离底座 0.24–0.32 m，抬起 8 cm 算成功，给小机械臂用。
- 直通执行层 `controller=direct` 和关节空间 `action_space=joint_delta controller=joint_position` 都有测试。

## 已实现（里程碑 6 中不需要真实模型的部分）
- `scenes/tasks.py`：在 `tabletop_pick` 基础上加四个任务，各自判定成功：`tabletop_place`（红方块放到白盘子上并松开）、`tabletop_stack`（红方块叠到蓝方块上）、`tabletop_sort`（每个方块放进同色区域）、`tabletop_push`（把绿方块推进黄色区域，不抓起）。区域只是桌面上的彩色薄片，不参与碰撞。
- 场景在 `privileged()["plan"]` 里给脚本基线一份步骤（`pick_place`、`push`）；这些真值只给脚本基线和评测用，不进大模型的提示词。
- `models/scripted.py`：按步骤执行抓取放置（接近、下降、夹紧、抬起、搬运、放低、松开、离开）和推动（绕到方块后方、放低、沿直线推，偏离时退回重来）。
- 命令行 `skydive bench --models a,b --scenes x,y --episodes N`：跑模型 × 任务，打印 Markdown 对比表，并在 `runs/` 写 `bench_<时间>.md` 和 `.json`。

## 已实现（里程碑 7 中不需要真摄像头的部分）
- `perception/webcam.py`：真实摄像头（`device: 0`），也可以用视频文件或流地址代替摄像头（循环播放）。后台线程一直读取，模型和界面拿到的总是最新一帧。可同时附带仿真相机（`also_sim_cameras`）。依赖 `opencv-python-headless`（`pip install -e ".[camera]"`，dev 已包含）。
- 感知模块接口新增 `names`（非仿真画面的名字）和 `latest(name)`（最新一帧）。界面自动显示真实摄像头，空闲时也持续刷新。
- 画面到仿真的重建还没做。

## 已实现（里程碑 5 中不调用真实模型的部分）
- 模型适配器 `openai`（Responses API）、`openai_compatible`（Chat Completions：Ollama、vLLM、Qwen DashScope）、`anthropic`（Messages API，effort、服务端 fallbacks、拒答检查）用本地假服务器测试：真实 SDK、真实 HTTP 请求，检查发出的系统提示、历史、图片和参数，以及返回文本、用量和拒答处理。
- `anthropic` 适配器新增可选 `base_url`（网关或代理）。
- 闭环测试：Session 通过 HTTP 模型（`model=local_ollama` 指向假服务器）收到动作，解析、安全层、执行层后机械臂实际下移 2 cm。

## 已实现（里程碑 8 中不需要真机的部分）
- `sim/piper_real.py`（`sim=piper_real`，配合 `arm=piper end_effector=piper_gripper`）：真机 PiPER 也走仿真后端接口。向机械臂发关节目标、读回实测关节；一个 MuJoCo“孪生体”按实测关节更新，给执行层提供工具位姿和雅可比，并给界面画出机械臂姿态。桌面物体不跟踪（看桌面用 `perception=webcam`）。
- 驱动层可换：`driver: fake`（默认，软件模拟的机械臂，不碰硬件）和 `driver: sdk`（piper_sdk 0.6.2 的 `C_PiperInterface_V2`，Linux + CAN）。
- 安全：`sdk` 驱动只有在当前终端设置 `SKYDIVE_ALLOW_REAL_ROBOT=1` 时才会启动；关节目标按 piper_sdk 文档的关节范围裁剪；每次指令限速（`max_joint_speed`）；`reset` 慢速回到初始姿态；关闭时保持当前姿态，不断电（断电可能掉臂）。
- 触觉：`finger_contact` 传感器增加每根手指各自的力（`finger_forces_N`）。
- 微调导出 `sft_jsonl` 补了测试（只保留成功回合、跳过出错决策、图片路径有效、命令行 `skydive export`）。

## 已实现：Skydive 操控页（`skydive ui --skydive`）
- 前提：Skydive 没有 API，官方说明里它的操作方式是看实时屏幕、点击和打字。所以接入方式是网页，不是模型适配器；模型仍是 `panel`，每次操作都走同样的解析、安全层和执行层。
- `ui/static/skydive.html`（地址 `/skydive`）：一屏不滚动。按钮、快捷键和命令框都发同一种短命令，由 `ui/commands.py` 解析成 `ee_delta` 动作；有一处看不懂就整条不执行，并显示原因。超过 10 cm 的移动自动拆开，速度 15 cm/s。
- 画面辅助线（`Session._guides`、`sim.project`）：每个仿真画面左下角标出 +X、+Y、+Z 的方向，夹爪正下方的桌面上画一个臂长 5 cm 的十字。只用机械臂自身位置计算，不泄露物体真值。真实摄像头没有标定，不画。
- 夹爪相机：MuJoCo 后端给每种末端加一个跟着夹爪走的相机，名字是 `gripper`，任何模型都能用（`perception.cameras=[front,gripper]`）。
- 思路窗口（`ui/static/thoughts.html`，地址 `/thoughts`，`GET /api/thoughts`、`GET /step/<编号>/<相机>.jpg`）：`Session.steps` 保留本次运行最近 200 步的画面、理由、动作、安全层修改和结果，新运行开始时清空。理由取自动作 JSON 的 `thought`；网页操作者用命令里的 `# 理由` 或 `POST /api/panel` 的 `thought` 提供，单独发送的 `# 理由` 附到下一个动作上，同时写进运行记录。
- `POST /api/command`（短命令）、`GET /api/live`（页面高频读取的小状态）。`Session.halt()` 立即停住并清空排队的动作，运行不结束。
- 预设：`run.mode=realtime`、最长 1800 秒、三个 640×480 画面。渲染慢的机器上，界面画面最多占四分之一时间，让机械臂优先。每次动作做完和运行结束时，画面和读数一定同时更新（`Session._show_now`），所以操作者决定时看到的是最新画面。

## 已实现：双臂机器人
- 配置：`arm` 的 `type: multi`（`arms/base.py` 的 `MultiArm`）由若干普通手臂组成，`common` 是共同字段，`arms` 按名字写不同处，字符串里的 `{arm}` 换成手臂名。末端配置只写一份，每只手臂各用一个。`configs/aloha.yaml` 是完整的运行配置（运行配置可用 `base:` 只写和另一个文件的不同处）。代码不认识 ALOHA 这个名字；测试里用两只 PiPER 验证过同一套代码。
- 仿真后端：`SimBackend.arms` 按名字给出每只手臂，各自提供原来的单臂接口（关节、夹爪、工具位姿、雅可比、触碰）；单臂机器人是 `{"": 自己}`。所以执行层、传感器、安全层的单臂实现不用改，由 `controllers/multi.py` 和 `Safety.filter_all` 逐臂调用。
- 动作：`MultiArmActions` 包住 `ee_delta` 或 `joint_delta`，每个动作写成 `{"left": {...}, "right": {...}, "duration": s}`，同一动作里的手臂同时动，没写的不动；对应 `MultiGoal`。观察里的 `state`、`sensors` 和界面的 `live.arms` 也按手臂名分开。
- 坐标：各手臂用同一套世界坐标，+X 远离操作者，+Y 左。ALOHA 摆成桌面中心在 (0.5, 0)，与单臂场景的桌面位置一致。
- 防碰撞：`workspace` 安全层的 `guard` 在每个控制步算两臂最小间距，按接近速度提前 0.1 秒判断，将小于 `arm_clearance`（2 cm）时停住并清空排队动作，同时告诉模型；分开的动作总是允许。每只手臂还可以用 `reach_low` / `reach_high` 限定够得到的范围。`safety=none` 时没有这些保护。
- 腕部摄像头：相机名 `gripper` 在双臂机器人上展开成 `gripper_left`、`gripper_right`；末端配置的 `camera` 指定用模型自带的相机（ALOHA 用自带的 D405 位置和竖直视角）。
- 执行层：`diff_ik` 新增 `servo_delay`，给关节响应慢的手臂用（ALOHA 的关节阻尼大，原来的逐步修正会振荡）。
- 任务（`scenes/dual.py`）：`dual_handover` 要求两只夹爪在空中同时夹住过长条，最后放进右侧区域并松开；`dual_lift` 要求双手夹住抬高 10 cm 以上且倾斜小于 10°。脚本基线按场景给的步骤执行。
- 限制：夹爪始终竖直朝下，只能绕竖直轴转；原有的单臂任务可以在 ALOHA 上打开，但脚本基线不会做。

## 已实现：模型写 ROS 2 程序（`action_space=ros2_code`）
- 数据流：模型回复一段 Python → 动作空间 `program` 取出程序 → `code_runner` 在容器里运行 → 程序的移动请求 → `core/program.py` 切成不超过 5 cm 的小段，逐段过安全层 → 执行层。程序结束后，退出码、输出末尾 4000 字和安全层的修改写进下一轮提示词。
- `code_runners/`（新的模块类别 `code_runner`）：接口在 `base.py`，实现 `ros2`。ROS 2 接口节点（`ros2_image/host.py`）和程序都在同一个容器里，平台只通过容器的标准输入输出收发消息，所以平台不依赖 ROS。`host.py` 由平台启动容器时送进去，只有改了消息定义（`skydive_interfaces`）才需要重建镜像。
- 隔离：`--network none`、只读文件系统、非 root、去掉全部 capabilities、限制内存、CPU 和进程数；不挂载本机目录。程序超时、按 HALT 或运行结束时，容器里除接口节点外的进程全部杀掉；容器没有反应时整个删除，下次自动重启。程序可能破坏同一容器里的接口节点，所以平台不信任容器发来的内容：检查格式和数值，再过安全层。
- ROS 接口：动作 `/move`、`/gripper`（自定义类型 `skydive_interfaces`）；话题 `/tcp_pose`、`/touching`、`/joint_states`、`/camera/<名>/image_raw|camera_info|pose`（标准类型）。双臂机器人的动作和状态加手臂名前缀，如 `/left/move`，两臂各自排队，可同时动。没有物体真值。只渲染程序订阅了的相机。
- 时间：程序运行时仿真按真实时间走（`sync` 模式也是），模型思考时照旧暂停。
- 模型 `program_file`：依次运行写好的程序文件。提示词模板 `program.md` 随动作空间自动选用。
- 限制：只能控制夹爪位置，要求 `controller=diff_ik` 或 `direct`；不支持 `run.pipelined=true`；容器外的 ROS 节点（如 RViz）连不进来。

## 尚未实施的设计（2026-12-21 确认）
要点：

- **插件式**：每类模块一个抽象接口，实现按名字注册；一个 YAML 文件描述一次实验，`type:` 选实现，命令行可覆盖；第三方模块用 `type: 包.模块:类名` 加载。
- **模块**：model、arm、end_effector、sim、scene、perception、sensor、action_space、controller（执行层，含直通）、safety、prompt、recorder、finetune、compute（算力位置）。
- **数据流**：感知+传感器 → 提示词 → 模型 → 动作空间（文本→目标）→ 安全层 → 执行层（约 100 Hz）→ 仿真后端或真机 → 新画面，进入下一轮。
- **时序**：`realtime`（仿真按真实时间走，模型慢机器人就等）和 `sync`（模型思考时仿真暂停，便于公平对比）。
- **Web 界面**：实时画面 + 大按钮控制面板（人、Skydive 或 Claude 电脑操控都能点）+ 任务输入与模块切换。


