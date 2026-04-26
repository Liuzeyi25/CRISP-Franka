# FR3 HIL-SERL 快速启动（hil-serl-bofang）

目标：快速完成 FR3 控制链路（ROS2 控制器 + Flask Robot Server）和 HIL-SERL 训练链路（Actor + Learner）。

## 1. 前置条件（一次确认）

- Ubuntu 22.04 + ROS2 Humble。
- `~/franka_ros2_ws` 已编译，且包含 `serl_franka_controllers_ros2`。
- Conda 环境 `hil-serl-bofang` 可用：
  - 需要训练：确保已安装 `serl_launcher`。
  - 需要真机 env：确保已安装 `serl_robot_infra`。
- 网线插控制柜 **C2** 口（不是 X5）。
- Franka Desk：Unlock Joints + Activate FCI +（FR3）Execution 模式（绿灯）。

---

## 2. 每次开机后的最小流程

### Step 1: 网络准备（C2 DHCP）

终端 A：

```bash
FCI_NIC=enp129s0
sudo ip addr flush dev ${FCI_NIC}
sudo ip addr add 10.0.0.1/24 dev ${FCI_NIC}
sudo ip link set ${FCI_NIC} up
sudo dnsmasq --interface=${FCI_NIC} --bind-interfaces --dhcp-range=10.0.0.100,10.0.0.150,12h --no-daemon --port=0
```

- 看到 `DHCPACK` 后，记录 FR3 的 C2 IP（例：`10.0.0.105`）。
- 若已是静态 IP：跳过 `dnsmasq`，直接使用你的 `robot_ip`。

（可选）Desk 直连网段：

```bash
sudo ip addr flush dev ${FCI_NIC}
sudo ip addr add 192.168.0.100/24 dev ${FCI_NIC}
sudo ip link set ${FCI_NIC} up
```

### Step 2: 启动 ROS2 控制器

终端 B：

```bash
conda deactivate || true
source /opt/ros/humble/setup.zsh
source ~/franka_ros2_ws/install/setup.zsh

ros2 launch serl_franka_controllers_ros2 impedance.launch.py robot_type:=fr3 robot_ip:=10.0.0.105 load_gripper:=true
```

预期日志包含：

- `Successfully connected to robot`
- `CartesianImpedanceController activated`

### Step 3: 启动 Robot Server（Flask）

终端 C：

```bash
source /opt/ros/humble/setup.zsh
source ~/franka_ros2_ws/install/setup.zsh
conda activate hil-serl-bofang

cd /home/pine/bofang/hil-serl/serl_robot_infra/robot_servers
ROBOT_IP=10.0.0.105 FLASK_URL=127.0.0.1 bash launch_server_ros2.sh
```

- `launch_server_ros2.sh` 现在只会启动 `franka_server_ros2_v2.py`。
- 若需要覆盖其它参数，可在同一行追加环境变量，例如：

```bash
ROBOT_IP=10.0.0.105 FLASK_URL=127.0.0.1 bash launch_server_ros2.sh
```

### Step 4: 最小连通性验证

终端 D：

```bash
curl -X POST http://127.0.0.1:5000/getpos_euler
curl -X POST http://127.0.0.1:5000/jointreset
```

预期：

- `getpos_euler` 返回非零位姿。
- `jointreset` 返回成功信息，并看到机器人完成复位。

---

## 3. 启动训练（最短路径）

以 `examples/experiments/insert_the_stick` 为例。

### Actor（机器人侧）

终端 E：

```bash
conda activate hil-serl-bofang
cd /home/pine/bofang/hil-serl/examples/experiments/insert_the_stick
zsh run_actor.sh
```

### Learner（同机或远端 GPU 机）

终端 F：

```bash
conda activate hil-serl-bofang
cd /home/pine/bofang/hil-serl/examples/experiments/insert_the_stick
zsh run_learner.sh
```

---

## 4. 首次训练前建议（可选但推荐）

- 新任务先完成 `examples/experiments/insert_the_stick/config.py` 中的真实相机与位姿标定，再把 `REQUIRES_MANUAL_CALIBRATION = False`。

- 当前这份 checkout 默认使用手动键盘 reward 路线，不再依赖旧的 reward classifier 采集 / 训练脚本。
  录制示范时直接使用 `record_demos.py`，并在成功轨迹结束时按 `SPACE` 标记成功；需要将当前轨迹记为失败并结束时按 `f`。

- 录制示范（建议 20 条成功轨迹）：

```bash
cd /home/pine/bofang/hil-serl
PYTHONPATH=/home/pine/bofang/hil-serl/examples:/home/pine/bofang/hil-serl/serl_robot_infra:/home/pine/bofang/hil-serl/serl_launcher \
/home/pine/miniconda3/envs/hilserl/bin/python examples/record_demos.py \
  --exp_name insert_the_stick \
  --successes_needed 20 \
  --debug_spacemouse=True
```

- 这条启动方式会强制优先使用当前 `bofang/hil-serl` worktree 下的 `examples`、`serl_robot_infra` 和 `serl_launcher`，避免串到别的 editable 安装。

- 如果只想走最直接的命令，也可以：

```bash
conda activate hil-serl-bofang
python /home/pine/bofang/hil-serl/examples/record_demos.py --exp_name insert_the_stick --successes_needed 20
```

---

## 5. 快速排错

- 控制器起不来：检查 C2 网口、FCI 是否在 Execution。
- API 全零/报错：先确认控制器正常，再确认 Robot Server 正确获取状态。
- 机器人红灯停机：先 clearerr，再降低阻抗刚度与每步位姿变化量。
- ROS2 包找不到：重新 `source /opt/ros/humble/setup.zsh` 和 `source ~/franka_ros2_ws/install/setup.zsh`。

---

最后更新：2026-04-20
