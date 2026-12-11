# AIC 智能驾驶感知与决策仿真专项赛 —— 河南理工大学 Zero Error 团队

本项目为 **河南理工大学 Zero Error 团队** 参加 **AIC·智能驾驶感知与决策仿真专项赛**（基于 MetaCar / 元动力智能网联仿真平台）的完整算法代码仓库，包含统一核心规控架构、27 个单元素驾驶场景控制器、VLA 文本导航与规范停车系统、自研轻量化本地视觉模型训练与推理链路，以及离线物理回归测试套件。

---

## 目录结构

```text
.
├── code/
│   ├── core/                        # 通用核心感知、规划、横纵向控制与泊车框架
│   │   ├── config.py                # 车辆参数与控制/感知/泊车配置数据类
│   │   ├── geometry.py              # 坐标变换、MetaCar 航向约定、2D OBB 碰撞检测
│   │   ├── path_utils.py            # 参考线重采样、Frenet 投影、曲率/坡度与换道轨迹
│   │   ├── lateral_controller.py    # Pure Pursuit + Stanley 混合横向与倒车控制
│   │   ├── longitudinal_controller.py # 6 状态机纵向控制、|a|<=5 加速度保护与坡道前馈
│   │   ├── perception.py            # 障碍物投影、VRU/汇入间隙检测、红绿灯与限速解析
│   │   ├── parking.py               # 垂直/平行/异形/坡道四模式 OBB 避障泊车规划与控制
│   │   └── runner.py                # SceneAPI 统一运行器与遥测/诊断日志导出
│   └── scenes/
│       ├── elements/                # 27 个单元素考核场景独立控制器 (e01 ~ e27)
│       └── vla/                     # VLA 文本导航、本地 OCR 语义解析与视觉模型训练
│           ├── models/              # 自研训练的 OpenCV XML 轻量模型与评估元数据
│           ├── vla_perception.py    # 本地 OCR 封装、中文指令解析、模糊匹配与轻量分类器
│           ├── train_vision_model.py # 合成数据生成与 OpenCV XML MLP 复现训练脚本
│           └── vla_text_navigation.py # VLA 文本导航与规范停车端到端主控程序
├── tests/                           # 离线物理仿真、日志复现与视觉/OCR 单元测试 (43 项)
│   ├── test_core_controllers.py
│   ├── test_regression_fixes.py
│   ├── test_vla_perception.py
│   └── test_vision_model.py
├── logs/                            # 运行时自动生成的逐帧遥测 CSV 与文本诊断日志
├── requirements.txt                 # Python 直接依赖锁定清单
└── HANDOFF.md                       # 开发迭代与调试交接记录
```

---

## 一、运行说明

### 1. 运行环境要求

- **操作系统**：Windows 10 / 11（已于 Windows PowerShell 实测验证，亦兼容 Linux）
- **Python 版本**：**Python 3.11**（团队开发与验证版本为 `Python 3.11.9`）
- **硬件要求**：纯 **CPU** 即可实时运行全部 27 个单元素场景与 VLA 本地视觉/OCR 推理，**无需 GPU**，**无需联网调用云端 API**
- **仿真平台**：MetaCar（元动力智能网联仿真客户端）

### 2. 环境配置与依赖安装

在仓库根目录下创建虚拟环境并安装锁定依赖：

**Windows (PowerShell)：**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / macOS (Bash)：**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. 运行 27 个单元素场景（`e01` ~ `e27`）

运行步骤：
1. 启动 MetaCar 仿真客户端并加载目标考核场景；
2. 激活虚拟环境后，在仓库根目录执行对应的单元素脚本（脚本内部通过 `metacar.SceneAPI().connect()` 连接本地仿真服务）：

```powershell
# 示例：运行场景 01（车辆直行）
python code/scenes/elements/e01_straight.py

# 示例：运行场景 18（十字路口通行）
python code/scenes/elements/e18_crossroad.py

# 示例：运行场景 23（异形车道泊车）
python code/scenes/elements/e23_irregular_parking.py
```

#### 单元素场景脚本完整清单

| 编号 | 脚本路径 | 场景名称 | 核心能力要点 |
| :---: | :--- | :--- | :--- |
| e01 | `code/scenes/elements/e01_straight.py` | 车辆直行 | 车道保持、60 km/h 限速巡航、平顺加减速 |
| e02 | `code/scenes/elements/e02_stop.py` | 车辆停止 | 停止线精准停靠并静止保持 ≥ 5 s |
| e03 | `code/scenes/elements/e03_follow.py` | 车辆跟随 | 变速前车自适应跟车，保持 ≥ 5 m 安全车距 |
| e04 | `code/scenes/elements/e04_emergency_stop.py` | 车辆紧急停止 | 前车急停工况下的平滑紧急制动与 5 m 驻停 |
| e05 | `code/scenes/elements/e05_right_angle_turn.py` | 直角转弯 | 90° 弯道曲率前瞻降速与零压线过弯 |
| e06 | `code/scenes/elements/e06_u_turn.py` | U 型弯 | 大曲率掉头弯道轨迹跟踪与车道边界约束 |
| e07 | `code/scenes/elements/e07_continuous_turn.py` | 连续转弯 | 连续高曲率 S 弯动态限速与稳态转向控制 |
| e08 | `code/scenes/elements/e08_circular_turn.py` | 环形转弯 | 长圆弧持续大曲率贴线稳定循迹 |
| e09 | `code/scenes/elements/e09_speed_limit.py` | 限速行驶 | 限速标志识别（`SpeedLimit\|xx`）与动态控速 |
| e10 | `code/scenes/elements/e10_ramp.py` | 匝道行驶 | 主路驶入匝道曲率/标志控速与防压线保护 |
| e11 | `code/scenes/elements/e11_lane_change.py` | 车辆变道 | 虚线区五次多项式平滑换道、转向灯与邻道间隙检测 |
| e12 | `code/scenes/elements/e12_auxiliary_road.py` | 辅路驶入、驶出 | 隔离辅路进出、边界净空保持与汇入间隙判断 |
| e13 | `code/scenes/elements/e13_roundabout.py` | 环岛驶入、驶出 | 环岛前瞻降速、环内车流让行与出环转向灯控制 |
| e14 | `code/scenes/elements/e14_left_overtake.py` | 左侧车道超车 | 左侧借道超车五次多项式规划与安全回归原车道 |
| e15 | `code/scenes/elements/e15_complex_overtake.py` | 复杂路况超车 | 密集多车环境邻道空档评估、换道前动态中止与连续超越 |
| e16 | `code/scenes/elements/e16_slope_parking.py` | 上下坡驻车 | 15° 上下坡重力前馈、≤ 0.20 m 精准停靠与防溜坡驻停 |
| e17 | `code/scenes/elements/e17_t_junction.py` | 丁字路口通行 | 无信号丁字路口 4.5 s 二维冲突预测与迟滞让行 |
| e18 | `code/scenes/elements/e18_crossroad.py` | 十字路口通行 | 转向意图推断、远端灯杆镜像、左/右/直行灯相识别与 0~3 m 停线 |
| e19 | `code/scenes/elements/e19_unprotected_left.py` | 无保护左转 | 信号灯停行控制与对向直行车流到达/净空时间窗让行 |
| e20 | `code/scenes/elements/e20_pedestrian_right.py` | 有行人右转 | 斑马线及右转通道行人/非机动车（VRU）零碰撞让行 |
| e21 | `code/scenes/elements/e21_vertical_parking.py` | 垂直车道泊车 | 空车位筛选、无压双黄线三段式倒车入库与 5 s 保持 |
| e22 | `code/scenes/elements/e22_parallel_parking.py` | 平行车道泊车 | 窄车位 S 型曲线倒车入库、OBB 扫掠避障与 5 s 保持 |
| e23 | `code/scenes/elements/e23_irregular_parking.py` | 异形车道泊车 | 道路坐标系锚定防上台阶、近平行/斜列车位自动入库 |
| e24 | `code/scenes/elements/e24_slope_bay_parking.py` | 斜坡泊车 | 15° 坡道平行车位泊车、坡度前馈与加强防溜坡制动 |
| e25 | `code/scenes/elements/e25_green_no_entry.py` | 绿灯禁行 | 路口出口拥堵检测，绿灯出口堵塞时于停止线前禁止驶入 |
| e26 | `code/scenes/elements/e26_merge_in.py` | 车辆汇入 | 匝道/辅道主路车流间隙评估、速度匹配与安全合流 |
| e27 | `code/scenes/elements/e27_cut_out.py` | 车辆切出 | 前方静态障碍物/锥桶局部绕障轨迹规划与目标车道切出 |

### 4. 运行 VLA 文本导航与规范停车场景

在 MetaCar 中加载 VLA 场景后执行：

```powershell
# 标准运行（自动读取前视摄像头图像并通过本地 RapidOCR 识别路牌指令）
python code/scenes/vla/vla_text_navigation.py

# 可选：离线/调试模式下通过 --instruction 直接指定中文指令文本
python code/scenes/vla/vla_text_navigation.py --instruction "在100秒内到达锦汇华庭B栋一单元门口，并且全程不得超过30km/h"
```

### 5. 复现训练自研轻量化视觉模型

仓库 `code/scenes/vla/models/` 已包含训练完成的模型权重（`.xml`）及评估报告（`.json`）。如需从零完整复现训练，运行：

```powershell
# 使用默认随机种子 (seed=42) 与默认样本量 (300/类) 完整复现训练
python code/scenes/vla/train_vision_model.py

# 可选参数：自定义输出目录、每类合成样本数、真实标注样本混合微调目录
python code/scenes/vla/train_vision_model.py `
  --out-dir code/scenes/vla/models `
  --samples-per-class 300 `
  --seed 42
# 若提供真实标注裁剪图像，目录结构应为 <real_data_dir>/<task>/<class>/*.png
# 可追加：--real-data-dir <path_to_real_crops>
```

### 6. 运行离线单元测试与回归验证

无需启动 MetaCar 客户端，可直接运行离线物理闭环、实车日志复现与 VLA 感知测试套件：

```powershell
# 运行全部 4 个测试文件（共 43 个测试用例）
python -m unittest discover -s tests -v

# 单独运行核心控制与实车日志回归测试（29 个测试用例）
python -m unittest tests.test_core_controllers tests.test_regression_fixes -v

# 单独运行 VLA 文本解析、OCR 与轻量化视觉模型测试（14 个测试用例）
python -m unittest tests.test_vla_perception tests.test_vision_model -v

# 全仓库字节码语法检查
python -m compileall -q code tests
```

### 7. 运行日志与诊断产物

每次通过 `SingleVehicleRunner` 运行任意场景控制器后，系统会在 `logs/` 目录下自动输出两类文件：
- `logs/<ControllerName>_latest.csv`：逐帧记录仿真时间、自车位姿 `(x, y, yaw)`、车速、滑动窗口/瞬时加速度、油门/刹车/转向/档位等遥测字段，便于复盘加速度 `|a| <= 5.0 m/s²` 与轨迹精度；
- `logs/<ControllerName>_diag.txt`：记录静态地图路线、红绿灯分组与灯相决策、泊车候选车位评分与状态跳转日志。

---

## 二、依赖和模型清单

### 1. Python 依赖清单

#### （1）直接依赖（`requirements.txt`）

| 依赖包 | 锁定版本 | 用途说明 |
| :--- | :---: | :--- |
| `metacar` | `0.4.0` | MetaCar 仿真平台官方 Python 通信与控制 SDK（`SceneAPI`、`SimCarMsg`、`VehicleControl`、`VLAExtensionOutput`） |
| `metacar-multiagent` | `0.1.3` | MetaCar 多智能体仿真官方扩展 SDK |
| `numpy` | `2.4.6` | 数值计算、Frenet 轨迹插值、OBB 几何运算、HOG 特征与轻量 MLP 矩阵运算 |
| `opencv-python` | `5.1.0.95` | 摄像头图像解码、ROI 预处理、HSV/LAB 色彩空间转换与 `cv2.FileStorage` XML 模型序列化 |
| `pydantic` | `2.14.4` | MetaCar SDK 数据模型校验与结构化序列化依赖 |
| `rapidocr-onnxruntime` | `1.4.4` | 本地离线中文/英文 OCR 推理引擎（用于 VLA 路牌与提示文本识别） |

#### （2）主要传递运行时依赖（`.venv` 实测锁定版本）

| 依赖包 | 实测版本 | 来源 / 用途 |
| :--- | :---: | :--- |
| `onnxruntime` | `1.32.0` | RapidOCR 底层本地 CPU ONNX 推理后端 |
| `shapely` | `2.2.0` | RapidOCR 文本框多边形后处理依赖 |
| `pyclipper` | `1.4.0` | RapidOCR DBNet 文本框膨胀扩展计算依赖 |
| `pillow` | `13.0.0` | 图像格式处理及测试中合成中文路牌图像渲染 |
| `PyYAML` | `6.0.4` | RapidOCR 配置文件解析 |
| `pydantic_core` | `2.14.4` | Pydantic Rust 核心校验引擎 |
| `tqdm` / `colorama` | `4.70.1` / `0.4.6` | 终端日志与进度显示辅助依赖 |

### 2. 模型清单

本项目**全部模型均在本地 CPU 离线运行**，不使用任何云端大模型 API 或在线推理服务。模型分为“团队自研训练模型”和“第三方开源预训练 OCR 模型”两类：

#### （1）团队自研训练模型（位于 `code/scenes/vla/models/`）

| 模型文件 | 大小 | 模型结构与格式 | 任务与类别 | 输入特征与维度 | 训练数据与评估指标（元数据实测） |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `color_badge_model.xml`<br>（配套 `color_badge_meta.json`） | `137.85 KB`<br>(`141,157 B`) | 单隐层 ReLU MLP (`hidden_dim=64`，自定义 `opencv_xml_mlp_v1` XML 存储) | 车辆功能区颜色标识分类（6 类：`blue`, `red`, `green`, `yellow`, `white`, `none`） | HSV 直方图 + LAB 颜色矩 + 中心加权对比度（`138` 维） | 可复现相机退化合成集 `1,440` 训练 / `360` 验证（`seed=42`）；验证集准确率 **`99.17%`**；平均单图推理耗时 **`0.916 ms`** |
| `vehicle_type_model.xml`<br>（配套 `vehicle_type_meta.json`） | `845.38 KB`<br>(`865,674 B`) | 单隐层 ReLU MLP (`hidden_dim=96`，自定义 `opencv_xml_mlp_v1` XML 存储) | 车辆外观类型分类（5 类：`tricycle`, `sedan`, `suv`, `truck`, `bus`） | OpenCV + NumPy HOG 描述子 + 宽高比 + 轮廓紧致度 + 轮拱统计（`568` 维） | 可复现相机退化合成集 `1,200` 训练 / `300` 验证（`seed=42`）；验证集准确率 **`99.67%`**；平均单图推理耗时 **`1.289 ms`** |

> 注：上述两款模型均由 `code/scenes/vla/train_vision_model.py` 从零训练生成，可在数秒内完整复现；当模型文件缺失时，`LightweightVisionClassifier` 亦内置纯规则几何/HSV 降级回退逻辑以保障系统鲁棒性。

#### （2）第三方开源预训练模型（随 `rapidocr-onnxruntime==1.4.4` 安装包内置）

| 模型文件 | 大小 | 来源架构 | 推理后端 | 任务说明 |
| :--- | :---: | :--- | :---: | :--- |
| `ch_PP-OCRv4_det_infer.onnx` | `4.53 MB`<br>(`4,745,517 B`) | PaddleOCR PP-OCRv4 | ONNX Runtime (CPU) | VLA 路牌/告示牌中英文文本区域检测 |
| `ch_PP-OCRv4_rec_infer.onnx` | `10.35 MB`<br>(`10,857,958 B`) | PaddleOCR PP-OCRv4 | ONNX Runtime (CPU) | VLA 路牌/告示牌中英文文字内容识别 |
| `ch_ppocr_mobile_v2.0_cls_infer.onnx` | `571.8 KB`<br>(`585,532 B`) | PaddleOCR Mobile v2.0 | ONNX Runtime (CPU) | 倾斜/倒置文本行方向分类校正 |

---

## 三、第三方资源说明

本项目遵循赛事合规要求，所用全部第三方 SDK、开源库及预训练模型均透明列明如下：

| 资源名称 | 版本 | 官方来源 / 仓库 | 开源协议 | 在本项目中的使用范围与边界 |
| :--- | :---: | :--- | :---: | :--- |
| **MetaCar Python SDK** (`metacar`, `metacar-multiagent`) | `0.4.0` / `0.1.3` | [YDL-Simulation/autodrive_api_python](https://github.com/YDL-Simulation/autodrive_api_python) | MIT | 赛事官方仿真接口，仅用于接收仿真传感器/真值消息与下发车辆控制指令及 `VLAExtensionOutput` |
| **RapidOCR & PP-OCRv4 ONNX 模型** (`rapidocr-onnxruntime`) | `1.4.4` | [RapidAI/RapidOCR](https://github.com/RapidAI/RapidOCR)（权重源自 PaddleOCR PP-OCRv4） | Apache-2.0 | 仅用于本地离线提取摄像头路牌中的原始文字框与字符串；后续中文导航指令语义解析、实体匹配、决策与规划均由团队自研完成 |
| **ONNX Runtime** (`onnxruntime`) | `1.32.0` | [onnxruntime.ai](https://onnxruntime.ai) | MIT | 作为 RapidOCR 的本地 CPU 算子执行后端 |
| **OpenCV** (`opencv-python`) | `5.1.0.95` | [opencv/opencv-python](https://github.com/opencv/opencv-python) | Apache-2.0 | 基础图像解码、色彩空间转换、形态学预处理及 XML 参数读写 |
| **NumPy** (`numpy`) | `2.4.6` | [numpy.org](https://numpy.org) | BSD-3-Clause | 矩阵运算、向量化几何计算、HOG 特征与自研 MLP 反向传播计算 |
| **Pydantic** (`pydantic`) | `2.14.4` | [pydantic/pydantic](https://github.com/pydantic/pydantic) | MIT | MetaCar SDK 依赖的数据结构定义与校验库 |
| **Shapely / Pyclipper / Pillow / PyYAML** | `2.2.0` / `1.4.0` / `13.0.0` / `6.0.4` | 对应上游开源社区 | BSD-3-Clause / MIT / MIT-CMU / MIT | RapidOCR 运行时依赖及离线测试中合成中文测试路牌图像渲染 |

**合规性声明**：
1. 本项目**未调用任何第三方云端 API**（无在线 LLM、无在线 VLM、无云端 OCR 服务），可在完全断网的评测机环境下稳定运行；
2. 本项目**未使用任何第三方闭源规控代码或预训练端到端自动驾驶策略模型**，全部路径规划、行为决策、横纵向控制与自动泊车算法均由参赛学生独立设计与编写。

---

## 四、学生原创贡献说明

本仓库 `code/` 与 `tests/` 目录下的全部源代码及自研轻量视觉模型训练流水线均由 **河南理工大学 Zero Error 团队** 成员独立设计、编码、调参并验证，核心原创贡献如下：

### 1. 模块化通用自动驾驶核心规控架构（`code/core/`）

- **MetaCar 坐标系适配与 OBB 几何引擎**（`code/core/geometry.py`、`code/core/config.py`）：针对 MetaCar 顺时针 `ori_z` 航向角及 Unity 欧拉角回卷特性建立统一几何变换层，实现基于分离轴定理（SAT）的二维有向包围盒（`OBB2D`）碰撞检测与最小净空计算。
- **参考线提取与局部轨迹生成**（`code/core/path_utils.py`）：实现全局路线等弧长重采样、平滑曲率与纵向坡度估计、航向一致性车道匹配（解决双向车道误匹配问题）及五次多项式横向偏移平滑换道/超车轨迹生成器。
- **混合横向跟踪与防压线控制器**（`code/core/lateral_controller.py`）：自主设计速度自适应 Pure Pursuit 与 Stanley 融合转向律，结合前瞻曲率前馈、基于实时车宽与车道边线的动态安全限幅，以及倒车专用 Pure Pursuit 控制器。
- **高平顺性纵向控制器与 `|a| <= 5.0 m/s²` 舒适性保护**（`code/core/longitudinal_controller.py`）：设计 6 状态机（`ACCEL` / `CRUISE` / `DECEL` / `PRECISION_STOP` / `HOLD` / `REVERSE`），原创加入两段式柔和起步、在线车辆动力学增益辨识、触发加速度保护阈值时的瞬时清零防超调机制，以及融合 `pose_gnss` 俯仰角与道路坡度的 15° 坡道重力前馈与精准停靠算法。
- **多目标感知与交叉口信号灯监控器**（`code/core/perception.py`）：修复仿真障碍物局部坐标系速度向世界坐标系的转换，实现前车跟车、VRU 行人冲突预测、邻道空档评估、限速牌解析；原创设计 `TrafficLightMonitor`，完成跨路口四杆灯组空间聚类、远端灯组停止线镜像、实测专用左/右转箭头灯识别、绿灯出口拥堵判定，以及“首灯锁定—过线清零”防二次误停机制。
- **四模式碰撞与压线感知自动泊车系统**（`code/core/parking.py`）：面向垂直、平行、异形（斜列）及 15° 坡道四类车位，原创设计正/倒车圆弧与延长引导组合轨迹规划器、全轨迹 `OBB2D` 扫掠碰撞与压双黄线代价评分模型，以及面向异形车道的“行车道坐标系锚定与内侧马路牙子约束”算法，彻底避免泊车过程中爬上台阶。
- **统一仿真运行与自动化诊断体系**（`code/core/runner.py`）：封装 `BaseSceneController` 与 `SingleVehicleRunner`，自动采集逐帧控制遥测 CSV 与关键场景文本诊断日志，支撑数据驱动的闭环问题定位。

### 2. 27 个单元素考核场景专项决策策略（`code/scenes/elements/e01 ~ e27`）

- 在复用 `code/core/` 核心框架的基础上，针对 27 个独立赛题的扣分项与边界条件（如红绿灯 0~3 m 精准停线、无保护左转对向车流时间窗预测、有行人右转零碰撞保护、密集车流左超车动态中止、上下坡 ≤ 0.20 m 误差驻车、绿灯禁行、匝道汇入与静态障切出等），逐一设计状态机编排、安全阈值与场景专有参数。

### 3. VLA 文本导航、语义解析与自研轻量化视觉训练链路（`code/scenes/vla/`）

- **离线中文导航指令与功能区规则解析器**（`code/scenes/vla/vla_perception.py`）：基于多帧 OCR 投票稳定器（`OCRStabilizer`）与规则语义解析，从噪声路牌文本中提取时限、限速、目标位置与动作短语，构造标准 `VLAExtensionOutput`；实现基于归一化编辑距离的建筑物名称模糊匹配及 OBB 违停几何判定。
- **端到端 VLA 文本导航与规范停车控制器**（`code/scenes/vla/vla_text_navigation.py`）：串联“前视相机路牌 OCR -> 指令语义解析 -> 2D 占据栅格 A* 全局路径规划 -> 限速安全巡航 -> 目标点停靠或空车位自动筛选与规范泊车”完整状态机闭环。
- **可复现合成数据与纯 NumPy/OpenCV 轻量视觉训练框架**（`code/scenes/vla/train_vision_model.py`）：自主设计多视角/光照/噪声/模糊退化合成数据生成器、HSV/LAB 与 HOG 人工视觉特征提取管线、纯 NumPy Adam 反向传播训练器及 `cv2.FileStorage` XML 权重序列化格式，实现毫秒级 CPU 推理并支持真实标注图像混合领域自适应训练。

### 4. 离线物理仿真与实车日志回归测试体系（`tests/`）

- 自主构建覆盖纵横向动力学、15° 坡道停靠、真实 MetaCar 遥测日志复现（换道、超车、四杆红绿灯、垂直/异形泊车防压线防上台阶、加速度保护）以及退化中文路牌 OCR 与自研视觉模型的 43 项自动化单元测试，确保每次算法迭代可量化回归、不破坏已通过场景。
