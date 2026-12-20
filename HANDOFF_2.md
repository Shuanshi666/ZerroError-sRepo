# 接手文档 v2（2026-12-20 15:51）

> 接在 `HANDOFF.md`（对应提交 `23f6727`）之后。本轮任务：读 `logs/` 下 14:03–14:38 的实车日志，并行修复四个领域的问题，最后和 `git HEAD` 做 difftest，确认原来正确的输出没有变。
>
> **当前状态：** 4 个子 Agent 都在 15:47 左右因配额耗尽（429）中途停止。它们负责的文件都处于“已大量修改、但没有经过最终验证”的状态。`compileall` 能通过，**完整测试套件还没跑过**。所有改动都**没有提交**。

---

## 0. 基本约束（务必遵守）
- 环境是 Windows PowerShell 5.1：命令之间用 `;` 连接，不能用 `&&` 或 `||`。Python 路径：`.venv\Scripts\python.exe`。
- **禁止修改**以下目录：`code/core/*`、`code/scenes/elements/*`、`code/scenes/port_fog/*`、`code/scenes/vla/models/*`。
- 零回归基线：`f8b64a2`（27 个单元素场景，由 `tests/difftest_elements.py` 做 SHA-256 位级比对）。本轮对比的基线是 `HEAD = 23f6727`。
- 官方文档在 `相关文件/`：VLA 评分规则、单车 / 多车 API、综保区评分规则、连续场景评分规则。

---

## 1. 实车日志分析结论（已完成）

| 领域 | 日志 | 根因 |
|---|---|---|
| 连续场景 5 | `ContinuousSceneController_*` | ① 上下坡驻车结束后，从 `PARKING`（v=0）切到丁字路口时，throttle 直接从 0 跳到 0.24–0.35，产生 +17 m/s² 冲击；② 环形转弯 200 s 超时（剩 8 m），重启后又用了 189 s；连续转弯全程 < 5 m/s；③ 复杂路况超车在 end_d=50.3 m 处停死（障碍物距离 10 m，br=0.12）；④ 每帧耗时 10–14 ms，偶尔有 600–700 ms 的尖峰 |
| VLA T1 | `UnifiedVLAController_*1` | ① 锦汇华庭每栋楼是**两个单元，位于 ±0.36·L 处**（量取 PDF 第 2 页图 1 得到），8 m 方框中心在 clearance=4.2 m 处。旧代码瞄的是 720/734.5，实际应为 ≈(738.0, 58.6)，结果停在框外；② `_prepend_tangent_arc` 在转角大于 135° 时生成尖点，掉头撞上 G 栋南墙（-56.9 m/s²）；③ 转弯爬行 16.5 s：一是转角小于 3.5 m 的微边没做圆角，二是 `robust_longitudinal` 在 `super().compute()` **之前**设置的 `_in_high_gear=True`，被基类第 467 行（`speed<3.0` 时清零）覆盖了；④ 15 Hz 下 2 帧延迟导致起步和急弯制动超过 5 m/s²；⑤ `最迟在100秒内` 中的“最迟”没被识别，扣 20 分 |
| VLA T2/T3 | `*2`、`*3` | **实车上 `msg.obstacles` 每一帧都是空的**，违停车辆只能从 4 路环视相机看到（640×480，fov 120°，z=1.91）。T2 因此识别到 0 辆车，提交了 `[]`；T3 一头撞上 (21.53, -1.16) 处的停放车辆，又把远处的小字误读成 `102黄止三抢理`，并把其中的“黄”误判为 allow_only yellow |
| 综保区 V3 | `WarehouseLogisticsCoordinator_*` | ① `match_ego_to_lane` 每 tick 重复把 Vector2 转成 numpy 数组，tick 耗时 111–175 ms，导致 5 辆车全部卡在 1 挡；② 4 辆车冻结在 PARKING 长达 300–512 s，原因有：ds∈(2.2, 3.63] 的 HOLD 黑洞、尾随锥桶互锁、倒车时间太短、追尾静止的同伴车；③ Signal B 一直找不到：32 s 超时后把区域标记为“已覆盖”（实际是假覆盖）、存在盲区、在 Signal A 处清空了覆盖记录；④ `ob_axis_narrow` 处需要横移超过 2.6 m，而十字路口边界把横移量限成了 0 |

分析脚本在 `C:\Users\Swx0615\.gemini\antigravity\brain\28e2aa67-4cfe-405d-9161-93c388f21be2\scratch\`。

---

## 2. 已完成的改动

### 2.1 共享模块（协调者已改，**相对可靠**）
- `code/scenes/vla/vla_camera_projection.py`：新增像素反投影与多视角三角化函数：`pixel_to_world_ray`、`project_pixel_to_world_plane`、`triangulate_rays_2d/3d`、`resolve_all_camera_poses`。
- `code/scenes/vla/vla_planner.py`：
  - 楼门目标点改为 clearance=4.2，两单元对称偏移，`unit_num==2 → [东, 0, 西]`。
  - `_round_polyline_corners` 先把小于 3.5 m 的微边合并到交点再做圆角。
  - `_prepend_tangent_arc` 在转角大于 135° 时改为生成避开建筑物的侧向 U 形掉头。
- `code/scenes/vla/vla_perception.py`：
  - 时间短语补充“最迟 / 最晚 / 必须在 / 限…”等；尾部动作补充“停稳 / 停下”。
  - 新增 `extract_sticker_detections`、`normalize_rule_ocr_text`（可把 `102黄止三抢理` 修复为 `R02禁止三轮车`）。
  - 增强对远处 / 蓝色标牌的检测。
- `code/multiagent/road_graph.py`：
  - 车道几何预缓存，新增带空间索引的 `match_ego_to_lane` 和 `query_hard_border_indices_in_aabb`。
  - 窄门横移：过滤平行边界，横移上限动态提高到 10.5 m（两侧都不可通行时才回退到 SIDE_LINE），下游平台延长 4.2 m，并做了向量化。
- `code/multiagent/fleet_controller.py`：
  - 车道匹配改用空间索引，先用包围半径预筛选，再算 OBB 距离。
  - 修复：尾随障碍物互锁、HOLD 黑洞、对静止同伴车的制动 / 绕行、通用 `hold_stalled` 看门狗（3.8 s）、更长的倒车（3.2 s / 1.6 m/s）、窄门限速 2.6 m/s、急弯按航向变化降速。
- `code/multiagent/multiagent_runner.py`：在 ticks>0 时用 observation 合成 TaskState，每 tick 少一次 RPC；车辆数 ≥5 且 RPC 超过 48 ms 时，静止车改为隔 tick 轮询。

### 2.2 各领域专属文件（子 Agent 改的，**中途中断，状态未验证**）

| 子 Agent | 文件 | 改动量 | 中断时的状态 |
|---|---|---|---|
| 连续场景 | `code/scenes/continuous/continuous_runner.py`、`tests/test_continuous_runner.py` | +1698 / +682 行 | 一直在改 runner，**从未汇报过**，也没提交 `robust_longitudinal` 的需求 |
| VLA T1 | `vla_text_navigation.py`、新文件 `tests/test_vla_t1_fixes.py` | +1120 行 | 已提交诊断报告，正在核对 diff |
| VLA T2/T3 | `vla_parking_violation.py`、`vla_function_zone.py`、新文件 `tests/test_vla_t2_t3_vision.py` | 两个文件各 +2100～2400 行 | 正在做纯视觉检测、视觉避障、倒车脱困、T3 规则扫描；中断时在调试 T3 视觉轨迹投票 |
| 综保区 | `warehouse_coordinator.py`、`tests/test_multiagent_warehouse.py` | +470 / +363 行 | 16 个测试过了 14 个；**`test_warehouse_v2_full_completion` 和 `test_warehouse_v3_full_completion` 失败**，正在诊断 |

失败信息：
- v2：`sigs=[A,B,C] rb=True O=True crossed=set() berths={}`
- v3：`crossed={'Truck_A','Truck_B'} berths={'Berth_D':'Truck_B'}`

可能原因：fleet_controller 的急弯 2.6 m/s 限速使测试超出 tick 预算；`hold_stalled` 或静止同伴车判定与环岛排队 / 泊位接近的逻辑相互干扰；coordinator 的泊位分配有问题。

---

## 3. 尚未完成（待办，按优先级）

1. **先跑一遍全量测试，摸清现状**：
   ```powershell
   & .\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
   ```
   重点看 `test_continuous_runner`、`test_vla_t1_fixes`、`test_vla_t2_t3_vision`、`test_vla_all_tasks`、`test_vla_perception`、`test_multiagent_*`。如果某个专属文件改坏了，可以对照 `git diff HEAD -- <文件>` 判断是修补还是回滚。

2. **修复综保区 v2/v3 完成度测试**。可以先单独回退 fleet_controller 的急弯限速或 `hold_stalled`，定位是哪一项导致的。

3. **统一修改 `code/robust_longitudinal.py`（还没动）**。需求汇总如下：
   - **(T1) 2 挡重新锁定被基类覆盖**：新增 `_latched_low_v_high_gear`（倒车、force_hold、v<0.35、或 inst_accel>2.8 且 prev_th<0.025 时清除）。在 reconfirm 时间 ≥0.35 s 时锁定，**在 `super().compute()` 之后**重新设回 `_in_high_gear=True`；2 挡油门限制在 [0.045, 0.22]，且不超过 actual_throttle+0.10；inst_accel>2.8 时触发 TC 切油。
   - **(T1)** 第 328 行的阈值 `0.0032` 改为 `0.0025`。
   - **(T1+T2/T3) 15 Hz 保护**，只在 `0.045 <= dt <= 0.085` 时生效：
     - 收紧起步 jerk 豁免：`a_inst<0.75`、`a_est<0.75`、`Δa<0.55`。
     - 离合咬合时提前切油：`a_inst>=0.70` 且 `Δa>=0.55`，或 `a_inst>=2.2`。
     - 1 挡按车速分档封顶油门：v<0.55 → 0.0095/0.0115；<1.35 → 0.0105；<2.35 → 0.012；<3.4 → 0.0165。
     - ABS 的 speed_headroom 乘以 0.90。
   - **(T2/T3) 弯道限速 / CBC 提前介入**：`steer>0.40 且 v>2.4` 时 `v_cap=max(2.6, 5.5-4.2·(steer-0.40))`；CBC 阈值从 3.5 降到 2.4。**这一项必须用 `is_15hz` 做门控**，否则会拖慢 30 Hz 连续场景的连续转弯 / 环形转弯。
   - **(连续场景) 从 PARKING 切到 DRIVE**：在 `copy_full_state_from` 中，或在 `actual_gear==PARKING` 且 v<0.3 时，强制 `_in_high_gear=False`、`_latched_low_v_high_gear=False`、`_accel_throttle_cmd=0`、`_slope_deadzone_boost=0`，防止驻车后起步冲击。
   - 综保区：已确认不需要改动。
   - 改完后：27 个元素场景不受影响（它们不经过这个类）；但要回归 Port Fog、多车、连续场景、VLA 的所有测试。

4. **连续场景要验证的点**（子 Agent 没留下结论，需要自己核对 runner 的改动）：
   - 驻车后起步 |a|≤5；
   - 环形转弯少于 200 s；
   - 连续转弯车速提上来；
   - 超车在 50 m 处不再停死；
   - 每帧耗时降下来。

5. **VLA 要验证的点**：
   - G 栋二单元能进入目标框、停稳够时长、不撞墙；
   - `最迟在100秒内` 解析正确；
   - 15 Hz 下起步 |a|≤5；
   - T2/T3 在 `obstacles=[]` 时纯视觉能检测、三角化、避障；
   - `102黄止三抢理` 能修复成正确规则；
   - 原有用例（表 11 解析、B 栋一单元、障碍物模式下的 T2/T3）不回归。

6. **与 HEAD 做最终 difftest**（用户明确要求）：
   - 运行 `git diff HEAD -- code/core code/scenes/elements code/scenes/port_fog code/scenes/vla/models`，结果必须为空；`git diff f8b64a2 -- code/core code/scenes/elements` 也必须为空。
   - 运行 `python -m unittest tests.difftest_elements -v`，27 个元素场景必须位级一致。
   - 用 `git archive HEAD` 把 HEAD 导出到 scratch 目录，和当前工作区在相同的合成输入上对比：
     - 元素场景：SHA 完全一致；
     - Port Fog：两个路障全部完成，v≤20.5 km/h，|a|≤5；
     - 连续场景里原本正确的子场景（直行、环岛、变道、绿灯禁入、坡道驻车、十字路口）输出一致或不变差；
     - VLA 原有用例结果等价；
     - 综保区 v1/v2/v3 全部通过。

7. **收尾**：
   - `__pycache__/*.pyc` 已被 git 跟踪，提交前建议 `git checkout -- '*.pyc'`，或者确认这些文件需要提交。
   - 确认工作区里没有残留的临时文件；没有用户指示不要提交。

---

## 4. 子 Agent 对话记录（可查看细节）
- 连续场景：`0de50065-3d7a-46de-8fbd-7fd797c2898b`
- VLA T1：`4fb7ab9d-d25c-4804-a94b-799fe07dcb36`
- VLA T2/T3：`0f4ce4cf-7f0b-43c6-8cab-727b3f0d2e62`
- 综保区：`b7f93030-4f0e-4d29-9325-b127b0c6c967`

记录路径：`C:\Users\Swx0615\.gemini\antigravity\brain\<id>\.system_generated\logs\transcript.jsonl`。配额大约 4 小时 20 分钟后（约 20:10）恢复，届时可以用 send_message 让它们继续。
