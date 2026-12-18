# 原生车轮碰撞修复与导航闭环验证

## 修复范围

在隔离工作树修改 `c26_isaac/conversion/mecanum_candidate.py`：仅过滤车体简化包围盒与40个新建滚子刚体之间的碰撞，保留滚子与地面、外部障碍及其他自碰撞。此为工程碰撞近似，不代表当前实车几何或惯量已标定。原USD、驱动最大力0.5、阻尼20、模型权重均未修改。

依据为真实PhysX接触矩阵：原候选车体与滚子峰值约1309—9576N，定向过滤后这些接触为0且运动恢复。关闭整个articulation自碰撞的早期实验仅用于定位，未作为最终修复。

`test_mecanum_contacts.py` 先在真实USD SDK内失败（过滤集合为空，pytest结果1），修复后通过（结果0）；JUnit均保留。Isaac关闭可能覆盖进程退出码，因此验收读取pytest结果文件和JUnit，不仅依据外层进程exit0。相关纯回归314项通过。

## 时间步与保留的失败

1. 单一PhysicsScene修复步进错误，但未单独恢复运动。
2. 定向过滤在1/120秒步长恢复六方向运动，但停车残余仍超出后续冻结工程限制。
3. 滚子contact offset从默认改为1mm未解决残余，不采用。
4. articulation速度求解迭代从1增至4未解决残余，不采用。
5. PGS求解器虽降低垂直速度读数，却增大平面残余，不采用。
6. TGS步长1/480秒：六方向开发回放的平面运动和停车改善，垂直速度约从0.023m/s降至0.006m/s；原始速度读数完整保留，不以位置差替代。

停止工程限制在导航试跑前冻结：零目标后0.5—1秒窗口，3D车体速度≤0.01m/s、yaw速度≤0.01rad/s、轮缘线速度≤0.005m/s。这些是新增工程诊断限制，不替换原导航到达/安全验收，也不是实车停车资格。

## 真实轮驱动导航开发试跑

使用原CPU ONNX Worker、AStar及bounded_approach控制器；输出仅接入仿真车轮，运动中不写车体速度。空地图、精确仿真位姿与合成无遮挡雷达；不是独立多布局验证或实景定位。正式控制器到达门限仍为真实距离严格小于0.25m。

1/480秒试跑：前进/横移/斜向分别到达约0.243640/0.244678/0.243315m；显式停止在21个控制tick内触发。横移停止窗口yaw峰值0.012291rad/s超过冻结0.01限值，因此该轮整体失败，未放宽限值。

后续1/960秒仅改变时间步，限制保持原值；车体残余改善，但三次到达后的轮缘残余0.0060—0.0073m/s超限，整体仍失败。开启默认关闭的接触稳定化与原轨迹相同，未采用。驱动阻尼20降至1也未明显改善，未采用。

实际刚体质量显示车体5kg、各滚子0.001kg。以0.01kg滚子做单因素质量敏感性试验（仍为TGS、1/480秒、原驱动力与阻尼），三目标到达及显式停止全部通过同一冻结工程限制。该结果只支持“模型对质量假设敏感”，不证明10克是实车真值。因此新增显式可选 `roller_mass_kg` 参数并记入manifest，保留默认0.001kg，不静默替换旧配置。参数测试同样先失败后通过；真实SDK两项测试通过。

冻结0.01kg工程假设及源码后，更换目标方向：反向/右移/反向斜行到达距离分别0.245887/0.244493/0.240183m；传感器过期停止。四项均通过，停车窗口最大3D车体速度0.006427m/s、yaw速度0.004239rad/s、轮缘速度0.002920m/s，无到达误报。新目标仍在同一空地图，不能称为独立多布局验收。

同一源码与参数最终补测六方向：前进0.099293m、后退-0.099471m、左移0.097375m、右移-0.097495m、正转0.196809rad、反转-0.196943rad。六项停车均满足先前冻结限制。位移误差2cm/yaw误差0.04rad是此项开发检查容差，不是新增实车精度结论。原USD哈希和冻结源码哈希一致；独立新目标复验及六方向合计检查均无到达误报，但不合并成泛化成功率。

## 证据

统一目录 `.validation/unattended-20261023/`：

- `wheel-contact-pairs-r1.json`、`wheel-filtered-r1.json`：接触对因果定位。
- `contact-test-red.xml`、`contact-test-result.xml`：测试先失败后通过。
- `navigation-contact-regression.log`：314 passed，exit0。
- `wheel-fixed-validation-r1.json`：1/120秒六方向原始轨迹。
- `wheel-offset-r1.json`、`wheel-solver-r1.json`、`wheel-pgs-r1.json`：未采用的对照。
- `wheel-substep-r1.json`：1/480秒六方向逐步原始轨迹及实际刚体质量。
- `native-engineering-freeze.json`、`native-engineering-freeze-r2.json`：导航试跑前冻结配置与同一工程限值。
- `native-navigation-smoke-r3.json`：1/480秒试跑与停车失败。
- `native-navigation-smoke-r4.json`：1/960秒试跑，轮缘残余超限；对应acceptance为false、验收退出1。
- `native-navigation-smoke-r5.json`：开启稳定化仍失败，未采用。
- `wheel-damping-baseline-r1.json`、`wheel-damping-one-r1.json`：阻尼对照，未采用。
- `native-navigation-mass-r1.json`：单因素质量敏感性试验；当时源码指纹的验收通过。
- `native-engineering-confirmation-freeze.json`：新源码、10克工程假设与原限值冻结。
- `native-navigation-confirmation-r1.json`、`native-navigation-confirmation-acceptance.json`：新目标与传感器过期复验，4/4通过，验收退出0。
- `mass-test-red.xml`、`contact-test-result.xml`：质量参数先失败后通过，最终2项通过。
- `wheel-final-parameters-r1.json`、`wheel-final-parameters-acceptance.json`：最终参数六方向与停车6/6通过，退出0。
- `navigation-contact-regression-final.log`：最终源码314 passed，退出0。

可复现命令（在本隔离树，用既有Python311及Isaac运行时）：

```powershell
python -B .validation/unattended-20261023/native_navigation_frozen_confirmation.py --single-scene --output <新的绝对输出路径>
python -B .validation/unattended-20261023/verify_native_confirmation.py
```

第二条固定核查已归档的confirmation-r1输出及冻结源码，退出0。若复跑到新路径，应另存对应验收器并明确引用新输出；不能拿旧核查代替新运行验收。脚本为本机诊断产物，使用显式本机路径，不是可携带部署入口。

首两次导航接入失败分别为包子目录路径错误，以及误用限制反馈速度≤0.1m/s的合成benchmark包装器；失败日志保留。后续按正式控制器数据契约接入原始仿真反馈，没有裁剪反馈或放宽旧benchmark限制。

## 尚未完成

后续多障碍噪声/延迟压力测试6例仅2例到达、2例停车通过，整组未通过。见 `docs/native-multi-obstacle-stress-20261023.md`；本报告的有限工程通过结论不能扩大为鲁棒导航通过。

当前已达到“轮驱动运动恢复、空地图原导航闭环、显式停止与断流停止可运行”的工程开发效果。默认1克配置仍无停车合格结论；合格试跑必须显式选10克假设及1/480秒时间步、单一PhysicsScene。不能把仅更新生成器但不采用这些条件的旧入口说成已通过。

真实障碍布局、多种地面摩擦/载荷、噪声与延迟下的原生导航、安装实测参数、实车停车仍待验证。独立审查后端不可用，保留待审；本轮未重训、未操作Pi/STM32、未启动服务或烧录。此前v13只观察交付包未替换，工程候选没有进入实机动作出口。

路由doctor仍为配置CLI路径不存在；沿用用户主会话直接实现/测试授权。模型后端调用0，输入/输出token计量unknown。
