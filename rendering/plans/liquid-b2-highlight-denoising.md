# B2：高光收敛与保边降噪

<!-- B2_FINAL_STATUS_BEGIN -->
## 当前结果：本批冻结场景验收通过

本批以“高光颗粒明显减少，同时保住亮度、轮廓和折射细节”为目标，实际新采完整300帧×8批影片及四case2304静态子采集，共4704接受批次、65会话关闭资源0。53 GPU回归、原20项数值门槛及两项细节保护均通过；root另对新HDR档案独立复算噪声、亮度、折射对比及误差，结果一致。实际指标为高光std下降65.29%、主场景四ROI亮度偏差最大约0.102%、控制斜边最大位移0.0200px、≥2px折射纹理对比保留99.956%。

配置为每时刻8批独立FP32 HDR、C16×F8、32事件、真实OIDN全图strength0.1，不跨时间平均。核心bee71e05e68fe84a885871d3038a3f7581959f0a、冻结产品a2ccbfa5483e1593f5019c1b6617ba860fc8032efa6d2dff4e05260248de69c7；源/产品完整性、原始数组、视频及复现入口见[B2结果](../results/liquid-quality-b2/README.md)。指标适用于本次预声明场景和finite-native参考；Q04同成本质量失败继续关闭，Q07时域稳定未实现。下文按实施节点保留历史记录，当前状态以本节为准。
<!-- B2_FINAL_STATUS_END -->

用户验收目标：高光颗粒明显减少，同时保住亮度、轮廓和折射细节。使用codex/rendering，基线d81f88c3。沿用25项CSV稳定ID，当前实施Q03—Q06，不把Q07时域重投影或Q08纹理足迹过滤标成已完成。

## 验收方法与门槛

先冻结B1产物组合08c90e4feaa3268c7f6639d90ff62d0c6011c01f38077d98e12b4c4153d16f9a及源代码。固定几何、镜头、曝光、光照、时间点；预先声明高光/轮廓/折射纹理ROI和种子，不能看结果后挑选有利区域。高采样原生自参考须注明身份和有限采样误差，解析参考继续单独保留。

- 高光颗粒：至少8个种子的固定镜头对照，累积后高光ROI噪声标准差目标比单批下降至少50%；最终降噪结果同时对高采样参考测RMSE，防止仅把亮点抹掉获得低方差。若目标未达标，明确记录并继续改采样。
- 亮度：高光及物体整体ROI平均线性亮度相对高采样参考偏差目标不超过3%，不锁住单张噪声图的偶然亮度；曝光和显示变换完全固定。
- 轮廓：受控斜边/透明边界的定位偏移不超过0.5像素；轮廓带误差不得明显劣于B1，结合参考自身收敛误差解释结果。
- 折射细节：预声明的至少2像素宽线条/棋盘格区域，局部对比度目标保留参考的90%以上，结构误差不因降噪明显增加；同时目检重影和过度平滑。
- 保留raw单批、HDR累积、降噪三档曝光前浮点图与同曝光PNG；独立报告样本数、有效采样、库/设备、耗时、显存和事件截断。辅助图必须与RGB覆盖/累积匹配。
- 动画：每个原轨迹时间点保持物理状态不变，独立采样累积后再降噪；完成10秒300输出帧，记录实际子采集数。禁止直接平均不同视频帧代替运动重投影。仍需报告残余闪烁，B2不能声称Q07已完成。
- 原有Snell、TIR、Beer、多层介质、frame112、薄层、二面角、失败后旧HDR不可读和资源清零持续回归。禁止为了通过画质指标修改光照/曝光/材质或关闭严格介质检查。

门槛是本批实现目标，未实测前不得写成已通过。场景不适合某项解析量时，要说明并用已冻结的适当控制场景验证，不能暗改门槛。

## 依赖与派工

| Agent | 当前单元 | 文件边界 | 首次交付 |
| --- | --- | --- | --- |
| liquid_hdr | Q03 HDR独立累积，再Q04方差/自适应 | 现有native.py、原生C/C++公共接口/Context/资源/descriptor、transport GLSL、progressive/linear管线及绑定/测试 | 稳定状态下推进独立采样序列、线性FP32累积；改变状态或失败正确失效；随后按有效预算实现自适应 |
| liquid_materials | Q05 AOV引导数据 | 新guides专用GLSL/Python/C++模块、独立AOV合同与测试；公共文件接线由hdr串行应用 | 匹配RGB采样/累积的反照率、世界法线等；镜面/透明路径追首个非delta命中，不能用首界面ID冒充折射目标 |
| liquid_geometry | Q06 OIDN与独立B2画质验证 | 新降噪/度量公共模块、依赖适配、B2场景与影片/结果文件；不改核心shader/C++ | 先冻结B1和验收ROI；查验官方OIDN可用性与许可，开发真实降噪模块，待Q03/Q05后完成三档静帧与影片 |
| root | 集成、验收、CSV、提交 | plans、索引、结果集成；必要的小型接线协作 | 每单元完成后更新进度/提交/实际demo，GPU单队列，保留全部原需求与已有用户文件 |

先在消息中约定Q03/Q05的binding、读回接口、采样推进与AOV累积协议，不能两个Agent同时修改公共文件。材料Agent可交新header/inc给HDR接线，或在HDR短暂冻结窗口内顺序整合，不用争抢同一renderer.cpp/native.py。

Q03不能只平均固定seed的同一张图；每次累积要有新样本。Q04必须有最小样本与最大预算，注意稀有反射/透射分支，不能靠裁掉亮点减方差。Q05的引导图需明确采样、坐标与路径语义，噪声引导不能谎称cleanAux。Q06使用可追溯的OIDN真实滤波；依赖缺失明确报错，不伪造成功输出；raw始终可用，降噪输出独立标注。

累积与降噪默认关闭，现有B1调用保持语义。未支持的组合明确拒绝。大视频、下载依赖、二进制和运行环境仅放conversation artifact目录；仓库保留脚本、合同、测试和简短结果。

GPU编译、测试与捕获单队列由root授权。CPU独立模块可并行。共享index由root审阅并串行提交，Agent不自行git add/commit。保留3个现有无关untracked文件。数据/成果放liquid_research/quality_b2。

## 进度

本计划先提交，再启动三个Agent。派工后Q03/Q05/Q06进入进行中；Q04在Q03验收后开始，不提前报完成。最终按用户目标报告噪声、亮度、轮廓和折射细节四项是否达到，不能仅报告API可运行。


## Q03—Q05功能验收节点

核心实现已提交至765bca5059c476346ce835d17683283cea8d72bc。Q03独立累积、Q05终点引导与Q04真实自适应的功能通过；Q06正式四场景和300帧画质验收仍在采集中。不能把本节点当作最终画质通过。

Q04默认关闭。DielectricAdaptiveSampling默认独立pilot4批，生产最少4批、最多16个全局批，按固定每4批探索。pilot在独立RNG域估计方差并冻结分配，生产观测不决定自身停止，pilot不进入最终RGB/AOV分母。实际计数和成本包含pilot；有限探索不保证捕获每个罕见事件。

read_sampling_stats提供逐像素实际生产count、冻结目标、pilot矩、活动mask及两阶段真实camera/path/ray/shadow/wall统计。停止像素不发采样射线，raw为alpha0/guide全0，mean按此前有效count保留。read_linear_batch和raw guides对partial默认拒绝；实验读取须显式allow_partial并配同曝光mask。完整mean始终按每像素生产count积分，不能用全局批数补零平均。

root复跑native345项：258执行通过、87按GPU/SDK条件跳过；新Q04五项GPU和B1/Q03/Q05原27项设备回归均通过，后者启用SyncVal，另有混合active/skip同步验证。实际validation0错误/警告，关闭资源归零。详细源码/91个二进制文件hash与日志在quality_b2/q04-manifest.json。

最终DLL为dc56701ec4808f9c87cdef9d1bc99d7f8fd0e7976d5702000aecb08c47c9a482。manifest按其newline算法计算组合ffe1486b417aa65c97dc52d0b3bf2c30a9ac0323a4f01ef0fc186e758e308ef2；采集入口native_product_identity按既有JSON算法计算abc8d1ff4aec8e29f54111d1f949835feeda6723151648cd211f2b0d7a32c683。二者算法不同，逐91文件hash核验一致；正式run均保留JSON算法身份。固定frame0/seed0的raw/mean及两份guide完整缓冲与Q05小试逐位一致，仅作为该曝光的兼容证明。

## 静态保细节修正与Q04质量结果

全强度OIDN的20个显式数字gate虽然通过，但折射棋盘的ensemble RMSE/gradient相对原生mean增加约21%/23%，不透明斜边带coverage误差从.00349升至.02482，因此未作为最终画质配置。原始全强度数据完整保留在quality_b2/final。

在相同真实HDR与完整OIDN输出上评估全图统一0/.1/.25/.5/1强度，未改变物理采样、参考、ROI或原有门槛，并增加细节RMSE/gradient相对mean增幅不超过1%的保护。选择最高满足该保护的非零值0.1，所有像素使用同一曝光前FP32权重。该配置高光std比单批下降65.29%，细节对比保留99.9556%，RMSE/gradient相对mean增幅仅.168%/.109%，控制轮廓位移最大.01996px。它是明确标注的OIDN全图强度混合，不是full-strength OIDN，也不按ROI局部修图。

公共API/CLI强度参数在74d9dea62972accb088bd0811e83553c9bd84fb7，派生与完整性守卫在7795f8550ccab1375543e2f6c0707e6093846ee2。默认strength1保持既有行为；最终影片显式使用0.1。四个代表全图经真实OIDN API重新推理后，与CPU派生逐位一致。派生静态0新GPU，复用原2304子采集，保留源ROI/原始guide/reference的不可变路径/hash。root再次运行完整分析的20gate全true；每场景/种子必须使用同一全局参数，缺失或篡改像素/ROI拒绝。完整300输出帧仍需独立新采2400子帧后验收。

Q04冻结近似等query成本实验未通过质量门槛，保持默认关闭。adaptive总查询7,922,299，uniform7,845,723，前者多.976%；全场/球内/边带的pooled RGB RMSE比分别1.267/1.262/1.495，亮度仍符合3%。24会话fatal/validation/资源均正常。这是质量分配失败，不是光学或同步失败，不能作为本批影片配置。

成本审计发现99.87%像素分配到最小目标，探索后平均有效生产7.006批，独立pilot占36.0%查询预算，均匀对照有11批有效生产样本。后续优先区分误差阈值停采与固定总预算分配，减少pilot弃样开销或改进预算策略；保持本次失败数据，并在新策略执行前预声明原场景及独立场景的比较方式。不能事后挑seed、改原门槛或把省camera射线当作同成本画质通过。

## 长序列擦边伪命中修复与重新验收

旧候选影片在frame48、batch_index6拒绝发布。原输入全新会话可重现：直线阴影在介质外先返回water exit，硬件候选位于共享边外。原始FP32顶点、刚体矩阵、射线提升后，Fraction精确谓词确认两片候选都不相交；只改射线起点一个FP32 ULP即可产生约23µm的真实穿越，因此不能用固定barycentric容差删边、调整几何/种子或放宽介质栈。

bf15b029a6464729deb39f99ea246fbc4c796db1加入受限FP64外包区间：仅在直线阴影即将发生介质成员错误、且区间排除原报告三角形时，对同一O/D/range最多重新查询一次；不确定候选保留。无起点挪动、栈修改或fatal清除，真实错误仍拒绝。它只能反证报告的伪命中，不能发现硬件漏交点或保证相等距离排序。shaderFloat64是能力前提；binary64逐算式误差模型是显式假设，不能声称Vulkan所有实现的数学保证。动态同fragment探针、完整64bit区间读回与Fraction核验只作为实测device/driver/compiler/bundle的有限证据，未硬编码当前显卡/驱动白名单。

新36项真实GPU回归通过，包含原frame48第7批、真实23µm近切段候选的GPU区间保留/精确边、错误介质及旧bundle兼容，SyncVal0错误/告警、关闭资源0。root复跑native354项（263执行通过/91条件跳过）、8项消费端与9项OIDN测试通过。1eb3b81439fb46be04a06f3e8a943e0611aa5758将原20gate和预声明细节RMSE/梯度增幅≤1%两项共同纳入正式分析；零基准误差不得新增误差。

最终新DLL为16176180e247f359bcdf416467aa3ecae23527b0e45c265455dbb04abf145f7c，native_product_identity组合4923cc878aef16896129de07e0537f50c2402175adb36da9ad621ada6e59520b。只读91产品文件、27相关源码和实测profile位于quality_b2/frame48-fixed-measured-fp64/manifest.json。旧失败产品/原始静态与影片receipt保持完整。新目录final-revalidated先跑300帧×8，再跑四场景8测量×8批+8参考×64批，共4704新子采集；全部用原协议、原曝光及strength0.1。完成前不标最终画质通过，不填写失败影片demo。
## 修复候选仍在frame58拒绝

frame48-fixed-measured-fp64组合的完整新采集已通过原frame48全部8批，但frame58（t=1.9333333333333333）、batch_index1再次fatal_flags=1。累计58个完整输出帧、465次接受子采集，第466次尝试拒绝；candidate_checks=1/rejections=0，counter_overflow=false、counters_valid=false、Vulkan0错误/告警、旧mean不可读。不能仅据重查计数推断根因。state SHA256为53c8faeb95d8228403c13e7d00db748dc8985d1a291fd29b449ad7f6f2f193aa。

全部证据保留在quality_b2/final-revalidated，编码器和GPU进程已结束；不存在完成demo，新静态未开始。0帧验证层旧配置告警的独立尝试保留在final-revalidated-validation-setting-rejected，未混入本次465批。本次仍不能宣布B2通过，liquid_hdr重新接独占GPU作firstfault诊断，继续保持轨迹、seed、采样预算及严格栈检查。23µm新测试只验证同fragment区间helper保留真实候选，不等同硬件rayQuery的完整小弦光传输；既有薄层端到端测试分别记录。
## frame58根因与整条阴影射线的高精度回退计划

原始FP32几何和射线的全16,128面扫描及Fraction复核确认真实入口source8135的t为3.0110320122450562，出口source7878的t为3.011032630550073，段长0.618305µm；两个候选均有效，区间未剔除是正确结果。无confirm遍历看到硬件front6031报t=3.01103258133、back7575报t=3.01103210449，顺序与真实几何相反。最近伪命中过滤无法修复这种真实近距离排序反转，不能删真实出口或放宽栈。

下一实现仍由liquid_hdr独占核心/GPU：只在原严格membership错误前，重算该shadow-call最初O/D/max的整段透过率。保留原始合法initial stack/IOR，用原FP32几何在变换前提升FP64求交和全局t排序、double段差Beer，直接替换整个prefix throughput；不从已逐面推进的FP32 P继续，防止漏短段出口或重复吸收。模糊边界/排序或预算耗尽仍显式拒绝并失效旧输出。预定每draw最多4条回退射线、每条最多65536三角形及64交点，暴露实际工作量；最终以实现合同和实测为准，不静默增预算。

新验收至少包括原frame48/58精确重放、同近切几何IOR=1且非零吸收的端到端Beer对照、真实入口和出口均处理、错误IOR/seed仍失败及预算耗尽不发布。仅原水IOR下返回0可能受TIR掩盖，不能代替短段排序与长度验证。全部原回归后，仍需在新目录按不变协议重新采完整影片及全部静态参考。158f460d828dfde72b6e9f63ea17ee753e3743a8另修复consumer状态guard拒绝时的诊断保存；10项CPU测试通过，正常采样API次序不变，并区分native返回与consumer接受发布。
## 整段恢复功能验收完成，最终组合重采

116722715afb8de84749379a158e862ffe6cb9d4实现上述whole-original-shadow回退，布局77升2、配套87并要求86；旧DLL在创建设备前明确拒绝新布局，新DLL仍可用旧layout1。记录输入payload ABI1、128B光学info保持不变，新增独立64B精度info；状态storage8288B、只回读96B。每draw4条/每call65536三角形与64交点；只在membership失配前触发，未决边界/排序或预算耗尽明确拒绝。主反射/折射仍为硬件遍历，不宣称解决所有细薄界面或L03旧q0问题。

全部42项GPU通过、SyncVal0错误/告警、关闭资源0（新增6项+原36项）；root native362项为265执行通过/97条件跳过，12driver+5IO及既有9OIDN通过。实际frame58精确射线在IOR1、非零吸收受控场景中，两界面已处理，GPU0.369677811861对Fraction/Beer0.369677775691，差3.62e-8；真实entry/exit的64bit GPU t区间包含Fraction且严格分开。正式原IOR、seed、场景保持不变。新原48恢复1call/36992tri/0hit，原58恢复1call/36992tri/2hit；这些只证明相应重放，不代表完整影片验收。

最终只读quality_b2/frame58-fixed-whole-shadow包含91运行产品/30相关源码，DLL SHA256为2d5b4c763ee5987b024979c77d9ef9e39b3e3a95b8c1c5df71219a6a66eda9dd，native_product_identity组合cb01a1433e9e2f02dc71c8fd1dd00a07fb10385b627ec912dd20d24b370820cf。manifest记录冻结父HEAD和原始源码hash，root-integration-receipt.json绑定上述实际提交及逐文件一致性。GPU已交liquid_geometry，在全新final-whole-shadow先重采完整300帧×8，再重采全部四场景2304静态子采集；源/预算/曝光/原协议不变。旧final-revalidated与所有失败证据不覆盖，完成全部采集和20+2画质门槛前不填写demo。
## 新组合frame85再拒绝，最终验收尚未通过

final-whole-shadow已通过原frame48/58全部8批，分别实际回退1call/0hit与1call/2hit；但frame85（t=2.8333333333333335）、batch_index5再次拒绝。累计85完整输出帧、685接受子采集，第686次尝试失败。fatal_flags=9（位1与8）、Vulkan0错误/告警、counter_overflow=false、counters_valid=false；precision.valid0/error_flags9且attempts/tests/hits/budget/ambiguous均0，不能据此猜测根因。原mean不可读，native_capture_returned=false，failure_stage=native_capture，失败输出没有被consumer接受。

state SHA256为30bd9779efaa24b7472f5f83a056ebcfbcd66639dcdd3c6a6aaea6e5e105f8c6。完整记录保留在quality_b2/final-whole-shadow/capture-failures.jsonl与film-run-failure.json，采集/编码进程已结束；失败前活动资源计数不是关闭后计数。新静态未开始，没有完成demo。GPU再次交liquid_hdr，用原85×6精确重放与firstfault区分main/shadow、Ng/Ns、previous筛选和最早flag8来源；不按flag组合臆测、不改轨迹/seed/采样预算、不放宽严格栈。新能力通过42项局部回归不等于完整影片目标完成。
## 追加剩余轨迹诊断扫描，正式验收不变

frame85首fault已定位为primary第一界面、event0/depth0/no previous的真实water exit；尚未进入Ns、分支或spawn，故本例原发排除q0/偏移。Fraction确认真实入口t3.137148716224281、出口t3.1371497128101957，原直线段0.996586µm，两面均有效；次个Fresnel路径BeginPath发现前个未终结而追加8，为1的级联。主光路将保留真实折射/反射与RNG合同，不能删出口或套用直线shadow乘积；最近界面修复后还需端到端IOR1吸收保护，防止FP32 transmission offset吞掉短段。

为一次收集尚未探索的后半段，liquid_geometry准备仅诊断的frame86..299扫描，使用只读1167227产品，保持原300周期、C16F8×8、事件32、seed0、guide/累积及曝光。每draw仍调用正常严格capture并验证状态；失败即记录actual source/diag、旧HDR可读性，关闭当前context并记录实际资源归零，再从下一时间点新context开始。失败帧余批明确未测试，不清fatal、不续poisoned context；诊断不保存RGB/视频、不执行OIDN，不作为输出帧或画质验收。新目录diagnostic-remaining-86-299采用64MiB证据上限及100MiB free保护，源码/环境和逐frame结果可追溯。

HDR结束85 no-confirm后临时交GPU给该collector，同时仅CPU设计/实现主光路恢复，不构建活动runtime、不改scene/helper。collector始终使用冻结bundle及启动时载入的Python模块；结束后再重建和GPU门槛。后续正式交付仍须新组合从frame0完整300×8和四case2304新静态通过，不用诊断的部分成功替代。
## 主光路持续精度路径方案与152额外工作容量

85 no-confirm已见front9566与exit9549均报告相同硬件t=3.1371493339538574，而Fraction真实相差0.996586µm。主恢复拟增加spec88与layout3：128B诊断头、shadow scratch后移，新DLL兼容layout1/2，旧DLL在创建设备前拒绝77=3。membership失配前有预算地恢复最近真实界面；恢复后的Fresnel sample path各转向段持续高精度求交，不回FP32界面offset。每draw拟最多32条recovered sample path，每path最多33次nearest；每query最多16384个BVH节点/4096个真实三角形测试，未决/预算超限仍拒绝。BVH原F32顶点min/max盒经interval affine世界包围与保守slab裁剪，叶子才求交；不依赖rounded inverse。严格原stack、IOR、原随机分支及guide权重保持；同IOR直通保持原D并沿原线global t推进，double段差Beer。最终以CPU/GPU证明与冻结合同为准，当前仅CPU实现未过新GPU。

独立CPU针对actual85入口检验了两种反射方向和六组origin表示（含原1.55nm更宽t enclosure），排除上一primitive8554后，其余16127面全部证实miss、无unresolved。该case保守origin box可用，不需人为缩界；bary代表点重建的误差语义只包选定代表点，不能冒充原命中全集。小脚本/JSON位于frame85-origin-interval-cpu。

冻结116产品的剩余诊断扫描在frame152/batch_index2出现fatal128：8次恢复请求、4次完成，triangle_tests147968、hits8、budget_failures4、ambiguous0；超限计数属于failed draw，不作成功成本。尾5批明确未测，旧mean拒读；原context实际关闭资源/当前bytes0，alloc39=free39，然后从下一timepoint新context继续。该证据提示layout3可将whole-shadow额外恢复容量拟由4升16（旧layout2仍4），待剩余扫描完成再定最终值，并同步实际storage、元数据、cap+1负例与成本。此为额外恢复工作量上限，原C16F8×8、32事件、scene/seed/曝光和画质门槛不变，不改旧只读产品或隐藏152失败。
## 剩余诊断完成与主sample单次重放接线

冻结116的86..299诊断已完成214时间点：1707尝试/1706接受，仅152/batch2 fatal128，尾5批未测，其余213时间点全8批接受。两个context均实际资源/bytes归零且alloc39=free39；91产品与30冻结源码后验hash一致，启动时Python模块身份独立留存，不把正在编辑的新磁盘源冒充已载旧模块。wall826.264秒，output_frames0、quality_acceptance=false，记录在diagnostic-remaining-86-299/summary.json与independent-cpu-audit.json。只新增容量类，未替代后续正式0..299验收。

主恢复接线现采用当前尚未terminal的Fresnel sample单次重放：membership提交前丢弃未入RGB的speculative prefix，从原camera O/D、initial stack、该sample原RNG重跑持续precision路径，不二次BeginPath，不清已有完成samples或fatal。距离在本地累计、仅terminal Surface/Outcome前提交一次；同IOR保持原线global t。32的准确单位是activation request（primary F循环外一次可启动F个precision样本），另有global256 nearest query、每sample33 query、每query16384 node/4096 tri上限。80B可选main info与128B header、layout3精确区分legacy；shadow容量依据152改为新layout3的16，旧layout2仍4，实际storage32896B并完整清理。

0afe6734282eef7373643ebc0d557a0c61be5133加入main独立逐批成本与汇总，13driver+5IO CPU通过；requests不是sample数量，main/shadow软件工作与hardware查询分别记录，invalid/unknown不补假0。新main实际GPU约0.996586µm IOR1吸收单例RGB0.201102003455对Fraction路长参考0.201101983203，差2.03e-8，双透射/3 nearest/145 node/110 tri且guide env coverage1。单例不等于原85全景通过；原85首轮另发现fullscreen入口仍检查77=2的接线遗漏，已同步3重建，后续原85/152全8批及所有新旧回归仍待过。
## BVH恢复候选门槛与最终输入范围检查

v4候选的9项新GPU门槛已通过：原85与152各全8批、约1µm IOR1吸收、独立Ng反射/Snell下一段及TIR、64分支、旋转绿色终点且多mesh非零BVH/index偏移、严格seed/IOR、预算拒绝及真实旧116 DLL与新布局的兼容拒绝。原152第3批实际8恢复/744 node/816 triangle/16 hit/8 completed，Vulkan0错误/警告、关闭资源0；这些局部门槛不代表完整影片通过。14driver+5IO CPU通过，cecb2c45af78fd7c783577fa38555d8653ae11e0记录ABI2节点已知/未知覆盖与失败计数分离。

中间layout3全扫描候选在152发生GPU device-lost；冻结116控制探针确认设备恢复，不改TDR或系统设置。该候选的原始二进制在下一次构建前未完整留存，只有日志/产品身份hash及部分门槛证据，不能声称具备可重放的完整原快照，也不能据后续成功断言device-lost根因已被严格证明。v4在再次改动前已留存只读91产品/35相关源码，DLL e45450dfb39a534dfca5fe51f1ec80ea980b21b767051429fade7fbcc3d4db61，JSON产品组合504b1a12fc7deef8fa646105251cf18f8634069413a873f7b3c19bb7fa5d71e1。

当前shadow改为保守BVH搜集原始完整线段的全部交点，不按nearest best裁掉出口；每draw16恢复、每call16384 node/65536 triangle/64 hit。layout4为144B头+32768B scratch=32912B，shadow可选info仍64B、ABI2新增node遥测，main info保持80B ABI1。旧layout1/2/3语义单独保留，旧DLL遇新77=4在pre-device明确拒绝。最终还需补齐原F32输入在提升前的profile守卫，防止unsupported输入被包围盒提前裁掉而绕过叶子拒绝，再冻结最终组合并复跑全部新旧门槛。正式300×8影片和2304静态子采集尚未完成，CSV不填写失败影片demo。

## 原始位范围式的实测缺陷与最小位域修正

动态同fragment诊断确认影子函数入口仍保留1e-40的raw bits71362，旧dcInput的uint幅度范围式却在该编译上下文返回valid，允许全box-miss发布；并非外层选择已丢bits。同raw bits并排测得旧式valid1、exponent/mantissa位域式valid0，具体编译器或驱动原因未被证明。最小修复改为显式位域分类（±0和normal允许，subnormal/Inf/NaN拒绝），原两个动态GPU负例不改输入或门槛均已通过。旧失败shader/receipt与只读候选保留。

新只读main-v4-bitfield-profile/manifest.json为91产品/35源码、18精确改动文件，DLL仍e45450dfb39a534dfca5fe51f1ec80ea980b21b767051429fade7fbcc3d4db61，JSON组合a2ccbfa5483e1593f5019c1b6617ba860fc8032efa6d2dff4e05260248de69c7。root独立核frozen/active源码raw hash、全部产品与组合一致；native379项为271执行通过/108条件跳过，消费端22（driver14/IO5/quality3）及实际OIDN9通过。最终53项GPU回归仍在进行，正式完整影片/新静态尚未启动，不标画质通过、不添加demo。

## 最终53GPU通过与正式新采集交接

最终核心bee71e05e68fe84a885871d3038a3f7581959f0a已提交。main-v4-bitfield-profile组合a2ccbfa5483e1593f5019c1b6617ba860fc8032efa6d2dff4e05260248de69c7的53项fresh真实GPU全部通过（0失败/错误/跳过），每项实际pr_counts资源0、validation0/0，91产品/35active源码前后hash一致。root独立重算53 unique IDs、逐项状态/资源，核frozen/active原始源码hash及Git blob绑定，receipt和final-validation-summary.json分别保存，不把LF规范化后的Git blob hash冒充原始工作树hash。native379=271执行通过/108条件跳过，consumer22与实际OIDN9通过。

同最终组合的85/152各全8批通过；原58受控IOR1短段shadow RGB与旧全扫描三个分量完全相同0.3696778118610382，两个界面均处理，三角形测试16130降到55、节点64，仅属该控制例工作量而非普遍bitwise或FPS承诺。原48/112、subpixel coverage、严格stack/IOR、微米main Beer、Ng反射/Snell/TIR、旋转绿色非零mesh终点、预算和subnormal负例均覆盖。

HDR已确认GPU/编译进程退出并交接。liquid_geometry获授权在全新final-bvh-precision用相同冻结协议、C16F8、每时刻8批、32事件、原seed/轨迹/曝光/HDR和strength0.1，先完整300帧再四case2304静态新采集；所有旧失败目录不可覆盖。现代SyncVal、768MiB结果上限和100MiB free保护保持。原20gate+两细节保护、参考收敛/结构及视觉样本、三视频完整解码与独立4704批审计完成前，CSV继续标最终画质待验，不填写未完成demo。

## 连续正式影片越过原85失败位置（画质仍待完成）

最新formal-frame85-milestone.json记录93个完整输出帧，尚未完成300。原frame85的state SHA仍为30bd9779efaa24b7472f5f83a056ebcfbcd66639dcdd3c6a6aaea6e5e105f8c6，8批全部接受；实际main1 activation/9 nearest/633 node/400 triangle/9 hit/8 recovered samples completed，budget/ambiguous0，shadow本帧恢复0。此前48/58也已在连续轨迹全8批通过。无capture-failure记录，遥测完整；仍须完成全片、全部新静态及20+2画质门槛，不标最终通过或完成demo。CSV同步该实测里程碑。

## 连续正式影片越过原152容量失败位置（仍未最终验收）

formal-frame152-milestone.json记录时已165个完整帧；frame152原state SHA8166914c462da82a5c057b7a58c66ded891be170f1209e371aa79049fc40a695保持一致，8批全接受。shadow实际8 calls/744 node/816 triangle/16 hit/8 completed，budget/ambiguous0，节点与主/影遥测覆盖完整；与旧4cap失败draw和v3 device-lost证据区分保存。48/58/85/152四个既往时间点均在正式连续轨迹全8批通过；frame150 lossless对照可见颗粒下降，棋盘与轮廓保持，仍有MC颗粒及分面。继续完整300帧及新静态/20+2门槛，尚无最终验收或完成demo，CSV同步实际进度。

## 正式完整影片300帧完成，静态定量进行中

final-bvh-precision实际完成300个时间点×8批=2400新子采集，raw/mean/strength0.1三个960×540/30fps/10秒MP4均完整解码与ffprobe通过；film wall2008.212秒，含采集/CPU滤波/IO/编码而非实时FPS。关闭validation0/0、contexts/frames/resources0、alloc40=free40、device/host当前bytes0。48/58/85/152及全部后续时间点均接受，无failure。root独立核300个frame ID、每帧8批/flags、关闭资源、三个实物hash与count_frames，保存在root-film-stage-check.json。

阶段完整影片地址已写CSV并标注静态画质待验。GPU继续由liquid_geometry独占执行四case2304新静态；原20+2门槛、参考收敛、结构/视觉和4704批总审计未完成，不能以完整影片通过代替最终画质通过。旧dc567静态数字仍为历史，不沿用到此新组合。

## 新主场景噪声子指标已达标（其余验收未完成）

独立CPU读取本次final-bvh-precision的8个新测量seed×8批、逐NPZ核SHA及冻结矩形ROI，未用旧静态数据。对曝光前亮度逐像素跨seed样本方差（ddof1）取均方根，结果保存在partial-main-noise.json；本项不依赖高采样参考，不作为完整20+2验收。

| 新测量ROI | raw std | 8批mean std | 全图strength0.1 std | mean下降 | 最终下降 |
|---|---:|---:|---:|---:|---:|
| 水高光 | 0.0276388693 | 0.0099645422 | 0.0099260776 | 63.9474% | 64.0865% |
| 玻璃高光 | 0.0617411540 | 0.0217134846 | 0.0212906389 | 64.8314% | 65.5163% |
| 合并高光 | 0.0486636495 | 0.0171807466 | 0.0168891996 | 64.6949% | 65.2940% |

三个ROI的mean及最终std下降均达≥50%。本版已完成300帧影片；独立8×64批参考、亮度、控制轮廓、折射细节和4704批总审计仍待完成，CSV仅标主场景噪声子指标通过，不标最终画质通过。

## 新主场景完整576批及亮度子指标通过

film_frame0已完成8测量seed×8批+8独立参考seed×64批=576新子采集，16个上下文均实际关闭资源0。root读取本次ROI原始FP32档案、核SHA并直接NumPy复算，partial-main-quality.json显示高光std下降65.2940%，四ROI最终亮度相对独立native参考偏差分别为water +0.102194%、glass +0.008473%、高光并集 +0.042688%、整物体内部 +0.010677%，均满足原≤3%门槛。参考仍为有限native自参考，不是独立完整渲染器。

当前只通过主场景噪声和亮度子指标；其余opaque/transparent斜边及折射棋盘三case、20+2总门槛与4704批完整审计仍在执行。CSV同步该实际单元，保留整批最终验收待完成。
