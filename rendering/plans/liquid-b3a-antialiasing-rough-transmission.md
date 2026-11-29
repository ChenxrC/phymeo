# B3A：纹理足迹、高光抗混叠与粗糙界面光学

用户于2026-11-29确认开始下一小批。使用codex/rendering；本批仅推进Q08与L06，Q07时域、L03曲面细分/倒角及其余组保持原依赖顺序。权威进度仍为25项CSV，不删除原16能力组。

## 基线和目标

基线HEAD 8a922fcb74c884a59e72ca633b0339da16798a27，B2核心bee71e05e68fe84a885871d3038a3f7581959f0a。已验收B2产品a2ccbfa5483e1593f5019c1b6617ba860fc8032efa6d2dff4e05260248de69c7保持只读，结果位于quality_b2/final-bvh-precision。不可覆盖旧产品、原始HDR、影片或审计。

本批目标是减少反射/折射内高频纹理、HDR高光的空间混叠和运动爬动，并使非零粗糙度成为实际微表面反射/透射。纹理过滤、材料粗糙度和降噪分别对照，不用全图模糊、加粗糙度或提高采样量冒充Q08改善。

现状：原生纹理资源仅1级mip且sampler maxLod=0；透射后终点颜色/法线和环境多处固定textureLod(...,0)；非零roughness dielectric被准入拒绝。已有平滑Fresnel/Snell/TIR、Ng介质栈、Beer、严格失败、独立累积与AOV必须保留。

## 实施单元

1. B3A-0 合同和协议：明确过滤/粗糙介质的显式选项、旧DLL/旧shader兼容拒绝、mip布局和包围守卫、粗糙度到alpha映射、有效范围、采样/PDF/零贡献样本、AOV语义。协议在首次画质采集前冻结。不可只把Python参数放开而没有真实原生实现。
2. Q08-A 纹理资源与足迹：在线性域生成/上传颜色mip；roughness/normal按数据语义处理；守卫texel与每级原尺寸、atlas padding、wrap seam、非二次幂尺寸独立验证。颜色sRGB解码与线性roughness alpha不能混用。射线足迹从相机像素出发，经真实反射/折射路径传播到终点UV及环境方向，不能把第一界面的屏幕导数当终点导数。
3. Q08-B 过滤：按足迹LOD与各向异性处理斜视缩小纹理；环境像素足迹过滤和材质GGX预过滤分开定义；normal平均长度/方差参与高光抗混叠，保留光学Ng/Ns安全约束。不把单一isotropic模糊宣称完整各向异性；未覆盖子项保留部分完成状态。
4. L06-A 数学：各向同性GGX/Smith反射与透射、可见法线重要性采样、一致的f/PDF与radiance eta Jacobian；传入独立uniform随机量，处理开区间、掠射、TIR、匹配IOR、两侧介质和零粗糙度极限。
5. L06-B 原生路径：接入实际采样方向与f*cos/pdf throughput，Ng继续控制栈与边界。无效微表面方向作为模型规定的零贡献样本处理，不能重采直到成功而漏PDF归一化，也不能静默改成光滑路径。零贡献/截断/物理吸收和RGB/AOV权重的语义要明确，不将新增粗糙事件冒充原光滑delta合同。
6. 集成与验收：新配置显式启用；roughness=0保留原delta路径及RNG/Beer；无过滤配置保持旧纹理语义。薄壁、部分透射、色散、各向异性材料、微表面多次散射能量补偿、Q07时域均不在本小批，已有未支持项仍明确拒绝/标注。

## 文件所有权与队列

| 负责人 | 文件边界 | 交付 |
|---|---|---|
| liquid_hdr | 原生Python/C++/ABI、texture_data及纹理资源、resident.frag/transport/normal/reflection/environment的集成；可新增footprint模块 | Q08资源/路径/过滤、L06原生接线、兼容和GPU构建；独占构建/GPU初始阶段 |
| liquid_materials | 新增microfacet数学Python参考模块、resident_dielectric_microfacet.glsl及对应独立CPU测试 | 推导、采样/eval/pdf契约、独立积分/极限校验；不改共享transport/native.py/renderer等 |
| liquid_geometry | 新B3A协议、测试场景/采集/分析/真实影片脚本与其测试 | 在看结果前固定场景/ROI/种子/阈值，后接GPU验收；初始仅CPU |
| root | 本计划、CSV、索引、集成审阅、共享Git index与串行提交 | 逐单元更新状态/实际demo，协调合同与GPU移交 |

Agent不自行stage/commit；保留现有3个无关untracked。HDR接入materials模块时先确认签名，双方不同时修改同一文件。共享ABI/新增GLSL include/构建清单由HDR集成。CPU可以并行，GPU/DLL/SPV构建与捕获必须由root明确移交单队列。每个候选在再次构建前先冻结其全部运行文件、源码、SHA与实际命令，失败证据不可覆盖。

## 验收协议的固定要求

由geometry在首次画质采集前保存machine-readable protocol，并由root审阅；可在合同阶段补齐具体相机/ROI坐标，阈值不得观察结果后调低。

- 质量场景至少覆盖：斜视细网格/非二次幂UV纹理与wrap seam；平面反射/平行玻璃后的纹理；HDR尖锐高光与normal高频纹理；roughness 0及至少3档非零值的封闭介质。采用数学解析/独立CPU高分辨率积分的控制例，并明确高采样原生参考的有限性。
- Q08在同曝光/同几何/同roughness/同随机种子/同有效采样预算下对照off/on。原始线性HDR和未降噪版本是主要指标；降噪仅下游独立输出，不改变LOD对照的强度。采样数增加不是本项成果。
- 主预算沿用C16/F8、每时刻8个独立批、32事件，adaptive关闭；测量seed 0/7/19/42/59/71/83/97，独立参考seed 113/127/139/151/163/179/191/211、每seed64批。控制例可小分辨率，具体参考方法/分辨率/采样在protocol中预声明。
- 预声明的明显缩小/斜视alias ROI：曝光前RGB误差相对独立足迹参考比LOD0下降至少20%；亮度偏差绝对值≤3%。原本可分辨的≥2px细节，对比保留≥90%，误差相对关闭过滤增幅≤2%；轮廓位移≤0.5px，防止过度模糊。每项不适用或零基准误差须明确处理，不能除零得PASS。
- 高光过滤必须有受控高频normal/环境场景及匹配足迹参考，报告运动中的alias误差，不将含真实运动的相邻帧差当纯噪声。若部分近似未达此门槛，保留失败并标Q08部分完成。
- L06独立CPU积分与采样估计交叉验证，不能只用同一eval/PDF互相除。包含R/T Jacobian、正反面、TIR、匹配IOR、零roughness极限、PDF有效质量及零贡献质量。无吸收单次微表面能量积分不得超过1.02（包括数值/MC容差）；不把单次散射的能量损失宣称已完成多散射补偿。GPU常环境/板材/球体与CPU oracle匹配，透射模糊随roughness出现，但不要求每个含噪像素单调。
- 保留旧53项设备合同及关键frame0/48/58/85/152/299的旧配置精确场景重放，验证Snell/TIR/Beer、严格错误、HDR/AOV失败失效、资源归零。新/旧shader和DLL组合要在可解释阶段明确拒绝不支持，不能输出假成功。
- 最终新组合真实输出10秒300帧/30fps影片；原场景/轨迹与B3A受控材质/纹理版本分别标注。Q08 off/on两路保持相同预算，不跨时间平均，输出来源/是否降噪明确。慢速相机/物体、遮挡和切镜用于查看稳定性/重置，但不把Q07未实现写成通过。
- 所有run记录实际DLL+全部SPV、源码/输入/参数/环境SHA；validation错误/警告0、关闭资源0、预算和截断计数如实记录。生成实际MP4并完整解码核300帧/10秒后才填demo；先小控制例和关键短窗，再完整长片，不重复生成大规模失败片。
- 结果/下载依赖/二进制仅放会话artifact的liquid_research/quality_b3a，单次正式结果768MiB上限、free至少100MiB；保持所有B2证据。端到端wall与capture-only分别报告，不将编码30fps当实时速度。

## 原始技术来源

- [Ray Tracing Gems: Texture LOD](https://research.nvidia.com/publication/2019-03_texture-level-detail-strategies-real-time-ray-tracing)
- [Refraction Ray Cones](https://research.nvidia.com/publication/2021-08_refraction-ray-cones-texture-level-detail)：须确认全文/半角约定，不能混用。
- [PBRT 4 Rough Dielectric BSDF](https://www.pbr-book.org/4ed/Reflection_Models/Dielectric_BSDF)
- [Walter等2007微表面透射](https://www.graphics.cornell.edu/~bjw/microfacetbsdf.pdf)
- [Heitz 2018/2019 GGX可见法线采样](https://jcgt.org/published/0007/04/01/)

优先自行实现公式并保留来源；若移植源码，先记录许可证、修订版本和文件来源。实现算法不等于获得第三方renderer一致性或全设备证明。

## B3A-0合同确认

- 公共显式选项：texture_filtering='legacy'（默认）或'footprint'；texture_max_anisotropy取1/2/4/8/16，默认8。dielectric_mode新增'ggx'；现smooth/default语义保持。
- 粗糙模型alpha=r²；r=0继续原delta/RNG。首批非零r支持[0.02,1]，rough介质IOR及外侧IOR支持[1,4]，其余不静默clamp。保留solid、transmission=1、white surface及Beer体吸收；这些限制仍在L02/L06后续完整需求中。
- 新功能采用命名opt-in shader变体及optional ABI/marker。旧SPV路径保留；新DLL可legacy，缺少新能力时显式拒绝，新布局不得被旧DLL静默接受。
- Q08采用显式mip-atlas及每级原始NPOT尺寸/guard/rect元数据，软件trilinear及最多16tap各向异性。RGB先sRGB解码再线性面积滤波；roughness参数alpha²矩与normal平均向量/方差分开解释，并验证小值量化精度。alpha²参数矩不等于GGX真实二阶矩。
- 足迹按相机stratum双向ray differentials，经实际所选R/T及同随机微面元传播，再投影终点UV。C16每样本对应1/4px cell，不再按8批累积缩小。环境新增普通像素足迹mip，保留原GGX材质预滤语义，不混用或重复加宽roughness。
- 粗糙采样使用独立开区间随机量；原24bit+.5生成式的F32上端点可round到1，rough路径需新的安全开区间量及端点测试，r0旧随机流不改。null不重采、不改栈，f*cos/pdf含radiance eta²只应用一次；null类别、AOV统计/权重及新语义由独立ABI/metadata声明，不伪装物理吸收。
- 当前尚无GPU画质验收或新demo。geometry先冻结协议，root确认后交HDR设备队列；本批按新owner/seed实际记录冷初始化，不擅增seed setter或pipeline cache范围。

## B3A首次CPU交付与协议冻结

- GPU前验收协议已由root逐项审阅：quality_b3a/protocol-v1.json，SHA256 19339789d43f64cfec6aa7bc5ba2c0cea27ffe4d3a3cd8aeedda2a616481cf1c；approval receipt单独保存。7个静态case、224个独立owner/8064批和两路4800批影片按实际执行记账，不隐藏冷初始化成本。冻结不等于已执行GPU验收。
- 语义mip/NPOT逐级repeat atlas（fdb684c640cb2ccd2b865d7c2c48f425ac4e4482）root独立执行7项CPU测试通过；相机/镜面/平行板射线微分（d6a8aa632f5c03701d51a50fccf51022f47ee028）另7项通过。
- GGX CPU参考及独立NDF/球面积分/Monte Carlo（0cbbe6d1cc625124bf9dce8ae1b74f9f104dc9d3）root独立执行15项通过。GPU着色器仍在集成，近匹配IOR下F32量化导致的方向PDF误差另行量化，不能由CPU通过推断GPU支持。
- 初次CPU复核记录：quality_b3a/root-cpu-unit-audit.json。当前29项为CPU结果；原生ABI/路径、设备回归、画质门槛和300帧影片均未标完成。

## GPU前数值支持修订N1

纯F32采样扫表暴露VNDF端点与半向量重建误差；将中间量换成binary64后，最终vec3方向量化仍使近匹配IOR的极窄透射密度不可靠。GPU前support addendum保存于quality_b3a/protocol-support-addendum-v1.json；原协议、场景、预算、ROI与画质门槛不变。

首版native非零roughness仍为[0.02,1]，两侧IOR各[1,4]，再限制实际界面为exact matched IOR的delta，或对称contrast=abs(ni-nt)/max(ni,nt)≥0.05。原参数及实际FP32值均检查，不将舍入后相等冒充匹配、不snap、不epsilon放宽。按既有strict外侧IOR匹配规则检查可能实际介质，运行时再检查真实stack pair；不可表示/unsupported是拒绝整帧的数值错误，不归入模型null或重采。r0的旧delta、RNG与IOR范围保持。

VNDF/光学/eval中间采用binary64，最终硬件追踪仍为F32方向；有限CPU扫表不构成全参数或全设备保证，需新增F32边界/设备门槛。CPU数学参考的连续定义与native首次可支持域分开记录。L06只可按该明确子集验收，近匹配非相等IOR仍属后续内容。

## B3A原生纹理功能子单元交付

62c564291942f4454710b094c5ff9ae151f335a1提交20个实际实现/测试文件，显式footprint配置采用FP32语义mip-atlas、各向异性过滤与光滑R/T足迹到终点color/normal。root复核20源快照与103运行文件SHA；bundle cc9070cff375342579c5b705e42fe592afb72d5865feaed03069d2866e55bc09，DLL d38987fe20af5946fb166d616b439cf27b1f8f88445829920680be919a694c0c，证据texture-footprint-slice1-verified/manifest.json与root-filtering-slice1-audit.json。

root独立执行native测试391项：278执行通过，113为显式条件跳过。该候选另有5项实际GPU功能全部通过、0skip，Vulkan warnings/errors为0、关闭资源0并验证alloc/free平衡。覆盖线性mip、NPOT normal、非法repeat guard拒绝与正确重试、旧DLL直接native入口具体ABI拒绝、极小主轴。初次checker功能fixture的1.6texel足迹不足以期望最终1×1均值，原失败保留；按独立投影改成6.4texel后验证，不修改算法或正式7case协议。

此项为Q08部分完成：环境普通像素mip、rough同uniform微面元足迹仍待接线，正式静态/运动画质、旧53设备合同和300帧影片尚未执行，不填新demo。

a316936eca8c82993c46afdd12d9c54b574d7261另提交binary64 GGX纯shader数学与N1原始/上传双阶段准入，root独立20项CPU全部通过；独立wrapper编译通过仍不等于native GPU粗糙传输完成。76a3c8cb8ce8015998429e58b6fcf0dd04edc593的独立参考尾界优化仅省略已证明总RGB贡献≤1e-12的有限slab尾项，保留全部32事件模型和Gauss参考门槛。

## 采集与微分验收工具交付

- ae1dcd66d60236aa4b2158a7d6cb316e7fbd5d27将平板参考绑定实际上传FP32坐标；root独立10项参考测试通过。d46634651b85f88fa420934acd8f462da48bb5ad交付正式采集/分析及失败/ABI/完整性守卫，root另10项CPU通过；警告、stale guides和不完整motion不能发布B3结果，未知成本不填0。
- 3e4c4bf03e11ec69e2dfff9a289d24a525bd5c50交付同uniform VNDF的CPU微分参考，root独立14项通过，含重建world Duff frame、Snell/反射解析Jacobian、分支/chart变更与不可分辨扰动拒绝。未把固定world微面元导数冒充同uniform路径微分。
- CPU参考另有显式C++加速器，保留原64²/128²Gauss点、同解析模型、逐pixel独立双精度与Kahan求和；它不是第二个独立物理renderer。root对5case随机点/积分比对，并将斜视全部11840px对原NumPy逐值验证，最大差约1.05e-13；64²/128²用时约0.80/3.14秒。源/二进制/编译参数保存在quality_b3a/reference-accel-parallel，receipt为root-reference-accelerator-parallel-audit.json与root-reference-accelerator-full-roi-audit.json。
- 加速器实现一致性、64/128有限积分收敛、native FP32相机/光照及cube重采样相对源HDR差异分别报告；不通过标定或缩减采样掩盖。原NumPy参考和失败/partial证据保留。正式质量/影片仍待完整native组合。

## 世界方向精度与参考准备交付

08a62a737b03278f11e475737740e7082ba7b3b7修复先local量化/PDF、再F32世界frame映射的二次量化问题。新dmfSampleWorld/dmfEvalWorld采用binary64 frame/VNDF/光学，仅最终world方向一次F32转换，再按实际ray重评f/PDF；exactmatched保原incoming，spec90采样shader ABI2（Info32结构ABI1另记）。root独立42项microfacet CPU全过；参考显式接受exact FP32(.02)及其double alpha平方，按原值计算，host原始r仍严格≥.02。新v3非轴向CPU fixture共360（含72最小编码）；GPU世界方向门槛尚待原生接线后验证，不能从局部proto结果推断。

e9b292c213f77bfa505aebb60c5ddabd4405467a的环境普通mip CPU资源另4项root验证通过，保public mip0逐bit与GGX材质mip分离；native采样器/环境足迹仍待实施。61750f99315c09542bdd57d2ffd4047670a22d90、8bcaa02be3540a5dcdbfa95bf85dd89faf3e9f49交付已审计CPU引擎与显式只读motion参考消费者，root最后13项driver测试通过；真实raw无mean-only nominal字段时按C/F及guide nominal严格核验。

cpu-reference-v1-cpp的5case/9ROI约33.9秒完成，cpu-motion-reference-v1-cpp的40个匹配时刻/72ROI约276.1秒完成，全部64²/128²有限收敛≤0.5%，最差normal HDR约0.34688%。纯CPU，无新增GPU参考采样；环境平移不改变无限环境方向，不宣称真实环境运动或Q07证明。主源HDR积分不变，输入cube点重采样误差另在environment-input-cpu-v1报告，不校准掉。

## 严格法向入射的采样坐标身份

11f1cba9bd49097cf896eac9ce35d124c202b159仅在原始输入严格反向共线时规范化local wo=(0,0,1)，CPU精确dyadic predicate与shader original-F32/binary64 precise cross一致，不使用角度epsilon；near-but-not-collinear保持。sample/eval/同uniform差分参考共用规则，root独立45项CPU通过，独立wrapper编译通过。

动因来自ggx-candidate2-world-ns的首world设备probe：363条实际返回ray的独立CPU f/PDF重评全部匹配；121条same-uniform方向差全部属于严格反向共线时Duff投影残余约1e-16触发VNDF pole方位，不是该例actual-ray PDF失配。原首失败未留4个raw文件，receipt如实记录gap；新world-conformance-raw-replay的4raw SHA与首记录逐项相同、SPV相同，标hash-identical recovery，不冒充原文件。外部instrumented输入/内部wo echo仅作佐证并单列其SPV身份。旧产品/来源/收据不覆盖，新canonical候选重新按原阈值验证。

## 原生GGX稳定单元（已提交）

ecba530b069def2a3ae89020b5753304b188076d提交24个实现及测试文件，接通显式GGX采样、实际world方向单次FP32量化后f/PDF重评、Ng介质栈、数值fatal2048与独立model-null覆盖率。r0旧delta/RNG以及smooth_normals两种设置的原RGB/sensor/旧guide字段逐字节一致；rough只用Ng。新shader77=6、sampling90=2与GUIDE83=2/64B分别声明，旧原生与旧采样prototype明确拒绝。

root独立native CPU408项中286执行通过、122条件跳过。最终same-binary候选实际GPU9方法全部通过、0skip：7生产/ABI方法，367个原始及边界world正例与最小r下邻拒绝，另10个required数值反例。负例先建立有效HDR/guides，再以2048拒绝整帧并使旧历史不可读；Vulkan0/0、闭资源0。world同uniform方向与actual-ray f/PDF/weight分别核验，未改原阈值或删除反例。

稳定产品quality_b3a/ggx-unit-final的115runtime与受测candidate3逐项bit-identical，bundle0f7c7ed6598a8cb2eabe3de7b897f72be67b4bc5d7d0c2921cb67a42c7b5a757、DLL f43ba0f2cb5939c30a137d3a6378db4288908ac7e76704b354a9303feb931fa2。root-ggx-unit-audit.json独立核对24份active/frozen源码、195份prebuild源、115运行文件与245证据哈希一致。此为N1限定域的有限功能/ABI验证，不等同正式B3A画质、旧53回归或300帧验收；footprint+ggx当前仍显式拒绝。

## 法线材质过滤方案修订（GPU画质采集前）

保留normal-footprint-cpu-result-v1/v2以及预声明点与同方程参考。v2在原6点、quarter/full cell上以texel-boundary split Gauss16/32消除bilinear kink积分误差，最坏参考差0.00002051%。即使采用真实连续unit-normal场的oracle平均值/方差，单GGX矩近似alias平均亮度仍偏高5.332%至9.064%；单独修正diffuse后full-cell仍+5.843%。这只否定当前设计假设，不替代正式全ROI验收。

下一子单元改为version2 raw L0 normal/roughness，resolved cell保原continuous bilinear point；unresolved cell在原camera stratum中心积分joint base/N/r完整BRDF。K16默认候选、K4/K64显式诊断；固定选点K16最坏4.483%尚不能承诺门槛，K64更稳但需GPU成本验证。所有节点复用原几何和light/shadow查询，保留实际MIS proposal/PDF，不增加ray预算；不能在已jitter hit上再次box导致double-box核。粗糙微分采用同uniform的binary64连续world映射，普通环境mip与材料GGX预滤另行接线。质量门槛、ROI、seed、原采样预算均不降低。

623bb2de3562d9d560f930ebf19339ecc6267b11已交付field-v2 CPU资源（2文件），保留v1函数与语义。新L0保raw线性N/r，normal在bilinear后normalize；coarse r^4在bilinear patch knots切分后Gauss3×3积分（每轴degree4），raw normal粗级只作area summary、不宣称unit-normal均值/方差。root独立24项纹理测试全部通过，含periodic ramp E[r^4]=1/5、midpoint r=1/2、tinycell解析、NPOT守恒与repeat guard。尚未由此推断原生联合路径或正式画质通过。

2cd87194c1f31b144ed1169597d1ae67d90c4ae2对无roughness贴图的恒r=1省去重复patch积分，复用不可变原级别；同257×193输入九级RGBA逐字节相同，准备实测2.821s→0.289s（9.76倍），24项纹理回归通过。证据field-resource-cpu-cost-v2.json；这仅减少CPU预备成本，不宣称画质或GPU速度改善。

3fcd50305fc2ed55707e91d12237f24e5a248bf0提交3文件的precast连续world映射helper。返回binary64世界方向和微面法线，±h时重建frame/wo并用相同uniform重新采微面元，不把量化后的vec3差分当连续导数；branch/chart变化和不收敛保留unstable语义。root独立微表面53项CPU全部通过（新增8项），既有生产sample/eval/canonical函数源码未改；旧364 packets的CPU输出一致与wrapper编译记录在microfacet-latent-cpu-v1.json。新组合GPU优化器和rough足迹仍需设备核验，不由纯函数源码不变推断逐位GPU一致。

## Joint field原生子单元与成本诊断

76438eb06cf8bcd0b33457adcf36ea2a860732a8提交19文件。独立field-v2 shader/config89=2、77=7，raw N/r语义、Gauss K4/16/64完整joint BRDF、原stratum中心的一阶UV重建、共享几何/light visibility及按节点单位法线均值的AOV已接通。5项实际GPU功能通过、0skip，旧candidate0遗漏raster marker guard导致fatal8的源/产品/log保留，candidate1修正后通过。旧scalar normal moment不再替代新joint radiance。

quality_b3a/field-v2-candidate1-pilot-acceptance-v1在采集前冻结127runtime及257source/input；bundle d8f61e378c6d17432704b787f2e4edd894251ce0610c9a80d74d67aaa075e1f3。normal-hdr-field-v2-pilot2仅smooth/GUIDE48、seed0、每路C16/F8×8，off一次加三K，共4owner32draw；不更改正式GGX/GUIDE64协议，formal_quality_pass=null。pilot1导入历史artifact模块的路径冲突在0owner阶段被preflight拦下，保留失败；pilot2显式bootstrap固定实际repo模块路径与SHA。root-normal-field-pilot1-audit.json另从保存HDR与独立CPU参考重算RMSE/bias，127runtime/257source-input均核对一致。

alias mean RGB误差off0.08493467、K40.17468986、K160.06837190、K640.03165665；误差比分别2.05676/0.804994/0.372718。K16下降19.5006%，略未达到原20%门槛；K64下降62.7282%。K16/K64亮度偏差−0.0137%/−0.0230%，detail误差增幅0.0962%。各路实际paths/ray_queries/shadow_queries均4,718,592，不以名义C/F虚构额外查询；8次capture调用墙时off0.191s、K40.589s、K161.120s、K643.533s。owner冷初始化另计，不能将其与GPU timestamp或实时FPS混淆。此单种子诊断不是完整ROI/8seed/运动正式通过。

28754e39c67634b94781861545fee5bc27c5814e另交付latent设备harness/固定15输入×9状态。新冻结test f8a571c9ec1aab6b03e732a96614722831adcd1011c10ef043d12ca4b64200da实际3CPU+1GPU通过、0skip；9份raw以uint16分块保全binary64方向/m，再独立重评连续差分/branch/chart。预GPU容差未改。首次进程已import旧test后兼容补丁落盘，旧run与hash一致重建源明确标历史；fresh进程严格绑定新test复跑9raw逐位相同，未用后落盘SHA冒称旧import身份。此为纯map证据，非生产rough足迹已接通。

## 下一过滤子单元：分层随机材质积分

保留Gauss K64控制及全部旧候选，新增显式texture_field_sampling='gauss'|'stratified'，仅footprint opt-in采用新默认stratified。新sampler89/config3与旧Gauss89/config2严格区分，raw field-v2资源语义保持。K4/16/64在原cell的等面积strata内等权积分，pixel/seed/batch/camera/path/slot使用独立namespace与23bit整数全局bin生成open节点，不读取或消费原ray/Fresnel RNG；不改outer stratum/reconstruction、不新增K倍shadow/ray、不试选盐或winning seed。节点合同在CPU/GPU结果前保存field-stratified-node-contract-v1.json及精确Python公式，materials先按原6点/8seed CPU核验，再同pilot检查误差与实际成本。原alias比≤0.8及其他冻结门槛不变，rough同uniform足迹与ordinary environment随后接线；正式场景与影片保持待验收。

## 分层材质积分原生子单元

d137c6a5a35e5ceefc2d196b8387a7d944806dc7提交14文件，texture_field_sampling显式gauss/stratified，只有footprint opt-in新默认stratified；89/config/info3与旧Gauss2严格分离。节点按已预声明namespace/整数23bit bin执行，不推进旧ray RNG。7个unique实际GPU功能/兼容方法全部通过，required skip0；首次重复discovery的B2条件skip另以明确旧库补跑，另验证B2原native面对真实新3shader明确拒绝/资源0。旧Gauss shader在新库下实际运行成功，旧Gauss库对新3shader在Vulkan创建前拒绝。

root独立native CPU419项：294执行通过、125条件skip。139runtime逐项等受测candidate，bundle fdeea7c4998f3feb92eff19be70a68ac1b6bff74952da10c8b34f5df6a104c30、DLL a266a6b2262f5e651bd84c1df7c6a6dfb429664265eaa88c1501ec4dfb083db4。13预build源保持，新增compat test另冻存不冒称编译依赖。root-stratified-unit-audit.json记录14active/frozen匹配、设备证据与独立HDR复算。

normal-hdr-stratified-pilot1仍为smooth/GUIDE48、seed0、4owner32draw单case诊断，formal=null。alias mean误差off0.084934672、K40.040690276、K160.017662981、K640.006261825；K16比0.20795964、下降约79.20%，亮度偏差+0.0070555%，detail误差增幅0.09615%。实际paths/ray/shadow各组均4,718,592；8capture调用墙时off0.03666s、K40.72969s、K161.13687s、K643.23902s。跨run基线受冷初始化/缓存影响，不据此宣称稳定速度倍率或GPU timestamp。root-normal-stratified-pilot1-audit.json保存139runtime/266source-input后验、从原HDR重算全部指标；root-stratified-baseline-preservation-v2.json用实际bytes（含signed zero）验证off全图raw/mean及resolved detail raw/mean/guides与旧Gauss完全相同。

CPU固定6点/8seed支持prototype但不替代全ROI：K16跨seed噪声约基线0.1984、pooled RMSE比0.2076，detail逐样本不变。原合同source SHA880b7a…是规范LF，实际CRLF raw SHA f26001…；显式line-ending addendum同时锁两SHA并证规范文本相同，原JSON及源未改，最初检查拒绝在0GPU阶段保留。normal-field-error-comparison-v1.png为原HDR相对独立参考的绝对误差图，不作渲染美化或新影片。

## 粗糙与环境组合接线约定

新base77=8（GGX+field）/9（smooth+field+environment）同时要求89=3和footprint marker91=1；旧7/6/5/4保持。status layout5为旧36words加12u32，即48words/192B header，scratch随后；旧layout4继续144B及原scratch offset。optional FootprintInfo128为8u32 header+12u64读出统计。记录rough/latent/JVP、K4/16/64/full-period、环境calls/taps/fallback/maxLOD，未知不假0；counter按call批量Add K/taps并查返回值overflow，失败整帧/旧HDR/guides失效，不增加CAS循环。

ordinary RGBA32F cube使用独立binding20，mip0与public converter逐bit，禁止private CDF改写A；原GGX材质预滤cube继续独立。真实R/T与miss按方向微分选择pixel LOD/aniso；opaque IBL保材质roughness另积分pixel角范围，不靠加roughness二次加宽。未知branch/chart时显式conservative并记录，joint base/N/r用全周期K64近似且标scope。materials并行准备固定Ng的连续world JVP，对照同u ±h/H2 oracle；点态导数不宣称整个square邻域稳定。先小draw核验实际cost，再同protocol五case诊断与正式静态/运动/影片。

56c7a5054d3c97317c81c1ff05c5d4068d0396f4新增固定Ng的CPU/GLSL forward JVP及独立测试共3文件，不改既有sampler/latent/ABI。root独立微表面62项CPU全部通过；144矩阵中的140有效样例与同uniform ±h/H2 oracle比较，最大导数L2误差5.796e-13，另4项真实model-null明确回退。保留微面法线变化、matched incoming导数identity，pole/critical/branch/null/nonfinite与邻域非线性均明确reason。point模式一次dual sweep；半cell axis guard至多4额外latent，共≤5 primal map，非整个2D square光滑证明。独立GLSL wrapper编译成功，尚无生产GPU JVP或加速结论，实际work将由新增Info统计。证据microfacet-fixed-ng-jvp-cpu-v1.json。

8aeb0d61e0e012bece2259eb2276107f6016202a提交capture_b3及driver测试2文件，root独立16CPU通过。新增ABI1/layout5有效footprint操作统计与coverage，缺失/disabled/invalid保unknown，不按0填；11counts求和，max_environment_lod由匹配F32bits解码后独立max，零environment call时为None。Pixel环境上传bytes/calls只留resource snapshot、不逐draw重复累计。nested footprint fatal/overflow在status guard后拒收同draw、保失败诊断及旧mean读回检查，不发布consumer RGB或继续采样。film/short aggregate保独立max/coverage与硬件ray/software BVH成本边界。当前仍是CPU采集合同验证，新layout5设备数据待实际组合capture。

## 粗糙/环境足迹组合原生功能交付

a3e24f127a8e3735936ccff000f055e90123fa80提交25文件。full shader以77=8/9、89=3、91=1和92方法标记严格准入；旧144B/status4及其scratch保留，新layout5为192B再接原scratch。独立ordinary pixel cube与原材质GGX prefilter并存，禁privateCDF改写其A1。中心重建使用同camera stratum，joint节点共用UV/N/r/Vnode；已joint时不再叠完整角核，unknown时显式full-period K64/broadest mip近似。绑定/信息/操作计数分别使用optional ABI，不改变PrInfo128。

root独立native CPU430项：299执行通过、131条件skip；6个真实组合GPU方法全部通过、0skip，7owner均Vulkan warnings/errors0、live0、alloc/free平衡及当前bytes0。验证无贴图constant/HDR环境global K64/aniso8实际保留、HDR IBL真正K64节点、miss实际ordinary mip且depth/ID/mask为空、rough R/T/null+GUIDE64+JVP、matched Beer、mixed r0/rough严格介质栈。首次rough冷JIT145.941s单列，warm6方法总墙时4.027s，均不当GPU timestamp/实时FPS。

粗糙gate实际28121个足迹界面continuation、23819 JVP helper调用、110222 primal尝试、10123保守回退，17998个导数接受；matched rough27648界面且primal/fallback0并与legacy Beer一致。HDR miss768 pixel-environment calls/1706 pixel-cube fetches，HDR IBL768个K64 terminal。field_k*是terminal组，不是ray或节点数；full-period是k64子集；JVP helper含identity/early exit且primal含其中心值，不能相加当独立样本。单位按实码声明。

此前root源码审阅发现camera quality整字覆盖K高位、无资源时aniso getter回报0，均在新候选修正并由无贴图两类实际gate覆盖。candidate0已保留known-issue源/产品；candidate1的runner缺旧helper环境变量在0owner失败也保留，修复test环境后fresh候选绑定实际测试源。最终candidate2的209prebuild源码、25active/frozen变更、163runtime经root逐SHA独立核对，root-full-footprint-unit-audit.json另验7owner关闭；bundle19fe68a1da8af2f420f92630ef34c17a8b27b8c80a2286b8370545a8849994f4，DLL714f3238dbaf307c8b41774f5f2e479816d5b5aa47af66a3690e155c79d6b2b8。

新组合采集前冻结full-footprint-candidate2-pilot-acceptance-v1（163runtime/283source-input），授权原5case GGX/GUIDE64、off/on各seed0×8的80draw快速诊断。保持原physical ROI/参考/曝光/预算/门槛，formal=null；此功能交付不替代原53、完整224owner静态、运动或300帧影片验收。

## 五受控场景组合诊断与环境未达标记录

quality_b3a/generic-full-footprint-pilot1完成原5case、GGX/GUIDE64、off/on各seed0×8，共10owner/80draw。原C16/F8/E32、场景、HDR、face256、ROI、曝光与独立CPU参考不变；formal_quality_pass=null。root-generic-full-footprint-pilot1-audit.json独立核对163runtime/283source-input前后一致、所有Vulkan/闭资源为0，并逐字节核对保存ROI/reference与原CPU数据、从保存HDR重算指标。

alias mean RGB RMSE比on/off：oblique_npot 0.07971762、parallel_glass 0.18498872、tir_reflection 0.00778012、normal_hdr 0.20792650、environment_hdr 0.90893569。前四项为单seed有限诊断改善，不冒称完整正式通过。环境只下降9.1064%，未达到原≤0.8（下降≥20%）门槛；环境亮度偏差+0.0020007%，实际环境过滤12,582,912 calls/16,683,176 taps且fallback0，故不能把功能启用当画质达标。

下一步保持参考和门槛，按全ROI像素积分分解原HDR→公开cube表示误差与当前LOD/过滤误差，再选最小通用修正。旧点态40.5%误差不能冒称像素积分下限，不据此校准参考或缩放结果。保留本候选、源和所有失败/诊断证据；环境修正前不启动正式长采集或发布新B3影片。

## 验收消费与源全景修订

43c128214cbf725afed318e11e5da67e13feb1f8修正两个消费缺口：analyzer先保存完整报告，数值门槛False后exit1；owner.close与资源check同入异常留证，保实际诊断并重抛，不伪造closed0。root独立19项driver CPU通过，新增partial static/motion真实CLI与关闭两路失败验证。rough_quartet仅明确finite-native diagnostics_only，不把未声明detail ROI升为新门槛。

environment-pixel-error-decomposition-v1使用原2304px全ROI，将公开FP32 cube连续bilinear场按解析tent积分；独立分片Gauss2最大差2.49e-14，public producer实际mip0前缀逐字节一致。source→cube像素RMSE0.110396113，on相对cube残差0.053519750、off0.081093718（比0.659974）；源64/128积分差0.000528276。表示损失占主导，均方交叉项单列，不能称通用误差下界。root另核保存数据身份、全/内/边/角ROI重算及tent常量/仿射测试，见root-environment-pixel-decomposition-audit.json。

后续按source-panorama-design-v1.json实施：ordinary路径增加原分辨率源HDR RGBA32F equirect资源，L0保原值，coarse为原continuous bilinear场UV盒积分；repeatU/clampV、yaw一次，保旧cube与材质GGX资源。新77=10/11、91=2与独立optional panorama ABI1/info80严格区分；未知/pole采用全局UV均值低频回退并计数，不冒称精确球面平均。先只隔离表示，保原过滤核/预算/K16/参考/门槛。设计先由实施前message声明，JSON在初始central edit后、任何新build/GPU前持久化，时间边界如实记录。源路径尚未由此声明实现或验收通过。

c05d6de172b170dc1acfa597d0f7f0cb456cf910先交付独立源全景CPU provider与测试2文件。root独立10项CPU全过：NPOT所有coarse texel由独立Fraction bilinear分片面积积分验证，周期U/夹紧V、strength只一次、yaw仅元数据、动态范围与非法资源拒绝。原1024×512 HDR生成11mips/11,184,816B，allmips SHA5554bfda7393afbe760156a63a11328e1bb3e96475219ed6a1fb25701e335e9d；root实际准备0.218s，L0正常源与strength=-0.0的signedzero均逐位保持。root-panorama-resource-cpu-audit.json记录精确源/test/输入哈希。此为CPU资源交付，原生采样/兼容/画质仍需设备核验。

## 源HDR普通环境原生交付

3e2156eec10dc61aa8106fd6cc1c9275c4dac9aa提交21中央/测试文件。新ordinary源全景使用77=10/11、91=2、optional panorama ABI1/info80，status5/192B与footprintInfo128保持；旧cube64 ABI及162个既有SPV实际bytes全部保留。原始源像素/strength、yaw一次、periodicU/clampV与独立完整UV mips已接线。实际call/tap/fallback/LOD和冷资源上传分开计数，不当成ray成本。

candidate0保留构建但未GPU：root审出Python旧cube带HDR缺分流，candidate1修正并增强实际HDR兼容gate；candidate1在pole见证消息到达前已冻结/构建，也保持0GPU。candidate2加入conditional FP64正常/zero输入的原cell XY包络与推导舍入界，subnormal/nonfinite显式保守回退；不改物理方向/单元大小。独立72组mapping/Jacobian/SVD/recenter通过，1759正常FP32跨指数Fraction边界含982真inside无漏判，旧见证已修；不是全非线性square证明。旧候选与v1证据不覆盖。

root独立440项native CPU：304执行通过/136条件skip，215prebuild active/snapshot及187runtime SHA全匹配。5个unique实际GPU门槛全过、required skip0；6owner关闭后Vulkan0/0、global live0、alloc/free平衡与当前bytes0。验证HDR2.0、真实LOD、GUIDE64/sensor、seam/yaw对原bilinear源、pole单call/tap/fallback及UV1x1；新native+旧9shader真实cube HDR上传131040B/linear2.0，旧native对新11shader在创建前拒绝且counts0。新源64×32/7mips/43696B加dummy4B实际冷上传，旧cube dummy24B分别核对。总158.90s含首次JIT，不当作GPU timestamp或实时帧率。

见root-source-panorama-unit-audit.json及source-panorama-unit-delivery-v1。bundle1d2a7202eff611433eca73510b65893545457c8f5eac4486d02b7f7256a4b60e，DLLd3afc59b9b6630ca54c960797ab3aa2336fbb3c0fcee0f2869e1c7d1115ba6ce。下步仍需原environment_hdr同预算seed0×8 off/on复测；功能交付不替代正式画质、原53/新增23或两段完整影片。

## 源HDR原环境同预算诊断

source-panorama-candidate2-env-pilot-acceptance-v1在采集前冻结187runtime/397source-input。source-panorama-env-pilot1只跑原environment_hdr、GGX/GUIDE64、seed0、off/on各8draw；2owner/16accepted，source/runtime/协议/参考/输入后验一致，Vulkan/闭资源0。root-source-panorama-env-pilot1-audit.json从原ROI/CPU fine参考独立重算，root-source-panorama-env-pilot1-budget-bits.json另核原off全图raw/mean bytes（含signedzero）与先前五case基线完全相同。

alias mean RMSE0.13463674653075375→0.041810520782613436，ratio0.3105431604666938（下降68.9457%）；on相对线性亮度偏差−0.00064978%。off/on真实全部光学计数相同：paths12,582,912、rayqueries26,738,688、transmissions25,165,824等；on普通源环境12,582,912 calls/19,836,608 fetches、40显式fallback/maxLOD10。源1024×512/11mips/11,184,816B，实际冷image bytes11,184,820含dummy4，一次上传，不逐draw累加。

8次capture调用墙时off0.3864s/on0.4637s，owner含源准备各约6.3s，整个诊断12.90s；不是GPU timestamp/稳定FPS。原门槛保持，单seed改善不替代7case/8seed正式通过，formal=null。现同187产品/397受锁源串行执行原53、精确新增23及旧6关键帧回归；完成后再冻结正式画质入口和最终审计工具。

## 旧回归探针入口兼容修复

同187产物的首次原53回归在37run/36pass/1error/0skip按failfast停止；失败为WholeShadowDevice.compile_camera旧单行文本锚点StopIteration，0.0246s/0returned owner，未进入GPU精度计算。source-panorama-same-product-regressions1保完整旧结果与403前版本397受锁源/runtime后验、关闭资源0；没有把36项部分成功记作完整回归。

40a86de1b0fb9a1319266c5a4bea93e73d0f4ccf只改2份测试：用唯一camera分支/raster delimiter替换测量入口，保全部production helpers/raster、原measurement body和production-camera保活调用；缺失/歧义拒绝。root独立4tiny CPU及全native444（308执行通过/136条件skip）全过。新source-panorama-candidate3-test-instrumentation冻结216源并构建，root独立逐187 actualbytes全部等C2、所有package/native/shader源不变，只有原shadow测试修改及新增rewrite测试。证据root-probe-instrumentation-candidate3-audit.json。

新source-panorama-candidate3-regression-acceptance-v1冻结403source-input/187runtime后，在source-panorama-same-product-regressions2重新顺序执行原53→新增23→旧6关键帧；不复用失败首轮部分计数。生产产品仍bundle1d2a7202eff611433eca73510b65893545457c8f5eac4486d02b7f7256a4b60e。正式静态/运动/影片尚未启动。

## 同产品原53通过与Windows探针长路径处置

source-panorama-same-product-regressions2/original53完整53/53通过，0failure/error/skip，341.04s；root-source-panorama-original53-audit.json独立核187runtime/403source-input当时后验一致、53unique IDs、逐test global live0及70个保留validation snapshot全0。17snapshot未含live字段，不补造；逐test真实global counts另核，1个predevice拒绝无cached owner snapshot如实列明。包括原距离/Fraction、matched-IOR Beer、frame48/58/85/152与预算耗尽历史失效等合同。

随后新增23在第8(world probe)编译准备停下：7pass/1compile failure/0skip、0world-owner，未启动legacy。冻结include的resident_dielectric_main_precision.glsl实际存在且SHA匹配，但绝对路径恰260。short-path-probe-replay1用相同wrapper/compiler与36源文件逐bytes/SHA核对，仅-I目录改短（-o另存以保失败原件）：长路径return2、短路径return0，0GPU/未load DLL，403/187前后匹配。没有改生产、测试数学、阈值或输入。

新短a4/manifest.json冻结408source-input/187runtime，probe include最大路径213。root-a4-identity-correspondence.json核旧403全部snapshot保持、新408 active/snapshot相同、全部repository source/test/consumer及187产品一致；唯一共同验证输入变化为freeze helper增纳审计receipt，非运行渲染算法。Q3/r4/add23将从头重跑23，后续r4/legacy重放旧6帧。旧长路径失败原件保留，原53不无理由重复。

正式采集将采用独立static/motion/short/film目录防jsonl同tag混合，retention仍按整个正式root并集≤768MiB审计；不按phase倍增预算。原planned命令artifact保留为历史，新的phase runner与最终审计工具在正式采集前另行冻结。

## 完整账本无损压缩与功能fixture收口

Q3/r4/add23第二轮按failfast停20run/19pass/1fail/0skip，world367/required10/latent15三probe均已实际通过但不冒称完整23。失败为旧full HDR_miss断言非零LOD；原source8×4/4mips/688B实际calls768/taps775/fallback0/fatal0/valid1/LOD0，合法各向异性L0工作。它原来经cube face32扩大坐标密度，新source保8×4不再保证minification。仅功能fixture有此前提错误，正式1024源/ROI/参考/阈值均不改。

c7a2d5bc2e61d86e9bb527991976e561ba3494b3只改该HDR_miss方法内构造64×32 constant1源，其余helper和method AST不变，保原>0断言。新增独立UV finite-difference锚点在原cell offset(4,0)/fx4给出64×32 major8/π、minor4/π>1，而旧8×4都<1；root host6CPU通过，当前native445为309通过/136条件skip。新artifact runner v2在unittest.stopTest实际cleanup后记录全部owner/五库global counts/telemetry；即时failure snapshot另标scope，旧失败行cleanup前的open不冒称真泄漏或已关闭。3个CPU行为模型覆盖失败后关闭、正常关闭、未关闭拒收，旧记录不覆盖。

5b4ac62910d5818da25214ccb1ca990eedd2c13f新增完整JSONL gzip opt-in，legacy默认False保原序列化bytes；B3 main仅启用gzip。直接逐member压缩后append，不产/删plain中间件，逐实际compressed bytes检查预算。6storage和原19driver CPU通过；实际原16行496949B→102577B，回解含全部字段/顺序/Unicode/signedzero逐bytes相同，actual auditor CRC/截断负例拒。ledger-storage-v1/storage-only-proof.json逐AST证明全部capture/backend/paired/static/motion/film及IO其它函数不变，只有main一个关键字和IO constructor/append变化。总cap仍768MiB，不通过拆phase增大；按旧实际行估算17984primary未压缩日志约533MiB，压缩约110MiB，给必须保留的浮点代表图留预算。

C4只绑定上述测试/存储身份并复核187运行文件仍等C3，随后新短freeze+v2完整重跑23与旧6帧。当前没有正式静态/运动或新影片通过声明，L06物理v1仍7passed/3unknown等完整fresh23后出v2。

## 全功能回归完成与正式采集冻结

C4在源/测试收口后冻结216prebuild，root独立187runtime实际bytes全部等C3、package/native/shader全部源不变，只有已审单方法fixture和host CPU锚点两测试变化。a5在采集前冻结416source-input/187runtime，Q3/r5/add23 v2完整23unique/0fail/error/skip通过，23条真实post_cleanup全有且零audit错误；root-r5-additional23-audit.json独立核42个returned owner最终telemetry平衡/当前bytes0、115次五库global counts0。闭包不借即时失败callback补造，旧19pass/1fail缺post仍保历史边界。

r5/legacy以旧smooth/legacy/48B在一个owner完成0/48/58/85/152/299，每帧8RGB=48批+6sensor-only=54calls，55.277s；12个原baseline raw/mean float SHA全部逐bit相同，sensor-only不改raw/mean/history。结束alloc40/free40、device/host/live0、Vulkan0/0，416源/runtime/original mesh/HDR/state后验保持。原53成功53/0skip来源不同旧403manifest，但生产/math/实际执行输入与187产品由明确桥接证明；不重复已有可信GPU结果，不声称旧完整300帧重采。

l06-physical-gates-v2.json（SHAaf1631ba369c4d01abb967b4fed3d50a40a21400d67c4330f6d7faecb4862d80）以实际fresh23绑定world367、required10fatal+失效旧HDR/guides、15×9 latent及13raw/wrapper/SPV；10required全true。当前15CPU、NDF/PDF+null/单散射power≤1.02/eta Jacobian/零质量、同u CPU JVP与设备activity分别列证。未承诺的raw GPU JVP导数对照仍optional unknown，不用漂亮图替代物理门槛，也不新增未承诺阻断。

最终审计3artifact冻结后root14CPU通过，再以真实existing original53/23/pano5/legacy/L06/storage逐scope解析及首末hash实测通过，full_acceptance保持null。最终短a6/manifest.json在正式采集前冻结436source-input/187runtime，纳独立CPU静态/40matched-motion参考、源/产品/协议、L06v2、lossless ledger proof、phase/audit/media工具和历史桥接。最长shader include213避免已证MAX_PATH问题，bundle仍1d2a7202eff611433eca73510b65893545457c8f5eac4486d02b7f7256a4b60e。

正式root统一r5，static/motion/short/film分phase避免同tag/jsonl混合；整个root加外部复用结果并集≤768MiB，free≥100MiB，append-only完整gzip日志不删除任何历史。preflight完成后授权short先跑6原窗口off/on各8=96draw/2owner，以全尺寸真实cost/12完整NPZ估算后续资源，再启动多seed静态/运动/两300帧影片；目前没有正式numeric/影片pass声明。

## 全尺寸失效证据与有界GPU工作修订

r5/short真实失败：off/frame0/state bb59ee…2ae，仅batch0/1成功，batch2的native timestamp读取返回VkResult1 NOT_READY，finally close又返回vkDeviceWaitIdle=-4 DEVICE_LOST。0完整frame/0NPZ，原mean拒读；closures passed=false，虽然逻辑alloc50/free50/live0及validation0/0，也不能称干净关闭。旧原件与18份逐bytes副本在short-fail-a6；root-short-device-loss-identity-audit.json在源码变更前独立核436active/snapshot及187runtime后验一致。未读到近期System Display4101事件，不把原因断言为OS TDR。

成功前两批capture API墙时2.97635/3.05081s，每批约24.7m paths、55.0m main rayqueries、246m shadowqueries与43.7m rough事件；第二批仅1次软件shadow恢复（12tri/8node）、main恢复0，不能把事件数当FP64 ALU数。最后成功profile两capture GPU render累计5.94069s、copy0.000435s，不代表失败第3批耗时。不是storage门槛触发，整root约239.94MiB/free约2GiB。没有自动重试、降分辨率/样本、换seed/参考或修改系统超时。

总体计划先插入Q08有界调度子单元，再恢复正式验收：begin一次（TLAS/status/全屏raster或sensor）、保持全局viewport与原绝对gl_FragCoord/RNG的row-major非重叠64px scissor，每tile独立command/submission/fence，最终一次guides barrier/线性mean/display/copy/publish。全逻辑曝光仅一次status reset、共享原shadow/main预算，不按tile清fatal或扩大预算；每pixel原C/F循环和加和顺序不拆。跨提交有真实SSBO/image依赖，不能以fence替代内存依赖；query/fence/command真正完成后才复用。任何tile失败整exposure poison，旧raw/mean/guides失效，不发布部分图。

拟独立optional调度ABI1/info96记录planned/completed tiles、actual submissions、phase/failedtile与真实逐submit GPU max/sum，不改SPV/采样和旧status布局。public dielectric_tile_size=None仅已有unique-fullscreen RGB GGX自动64，0作单块参考，显式32/64/128/256严格准入；旧smooth/r0默认单块路径保持。先声明API/验收合同、CPU partition/lifecycle与小GPU单块/多块（奇数尺寸/块边、raw+mean+GUIDE64+sensors、RNG、8批/reset、末块失效）等价，再新冻结原960540参数短窗。新DLL必须重新实际跑81合同及正式采集，不能沿用旧C4同产品通过。

分工：HDR负责原生调度/ABI/同步/小GPU，geometry只读审等价与未来审计元数据，materials只读评估现shadow路径是否已有保守broadphase以定位高query成本，不先做未证优化；root保失败原件、修改计划/CSV、独立冻结/审核和单GPU排队。当前无完整画质/影片完成声明。

## 有界提交子单元实现与小图验收

7b36808767c0742c1763be2d511318599b3fbe20实现optional scheduling ABI1/info96与64px默认块：同一全局viewport/像素坐标/RNG，setup一次、绝对scissor tiles逐submit/fence、finish一次。原186生产SPV逐bytes不变，192B status与全曝光恢复预算不变；跨提交显式内存/image barrier，最终验证后才推进history与发布。GPU时间记录实际完成提交的sum与max，不能从有界像素面积推定执行时间上限。

candidate3冻结220prebuild/187runtime；root独立SHA与实际bytes核对通过。9 CPU和7小GPU/0skip通过，单块/多块/奇数尺寸/块边的raw、mean、GUIDE64、display、sensor逐bytes一致，8批/reset计数正确。合成末tile在第二批最后3像素执行原production transport后置fatal2048：4/4tiles与6次提交完成，attempts2/success1/valid0，第二曝光不发布且旧raw/mean/guides拒读。14实际owner最终closed、alloc=free、device/host/live0、Vulkan0/0。负例仅证明事务行为，不作为物理正确性依据。

下一门槛保持原960×540/C16F8/E32/K16/seed0，off/on各8批完整frame0，核135tiles/137submissions/完整NPZ及旧首批bytes。全尺寸尚未执行；旧device-lost失败证据保留，当前不能声称调度解决根因。新DLL还需fresh81功能、物理证据与完整静态/运动/影片验收。

## 分块全尺寸frame0预检通过与实际成本

a7冻结459输入/187产品（bundle9ba5e72f8c826b1b902ee425cf3d3f5cdf806a875248f1139bfe8d2b4c40eda0）。原960×540/C16F8/E32/K16/seed0/studio/source HDR/显示参数下off/on各8批全部通过；每批135/135tile、137真实提交与timestamp、一次history推进，2完整NPZ共16接受draw。root-work-chunk-frame0-pilot1-audit.json独立核全部当前/快照/产品hash、四float32数组完整shape/bytes/guide closure、2owner关闭后allocfree/device/host/live0与Vulkan0/0；off首批raw与raw guides逐bytes等旧r5失败前成功首批。旧失败原件保留，本轮只证明frame0此配置完成，不推广为所有负载免设备丢失或根因已解决。

off8批capture38.0811s、GPU sum37.2404s、max chunk0.1555s；on8批capture455.3764s、GPU sum454.1212s、max chunk2.7282s。owner初始准备off48.6921s/on163.6526s、显式HDR/guide读回各约2.3s；整pilot717.6685s。单NPZ off40942485B/on40755295B，均含raw/mean/raw_guides/mean_guides四完整数组，不能以只记录capture成本推断整段FPS或忽略存储。

在长采集前追加两个等价成本子单元：只对shadow-query普通统计word10做invocation私有checked sum与一次global flush，保0/18/24/25即时全局控制及custom probe main旧语义；先完整四数组/最终整数峰值/overflow与history失败验证，不预言加速。另按真实完整NPZ对lossless codec/layout做CPU benchmark；原件、数组、dtype/shape/C-order bytes和所有字段保留，legacy默认不变，cap仍768MiB。JVP仅先只读审不变输入重复校验能否安全移出guard循环，不省guard/采样/F64公式。后续新产品fresh81/物理证据、六短窗和完整静态/运动/影片仍待完成。

## JVP不变输入检查的等价提案

真实full on每批约57秒、约4360万JVP/2.18亿latent评估后，按jvp-readonly-performance-design-v1只增加一个独立候选：四个guard共享frame/r/IOR/u不变检查在首个实际endpoint懒计算一次，后续只复用布尔结果；每endpoint的wo检查、normalize、VNDF/Fresnel/branch/null/critical、四guard与secant收敛、F64表达式顺序、reason优先级及primal计数保持。原公开latent helper保留，候选逐raw64返回字段/reason/计数对原helper，完整四数组/最终计数对C5与fresh81才可接受。SPV静态OpVariable与function-call数量不当作实测寄存器/溢出或瓶颈证据；本提案不patch DontInline、不预言提速。

执行先artifact候选与CPU设计证据；统计聚合先小GPU、成本单批诊断，再按候选独立冻结/字节对照。只有最终产品通过完整门槛才恢复长采集，所有旧试验保持原样。

## 存储改用标准格式与跨阶段复用候选

实测普通LZMA-F仅将off/on完整包降至约29.49/28.77MiB；字节重排专用格式仅约26.73/27.81MiB且增加reader成本，本轮不采用。改拟保持标准np.load的LZMA-F NPZ opt-in、同完整内容SHA跨phase只存一份（每次曝光仍实际采集且各自保留独立state/seed/receipt），并将完整JSONL以显式关闭的单gzip流压缩，让重复元数据共享字典。legacy默认原DEFLATE/C布局及独立gzip member保持；新replay可显式选存储模式。

单gzip流要保留原序列化逐bytes、CRC/EOF验证和失败证据：每次append先copy compressor状态生成完整待写片段，预算检查后才提交状态，预留footer，finally显式close；失败不删除旧数据。共享NPZ只允许真实压缩bytes/内容SHA全等复用，所有receipt保原字段与逻辑tag，跨phase对象在同整体root计一次真实bytes，cap仍768MiB。先以真实短窗体积检验，不按预计压缩比例冒称预算通过。

同时拟审测试probe bundle是否复制了未消费的生产SPV；只减少部署副本、不删数值fixture/结果/编译源/必要依赖，实际GPU门槛和before/after SHA仍完整。所有数值方法和验收阈值不变。

## 普通shadow统计聚合小单元通过

61bc992abcd20b76412835b60b53592b4e620a2c仅对word10做fragment私有checked sum与一次flush；0/18/24/25与所有物理/RNG/光学表达式不变，custom main不Begin时仍即时global。source-cpu-delivery-v2对应9CPU通过（含真实构造legacy/rough/inert三fixture）；word10-candidate2冻结222源/187产品，实际运行文件逐bytes等candidate1、DLL仍e55c9439…82996。sc6b 5真实GPU/0skip通过，root独立核7owner最终closed/allocfree/currentbytes/live0/Vulkan0/0与全局counts0。小图legacy/fullscreen两批raw/mean/raw_guides/mean_guides/display/sensors及全部最终光学/恢复整数与C5逐bytes相同；custom direct shadow main global10=1，动态UBO local wrap与global flush overflow32均拒第二曝光且旧三history拒读。

旧sc6首轮1pass后新fixture方向未归一化，在第二测试GPU创建前被DirectionalLight合同拒绝，未改断言/生产数学；原失败原件保留，新增CPU真构造后fresh candidate2完整重跑。root-word10-small-gpu-audit.json核当前222源及187产品后验一致。a8另冻结274输入供全尺寸单批成本诊断，不冒充off/on各8批或正式画质；完整四数组/最终产品81及影片仍待验收。

C6 a8全尺寸单批成本诊断完成：off/on各1capture，raw与raw_guides完整C-order bytes及所有有效最终整数/峰值逐项等C5；2owner关闭资源/Vulkan0，root独立核274输入/187运行文件后验。off capture5.1848s/GPU4.7833s/setup83.4399s；on56.8679s/GPU56.3218s/setup287.5358s。独立单次非稳定时钟benchmark，不宣称统计聚合显著加速；on相对C5约57s仍未见明显提升，继续审重复检查，不能把原子调用减少换算成FPS。该记录非完整8批mean或影片验收；root-word10-frame0-diag1-audit.json保留full_eight_batch_pass=null。

## 标准存储与不变校验复用单元完成

6fdf4405f67bfd621aba4d51045cf03824514cfd（标准NPZ/CAS）root16CPU通过；62ecc2bdbed22b44344b89da83086ebf2940a4f9（事务gzip stream与main显式finally close）root56CPU全部通过。默认legacy DEFLATE/原布局/独立members逐bytes不变，新B3 main默认标准LZMA/F、共享对象root显式且整体cap768MiB；原21个非main capture函数/非main模块AST及IO类外AST不变。16真实ledger原149018B，独立members58836B→stream8874B，解码逐bytes/CRC/EOF相同。真实off标准LZMA-F包30923680B逐包SHA等原内存benchmark，不以此推定所有后续包大小或总预算已过；BZIP2与专用shuffle均实测无足够优势，不新增reader。

8378868fcd0c26957da1ccefb2e32779170efd00仅在JVP第一次实际guard endpoint缓存固定frame/r/IOR/u检查布尔，保所有wo校验、四guard、原primal公式、reason/计数；公开latent helper仍原SHA。root7host通过，a9冻结529输入/187产品(bundle49321f3e…4ce3a)，23动态GPU case的6latent+18JVP双精度字段共552对raw64与全部flags逐位等旧实现，13valid/10invalid覆盖，单owner关闭allocfree/device/host/live0、Vulkan0/0。原23fixture/所有原始RGBA32F先保留再断言；部署仅保4实际bootstrap+新probe，原wrapper/fixture/decoder/判定不变。root-c7-raw64-equivalence-audit.json独立重解23552B原始结果，核新旧不同JVP源与当前helper SHA，529/187后验一致。GPU gate只证明有限设备上的等价，不作完整画质或加速声明。

当前native CPU discovery482：334执行通过/148条件skip，真实GPU合同独立队列必跑；C7 fresh exact23已启动，之后必要81/调度7/独立物理、完整8批预检与静态/运动/影片仍待完成。冻结v1 auditor的storage-proof是可选历史例外；fresh同源最终不传旧--storage-proof，STORAGE_CHANGES空并继续严格当前源/产品hash，无需放宽或改旧审计器。

## 可选初始化缓存候选（先隔离评估）

C6单帧实测setup off83s/on287s，C7 fresh23还观察到多owner期间持续高CPU准备。源码所有vkCreateGraphicsPipelines当前传VK_NULL_HANDLE，不能从这些观察直接断言所有耗时归因。按Khronos规范/官方pipeline-cache sample，先隔离评估VkPipelineCache的数据复用；不更改shader/像素采样/质量协议，当前C7回归继续，未经收益与等价门槛不接入正式采集。

最小候选采用NativeBackend(pipeline_cache=False)显式opt-in和专用cached-create/query/cached-destroy可选ABI；不请求时旧调用路径不变，旧DLL请求在device前拒绝。每owner仍全新VkDevice/Context/私有VkPipelineCache并关闭全部GPU资源；仅base+camera重图形创建使用该cache。一个loaded native DLL镜像保留单key最多64MiB应用CPU blob（明确不是跨复制DLL的进程总cap，也不包括driver/JIT内部内存）；key包含vendor/device/pipelineCacheUUID/driver。无磁盘缓存、无Context/帧/mean/RNG复用。seed加载字节只证明传入数据，不等价cache hit。VK_INCOMPLETE、超界、DEVICE_LOST不发布残缺blob，cache失败保原错误和完整GPU关闭证据。

先在artifact克隆中实现/编译，不修改冻结repo；186SPV与C7逐bytes相同。GPU小图用原full-normal shader族做空cache及2个带seed的新owner：全部HDR/mean/GUIDE/display/sensors/有效最终计数逐bytes，关闭资源/Vulkan0；暖owner图形创建API平均墙时≤首次空cache50%才纳入。必须区分创建API时间与整个setup，不将初始数据量或调用数当渲染FPS。接受后才复制已核同bytes源码到codex/rendering、冻结新DLL并fresh81/7及完整正式验收。当前只有只读设计，无缓存实现/命中/提速通过声明。

参考：https://docs.vulkan.org/spec/latest/chapters/pipelines.html 及 https://docs.vulkan.org/samples/latest/samples/performance/pipeline_cache/README.html 。

f775978dce1e366f84ae7abafe81221999275b34部署精简单元已由当前r6/add23三真实GPU方法通过并核post_cleanup；每探针4原SPV+1新编shader。world目录40393141→1237312B，required-rejections40187550→1054612B，latent39969658→812563B，三个目录实际总省117445862B（约112.01MiB）。这是整目录实际值，不把仅SPV副本理论113.26MiB当完整结果。原wrapper/fixture/编译flag/数值阈值和输出字段未变；完整23当时仍运行，不冒称全部回归完成。root-probe-minimal-deployment-gpu-audit.json记录范围及已完成三方法的实际关闭证据。

## C7 fresh exact23 完成

r6/add23 在 A9 529输入/187产品上完成23/23真实GPU方法，0失败/0错误/required_skips=0，3847.54s（含CPU/driver初始化，不是GPU渲染时长）。23个post_cleanup与当前源/产品后验均通过；此结论不涵盖尚未执行的原53、panorama5、work-schedule7及正式画质/影片。原53排队脚本将不存在的skipped字段当成门槛，提前中止且日志0B，未创建后续GPU owner；保留该调度失败，后续按实际required_skips与明确count严格判断。

可选管线缓存已在隔离artifact编译，preimage2固定264源/187产品；root独立13CPU全执行与186个C7 SPV逐bytes核验通过。缓存实GPU四fresh owner等价/性能准入正在运行，生产仓库仍未引入该候选，不能声明命中、收益或完整验收。
## 缓存隔离准入未通过：保持旧产品并审执行块

pc8/gpu-admission-v2实测disabled-reference八批完成，empty-cache owner完成两批，在第三逻辑attempt（batch2）tile0报timestamp VkResult1，close报-4 DEVICE_LOST；其seed_bytes=0，无warm owner/无成功serialization，缓存性能与等价准入均未通过。不能由时间线直接把故障归因为缓存/驱动。源264 active+snapshot、187产品与原pre/post全部同SHA；原失败七文件保留并锁SHA，failure-audit-v1给出独立审计。

逻辑资源/alloc/current-bytes归零不代表成功关闭：失败owner poisoned=1，cleanup_errors保留close -4；旧launcher的两组局部closure checks遗漏close_error/poison，不应当作clean，overall实际false而未误接纳。其success2累计GPU4.5180s；失败attempt显示38,432ns只对应已成功读回的setup，失败tile耗时未知。disabled八批累计GPU16.3366s，末批tile约1.9679s；像素面积有界不保证执行时长。

暂停长采集与缓存合入，先评估更小执行块。35×33由64改32后最大块仍1024/1155=88.66%，只减11.34%面积，不能保证稳定；候选方案是扩展显式16小块、默认64和既有行为保持，再以原场景/种子/曝光八批验证逐bytes与提交原子性。任何新实验均先登记参数与完整逐批失败/关闭证据；不得同参数自动重试、提高TDR或下调物理样本。后续全部画质/影片仍未验收，CSV无新增demo。
## 执行计划 v2：显式16压力验证、32正式候选

按liquid-b3a-execution-tiling-v2.json先修计划再分派实现：允许显式tile16，默认64及原0/32/64/128/256行为保持，96B/ABI1不变；新增可选最小tile capability export，旧DLL请求16须在device创建前拒绝。保原7调度方法并新增独立第8方法，完整比较所有planes/raw/mean/raw+mean GUIDE64及5组有效计数，验证sensor-only不推进history/调度；计划16 actual closed owners全部实GPU通过。

缓存的新压力实验仍原35×33/full-normal/HDR/studio/C16F8E32/field16/seed/四fresh owner各8批，tile16为9tiles/11提交，逐批立即保存SHA/计数/实际状态，并核历史disabled八批；成功/拒读/close_error/poison全部留证，暖两owner创建API≤空cache50%门槛不变。此改变只细分camera tile阶段；setup/finish仍原全幅，最大tile256像素不等于所有GPU chunk≤256，更不是执行时间保证。旧C8失败与未完成比较保持原状。

实际小单元/缓存准入通过后才接正式高负载32（960×540=510tiles/512提交），先完整frame0 off/on各8批和6短窗；新增严格schedule auditor v2保原v1不改，所有物理draw/owner总数、质量阈值、样本、768MiB整根预算保持。候选在独立pc9 artifact实现，root实GPU核验后才决定合入，不能把计划或CPU测试当实GPU通过。
C9完整生产构建图候选已冻结：attempt-production1实际DLL05af01cc25624f707306c83a031c8e999688394785f2a801800db48e3e752932；186SPV均由原依赖图实际编译并与C7逐bytes同，CMake原b80b83无例外，264源中仅14个feature paths与当前repo不同，其余250同。native实际flags沿用C7/C8的/O2 /Ob2 /DNDEBUG /W4 /EHsc、FloatingPointModel空；之前继承记录将native误写显式/fp:strict应纠正，CPU-reference独立strict不受影响。构建后处理旧路径/GBK错误原件保留，独立finalizer只取build-production1实际输出且无重编，不将旧9f3产物充当本次构建。

root独立39CPU全部执行通过；完整native506=356pass/150条件skip，非GPU通过。preimage4固定264源/187产品；root-unit-freeze1严格schema adapter再pin285个输入（诚实标artifact-prototype/未合入），compiled/build声明SHA、全部active/snapshot/真实origin/源CMake/186shader均核；第二agent独立复核同结果。8方法/16owner真实GPU调度现于pc9/gpu-unit8-production1执行，未完成前不计通过，不启动下一个GPU任务；之后缓存16压力准入仍须新实测，正式32/画质/影片未验收。
C9生产图原型的8调度方法已实GPU全部通过：0失败/0错误/0skip，16 actual returned owners、16次原close均正常、572 allocations=572 frees、Vulkan0/0/current bytes/live全0，285输入/187产品及三方264源后验全SHA一致。1181.88s含大量新会话/driver管线初始化，不作渲染FPS。原7方法完全保留；新增第8在粗糙slab35×33/8批，monolithic0与tile16完整所有planes/raw+mean HDR/raw+mean GUIDE64及5组有效计数字典相等，sensor-only保持旧history/调度。该小单元不冒充full-normal压力或正式画质；root-c9-unit8-close-identity-audit.json与pc9/root-unit8-production1-independent-audit.json各独立核实际数据。

现仅串行启动新的full-normal/tile16缓存实验pc9/gpu-admission-v4，旧pc8失败不覆盖、不按同参数自动重试；将保32个逐批完整标准NPZ、所有实际计数和close状态，并与历史disabled8全SHA逐批比较。缓存等价/性能门槛、32全尺寸预检、全部正式画质和影片尚未通过；C9代码仍artifact-only，CSV继续部分完成且无新增demo地址。
## C9复杂场景仍拒绝，C10最小helper安全计划

pc9/gpu-admission-v4实测在disabled-reference（cache requested0/created0/seed0）batch0 attempt1拒绝：tile16计划9、完成3，tile3=[0,16,16,16]失败；timestamp1/close与stored_close_error均-4/poison1。0完整capture/0NPZ，raw/mean/rawGUIDE/meanGUIDE在close前实际均Unsupported拒读。4个成功计时间隔是setup+tiles0..2，合3.004701984s、最大2.330243840s，不能把它归到某个phase或当失败tile时长。输入264active+snapshot/187actual runtime与origin全核；独立冻结cache auditor判False，旧数据全保留。实际故障发生于cache关闭，不能归因缓存；小slab调度通过不能替代full-normal压力。

新计划liquid-b3a-helper-safety-v1.json已先登记：actual camera SPV7c3751…6921可达161函数，DPdx/DPdy/Fwidth/implicitLOD/quad/CAS均0、有EarlyFragmentTests、无helper早退。根据[Vulkan规范](https://docs.vulkan.org/spec/latest/chapters/shaders.html#shaders-helper-invocations)，helper原子返回poison且buffer stores无效；现DSP word18 claim后写scratch无效却继续读/排序/取slot及primitive，存在明确规范风险。未证明本次实际生成helper或进入此链，故不称已证根因。

C10仅camera main最前对gl_HelperInvocation四输出0后return，保所有非helper函数/公式/RNG/普通raster main不动，验证原源逆变换、actualSPV无跨lane依赖且非camera SPV逐bytes不变；不加入新的native调度ABI混杂变量。诊断另在真实Resident.info copy-overlay：缺accepted RGB/status readback或poison时不再仅因初始/旧fatal0称counters_valid=True，纯ABI decoder与所有成功五组字典保持原键值。

先focused第8粗糙slab方法与历史C9逐包/计数比，再原full-normal四fresh owner各8批/32NPZ/历史disabled8黄金和50%创建API门槛；完整新81/8/物理与32原尺寸8批/6短窗、全部原画质/影片仍必需。新拒绝即停队列，不做同参数自动重试、不改TDR、不降采样或阈值。当前仅计划，代码仍隔离artifact；source-level风险修正若通过也不自动构成故障根因证明。

C10 的 8 批小场景输出与 C9 逐批一致。原 35×33 压力场景在关闭缓存时仍于第一批的第 4 块丢失设备，完整捕获为 0，计数已正确标记为无效。此次运行结束后已停止该候选的 GPU 队列。
