<p align="center">
  🌐 <a href="README.md">English</a> &nbsp;|&nbsp;
  <strong>简体中文</strong> &nbsp;|&nbsp;
  <a href="README.fr.md">Français</a>
</p>

# 水系锌离子电池自主材料加速平台（MAP）

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Live_Web_App-FF4B4B.svg)](https://zinc-ion-battery-map-bvpghpfevrln9egmrecfgr.streamlit.app/)
[![RDKit](https://img.shields.io/badge/Cheminformatics-RDKit-green.svg)](https://www.rdkit.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

一款专为<strong>水系锌离子电池（ZIB）</strong>科研人员打造的交互式研究平台，一站式集成文献电解液添加剂筛选、配方实验设计（DoE）、自动移液方案生成以及电池测试仪原始数据分析等全流程功能。

🌐 **在线体验（无需安装）：**  
👉 [在 Streamlit Community Cloud 上启动应用](https://zinc-ion-battery-map-bvpghpfevrln9egmrecfgr.streamlit.app/)

---

## 🚀 快速指南：五大功能标签页一览

使用本平台无需任何编程基础，所有功能均整合在一个包含五个标签页的交互式网页界面中：

* **标签页 1 — 自动化实验运行（演示模式 / Demo Mode）：**  
  点击 <strong>🚀 运行自动化实验</strong>，即可一键完整观摩端到端的自动化科研工作流演示。平台会自动迁移文献报道的添加剂体系、校验水溶性上限、设计多轮实验矩阵、计算自动移液加液体积、分析电池循环数据并筛选出最优电解液配方——全程 **100% 离线运行**，无需上传个人文件或配置 API 密钥。
* **标签页 2 — 文献检索与添加剂发现（步骤 1）：**  
  通过 Semantic Scholar 与 OpenAlex 检索经同行评审的学术论文，或直接上传 PDF 文献，自动提取已测试的电解液添加剂、最佳浓度、基础锌盐及保护机制。随后，平台会基于 RDKit 筛选化学结构相似的候选分子，并计算其理论水溶性上限，助您在动手配液前就清楚哪些候选分子能真正溶解于水。  
  > 💡 **步骤 1 强烈推荐 — 使用免费的 Google Gemini API 密钥：** 虽然标签页 1 的闭环优化模拟（<strong>🚀 运行自动化实验</strong>）、RDKit 溶解度/相似度计算、DoE 配方规划、OT-2 移液方案以及步骤 3 的电池循环数据分析均可 **100% 离线运行**，但<strong>强烈建议为步骤 1 的文献检索与 PDF 提取配置免费的 Google Gemini API 密钥</strong>。基于正则表达式的离线规则仅作为基础兜底方案，难以从不同版式和表述的科研论文中稳定提取基础电解液、最佳浓度和作用机制。只需免费申请一个 Gemini API 密钥（[在 Google AI Studio 1 分钟内免费获取](https://aistudio.google.com/app/apikey)），平台即可以<strong>每次 API 请求批量处理 5 篇论文</strong>的模式调用 <strong>5 个内置模型预设 + 自定义模型 ID</strong>（默认 **`gemini-3.5-flash-lite`**、免费备用 **`gemini-3.1-flash-lite`**、**`gemini-helium`**、**`gemini-4-neon`**、**`gemini-4-carbon`** 或自定义模型 ID），高效节约配额（详见下方的 [1 分钟快速配置指南](#gemini-api-key)）。
* **标签页 3 — 电解液配方与移液计划（步骤 2）：**  
  选择目标锌盐（如 **ZnSO₄**、**Zn(OTf)₂** 或 **ZnCl₂**），生成均衡的实验设计（DoE）矩阵，系统考察添加剂浓度与锌盐摩尔浓度的配比组合。平台会自动计算每个样品瓶所需的母液与去离子水精确移液体积（**µL**），支持导出可直接导入 **Opentrons OT-2** 自动移液工作站的执行方案，并内置交互式<strong>湿实验贝叶斯优化（BO）工作台</strong>（支持在切换至 **EIS 阻抗预筛** 目标配置后，直接录入或导入由 ZView / RelaxIS 外部拟合得到的 R<sub>ct</sub> 与 R<sub>s</sub> 数值）。
* **标签页 4 — 电池循环数据分析（步骤 3）：**  
  直接上传单份或批量来自 **BioLogic**（`.mpr`、`.mpt`）、<strong>新威（Neware）</strong>、<strong>蓝电（Landt）</strong>、**Arbin** 或 **Excel/CSV** 的原始测试数据，覆盖<strong>五种受支持的电化学测试技术</strong>（并支持带内置 EIS 防护提示的 **`Auto-Detect` 自动识别**）：
  * **Zn||Zn** 对称电池恒流循环测试（沉积/剥离、硬/软/电阻性短路与钝化失效诊断）
  * **Zn||Cu** 或 **Zn||Ti** 非对称半电池恒流测试（库仑效率与成核过电位）
  * **Zn||正极** 全电池恒流充放电测试（容量保持率、能量效率与寿命终止/异常检测）
  * **循环伏安法（CV）**
  * **线性扫描伏安法（LSV）**（电化学稳定窗口与腐蚀电流）
  * **多文件批量分析流程：** 同时上传多份测试文件时，标签页 4 顶部将呈现<strong>批量质控汇总（Batch QA Summary）</strong>卡片，支持一键导出<strong>多工作表 Excel（<code>.xlsx</code>）</strong>与 <strong><code>.zip</code> 批量打包结果</strong>；内置<strong>全部文件对比（Compare All Files）</strong>交互式 Plotly 叠加对比面板，可按共享测试技术分组叠加曲线（支持混合批次的技术切换、文件多选以及视图模式切换，如对称电池的过电位/电压包络视图与全电池的容量/保持率视图）；并提供<strong>单文件一键切换胶囊按钮</strong>，快速深入查看任意单颗电池的完整诊断并提交至贝叶斯优化。
* **标签页 5 — 总结报告与导出（步骤 4）：**  
  回顾完整的实验溯源记录，横向对比各测试配方的性能表现，并将结构化总结报告导出为 <strong>Word（<code>.docx</code>）</strong>、<strong>Excel（<code>.xlsx</code>）</strong>、<strong>纯文本（<code>.txt</code>）</strong> 或 **交互式 HTML** 格式，方便用于组会汇报与论文撰写。

*(注：整个平台支持<strong>英语（English）</strong>、<strong>法语（Français）</strong>与<strong>简体中文</strong><strong>全量三语本地化</strong>——由 **1,306 项经过一致性校验的翻译键**驱动，全面覆盖所有 UI 标签页、交互式 Plotly 图表、BO 实验记录表、多电解液兼容性与 Delaney ESOL 卡片、悬浮提示、`alt` 无障碍文本以及后端分析说明。)*

---

## 🔬 愿景：迈向水系锌离子电池自主实验室

开发性能更优的水系锌离子电池电解液——以抑制析氢副反应（HER）、防止锌枝晶刺穿短路并避免电极表面钝化——传统上往往需要数月繁琐重复的手工实验。

本项目旨在为加速材料发现的<strong>自驱动实验室（Self-Driving Laboratory, SDL）</strong>搭建一套实用的软件基础。在完全自主化的实验室中，整个科研流程能够以连续闭环的方式持续运转：

```mermaid
flowchart TD
    A["<b>1. 自动化文献调研</b><br>构建添加剂与作用机制的结构化知识库"] --> B
    B["<b>2. 数据驱动实验规划（DoE）</b><br>确定浓度探索区间并计算精确移液体积"] --> C
    C["<b>3. 自动化实验执行与电化学测试</b><br>联动自动移液工作站（Opentrons OT-2）与电池测试仪"] --> D
    D["<b>4. 自动化数据分析与多目标优化</b><br>提取循环指标并将新认知反馈至步骤 2"]

    %% 反馈闭环回到步骤 2
    D --"新认知反馈"--> B
```

<strong>演示模式（标签页 1）</strong>直观展示了上述完整闭环工作流如何端到端自动运行；而 **标签页 2、3、4、5** 则经过模块化设计，让一线实验科研人员当下就能将各个步骤独立融入日常研究工作中。

---

## 💡 为什么选择本平台？（如何提速科研，以及结果为何可靠）

### 如何为您节省实验室时间
* **减少翻找文献的耗时：** 无需逐行将文献表格手动抄录到 Excel 中，即可快速从论文 PDF 提取准确的添加剂浓度、基础电解液、电流密度与循环寿命。
* **告别繁琐的手工稀释计算：** 自动将目标摩尔浓度（**M** 与 **mM**）换算为适用于 24 位样品瓶架或 96 孔微孔板的精确微升（**µL**）移液表，并自动预警低于 **5 µL**（移液精度易明显下降）的加液步骤。
* **秒级处理单份与批量测试仪数据：** 直接读取主流测试仪原生文件，自动按电极面积换算电流密度与面容量，支持多颗电池曲线叠加对比，并在几秒内导出论文发表级别的交互式图表与多工作表批量汇总报告，省去数小时重复的数据整理工作。

### 为什么可以信赖分析结果（科学可靠性保障）
一线实验科研人员完全有理由要求软件工具扎根于真实的化学与电化学原理，而非凭空猜测：

1. **业界公认的化学信息学标准工具（RDKit 与 PubChem）—— 拒绝凭空估算化学性质：**  
   本平台不依赖 AI 聊天机器人去猜测分子性质，而是调用 **RDKit**（化学与药物研发领域公认的开源标准工具包）与 **NCBI PubChem** 校验分子结构、计算分子量与极性，并通过 Morgan 分子指纹评估结构相似度。水溶性上限采用经同行评审的 **Delaney ESOL 方程**计算，避免推荐会在水中析出沉淀的浓度。<em>（适用域说明：由于 Delaney ESOL 线性回归模型仅针对<strong>中性、非离子有机分子</strong>进行参数拟合，本平台严格将其限定在该化学域内使用；对于柠檬酸钠、CTAB 等解离型离子盐、两性离子以及无机物/金属配合物，平台会如实标注为 <strong>N/A</strong>，绝不盲目外推。）</em>
2. **有据可查的文献信息提取（受 PaperQA2 与 LeMat-Synth 启发）：**  
   每当平台从论文中提取添加剂浓度或循环性能指标时，都会强制同步摘录原文中的<strong>精确原句</strong>，并将浓度单位统一标准化（**mM**、**M**、**wt%**、**vol%**）。您随时可以在结果表格中直接核对原始表述。
3. **内置水系锌离子电池化学规则：**  
   实验规划模块会根据所选锌盐体系（**ZnSO₄**、**Zn(OTf)₂**、**Zn(ClO₄)₂**、**Zn(TFSI)₂**、**ZnCl₂** 或 **Zn(CH₃COO)₂**）自动调整添加剂探索窗口，将最高浓度控制在理论水溶性上限的 **80%** 以内，并在移取 **ZnCl₂** 或 **Zn(TFSI)₂** 等高黏度电解液时自动将 Opentrons OT-2 的吸排液速度降低 **50%**。
4. **经验证的电池数学算法与强化失效诊断（基于 cellpy 与 NREL 的 ampworks）：**  
   测试仪原始文件解码及微分容量/微分电压分析（**dQ/dV** 与 **dV/dQ**）均建立在成熟的开源电池分析库（**cellpy** 与美国国家可再生能源实验室 NREL 的 **ampworks**）之上。针对各类恒流循环体系，分析引擎系统性地消除了会误导贝叶斯优化的测试伪影：
   * **对称电池（`Zn||Zn`）与自适应静置剔除：** 自动识别硬枝晶短路（<strong>&lt; 5 mV</strong>）、<strong>软短路 / 电压骤降异常</strong>、<strong>平坦波形电阻性短路</strong>（融合局部基线与活化后冻结基线的双基线机制及自归一化波形平坦度评分，同时保留独立的 <strong>≥ 60%</strong> 电压骤降判定，并避免正常 SEI 活化阶段的误报）以及<strong>副产物钝化极化骤升</strong>（<strong>≥ 1.0 V</strong>，可抵御单点切换尖峰、直流偏置漂移与低倍率误触发）。通过自适应开路静置检测剔除首尾静置段，使 **t = 0** 精确对齐持续通电时刻并独立统计<strong>健康有效循环寿命</strong>。
   * **非对称电池（`Zn||Cu` / `Zn||Ti`）与全电池（`Zn||正极`）鲁棒性强化：** 防范死短路虚高 BO 评分、屏蔽末尾残缺半周、拦截库仑效率与单位异常（<strong>CE &lt; 50%</strong> 或 <strong>&gt; 105%</strong>）、检测容量骤降与容量保持率跌破 80%（寿命终止）失效，并确保不可行测试不会虚增优化得分。
   * **未失效电池的时长处理（有效循环 `≥ 24 h` 起生效）：** 对于在发生失效前正常停止测试的健康对称电池，优化器会将其视为*至少*已稳定运行了该测试时长，而不会按停机时刻判定为失效。该机制会在有效循环达到 **`≥ 24 h`** 后自动启用，以免短暂的预测试被过度高估。
5. **经 642 项自动化测试用例严格校验：**  
   平台中的每一项核心计算与交互流程——涵盖 RDKit/ESOL 描述符、1,306 项 EN/FR/ZH 三语一致性校验、配液稀释计算、多文件对比叠加与批量导出、双基线电阻性短路诊断、库仑/能量效率积分及 BO 评分与未失效电池时长处理——均已通过 **642 项 `pytest` 自动化测试**（`tests/`），并在 **Python 3.12**、**Streamlit 1.68** 与 **`google-genai` 3.12** 环境下完成验证。

---

## 🎛️ 侧边栏与实验控制项简明指南

无论您是刚接触电池实验的研究生，还是首次使用本平台的科研人员，以下用通俗语言逐一说明左侧 <strong>MAP 控制中心（MAP Control Center）</strong> 各项参数的作用：

### 1. 运行模式（Operating Mode）
* **演示模式（预载文献数据 / Demo Mode）：** 展开全部 **5 个标签页**，并预载基准水系锌离子电池文献数据、精选添加剂及多轮循环实验的模拟数据。此模式下侧边栏所有实验参数均已解锁，您可以自由调整目标锌盐、添加剂或优化策略，在标签页 1 点击 <strong>🚀 运行自动化实验</strong>，完整体验闭环自驱动实验室的模拟运行过程，并在标签页 5 导出完整实验报告。
* **自定义实验模式（Custom Experiment Mode）：** 将界面切换为精简的 **3 标签页实测科研工作区**（*文献检索与添加剂发现*、*电解液配方与实验规划*、*电池循环与失效分析*），并在录入贝叶斯优化观测记录后自动解锁第 4 个标签页 <strong>BO 实验档案与导出</strong>。所有预载演示数据将被隐藏，方便您零干扰地从空白界面开始，处理自己检索的论文、上传 PDF、自定义 SMILES 分子以及实测电池循环数据。

### 2. 知识迁移与配方设置（Knowledge Transfer & Formulation Setup）
在电池研究中，某款添加剂往往最初是在标准电解液（如 **2 M ZnSO₄**）中报道的，但您可能希望将其迁移到另一种锌盐体系中验证。直接照搬原浓度通常效果不佳，因为不同锌盐会显著改变水分子的溶剂化结构与锌离子的配位行为。
* **待优化的目标电解液（Target Electrolyte to Optimize）：** 选择您准备在实验室配制的水系锌盐：
  * **ZnSO₄**（*硫酸锌，默认 2.0 M，范围 1.0–3.0 M*）— 最常用、低成本的基准锌盐；易发生碱式硫酸锌副产物钝化。
  * **Zn(OTf)₂**（*三氟甲磺酸锌，默认 1.0 M，范围 0.5–2.5 M*）— 具有大体积含氟阴离子，有助于构筑富含 **ZnF₂** 的保护性界面层，有机添加剂用量通常比 **ZnSO₄** 低约 30%。
  * **Zn(ClO₄)₂**（*高氯酸锌，默认 2.0 M，范围 1.0–3.5 M*）— 弱配位阴离子体系，有助于加速 **Zn²⁺** 去溶剂化，兼具优异的高倍率与低温性能。
  * **Zn(TFSI)₂**（*双三氟甲磺酰亚胺锌 / 盐包水电解液 WiSE，默认 4.0 M，范围 2.0–7.5 M*）— 高浓含氟电解液，体系中绝大部分水分子已被盐离子束缚，通常仅需较低浓度的添加剂。
  * **ZnCl₂**（*氯化锌，默认 5.0 M，范围 2.0–10.0 M*）— 高浓度、高黏度氯化物电解液，能够压缩双电层，通常需要更高浓度的添加剂。
  * **Zn(CH₃COO)₂**（*乙酸锌，默认 1.0 M，范围 0.5–2.5 M*）— 温和的 pH 缓冲型电解液（**pH ≈ 5–6**），可自然抑制析氢副反应。
* **待测试的文献添加剂（Additive to Test）：** 在演示模式下，从内置精选添加剂库（如 *海藻糖 Trehalose*、*TEABr*、*D-山梨醇 D-Sorbitol*、*硫脲 Thiourea* 或 *葡萄糖 Glucose*）中任选一款基准添加剂进行优化。
* **文献报道浓度（mM）与基础电解液（Reported Additive Conc & Baseline Electrolyte）：** 填入源论文报道的最佳浓度（如 **15.0 mM**）及其原始盐体系（如 **2 M ZnSO₄**）。  
  * **为什么浓度换算缩放 + 80% Delaney ESOL 上限至关重要：** 首先，平台会根据文献基础盐与目标锌盐之间的化学差异，对报道浓度进行合理缩放。其次，针对<strong>中性、非离子有机分子</strong>，平台利用 **RDKit 的 Delaney ESOL 方程**计算理论水溶性，并严格执行 **80% 溶解度安全上限**（对于超出 Delaney ESOL 适用域的离子盐、两性离子或无机配合物，理论 ESOL 饱和度将显示为 **N/A**，探索区间依据经验盐体系缩放边界确定）。由于高浓度锌盐会占用大量水分子导致“自由水”减少，将浓度控制在 80% 饱和度以下，可有效避免添加剂在电池循环过程中析出或结晶。

### 3. 自动优化与主动学习（Automated Optimization & Active Learning）
* **优化轮次（Optimization Rounds，1 至 4 轮）：**
  * **1 轮（单轮初筛）：** 在安全浓度窗口内一次性生成首批电解液配方用于初步筛选。
  * **2 至 4 轮（闭环主动学习）：** 启动迭代式闭环自驱动优化流程。**第 1 轮**先对初始配方空间进行普查；随后的 **第 2、3、4 轮** 会结合各电池的实际循环寿命与电压损失（过电位），自动推荐更具针对性的下一轮配方，逐步逼近并锁定最佳方案。
* **实验设计方法（DoE）— 第 1 轮如何选取配方：**
  * **拉丁超立方抽样（LHS — 均匀覆盖）：** 将添加剂浓度（**mM**）与锌盐浓度（**M**）的安全区间划分为均匀的棋盘式网格，并确保任意两个样品瓶不共行也不共列。**适用场景：** 首次探索某款新添加剂或新锌盐体系，希望用任意数量的样品瓶（**3–12 个**）全面且均匀地覆盖整个浓度空间时最为合适。
  * **中心复合设计（CCD — 响应面法）：** 围绕缩放后的文献推荐配方构建结构化几何点阵——包含范围 **4 个顶点**（析因点）、坐标轴上的 **4 个极值点**（星点/轴向点）以及正中央的<strong>重复中心点</strong>。**适用场景：** 已有较可靠的文献浓度参考，希望刻画非线性构效关系（例如添加剂过少难以抑制枝晶、过多又会推高黏度与极化过电位）以精准定位性能峰值时最为合适。
* **初始配方数（第 1 批，3–12 个） vs. 每轮后续配方数（1–6 个）：**
  * **初始配方数（3–12 个）：** 第 1 轮需要配制并测试的电解液样品瓶数量，用于建立初始性能分布图谱。
  * **每轮后续配方数（1–6 个）：** <em>（优化轮次 ≥ 2 时解锁）</em> 根据上一轮循环数据学到的规律，在每一轮迭代中由算法引导新配制的电解液样品瓶数量。
* **目标优化指标（自定义实验模式）：** 选择湿实验贝叶斯优化引擎所对应的电化学测试技术与双优化目标配置：
  * **Zn||Zn 对称电池**（*最大化有效寿命 & 最小化过电位*）
  * **Zn||Cu 非对称电池**（*最大化 −log₁₀(1−CE) & 最小化成核过电位*）
  * **全电池**（*最大化容量保持率 & 最大化能量效率*）
  * **EIS 阻抗预筛**（*最小化 log₁₀(R<sub>ct</sub>·A) & 最小化 log₁₀(R<sub>s</sub>·A) — 使用经 ZView / RelaxIS 外部拟合后录入标签页 3 BO 工作台的 R<sub>ct</sub> 与 R<sub>s</sub> 数值*）
  * **LSV 电化学窗口**（*最大化稳定窗口 ESW & 最小化 log₁₀(j<sub>corr</sub>)*）
* **主动学习优化策略（Active Learning Optimization Focus）：** <em>（优化轮次 ≥ 2 时解锁）</em> 决定算法在获知第 1 轮表现最佳的样品瓶后，如何规划后续配方：
  * **最快提升（围绕最优配方外探 / Fastest Improvement）：** 沿当前表现最佳的配方方向迈出更大幅度的探索步长，快速试探更高或更低浓度能否带来进一步的性能跃升。
  * **精细调优（加密高表现区域 / Refinement）：** 在当前最优配方附近以较小的浓度步长密集采样，精准锁定最佳配比区间。
  * **均衡策略（兼顾探索与收敛 / Balanced）：** 在填补中间未测空白区域与沿当前最优方向适度外探之间合理分配样品瓶。

### 4. 硬件与移液配置（Hardware & Liquid Handling）
* **自动移液载架（24 位样品瓶架 vs. 96 孔微孔板）：**
  * **24 位样品瓶架（4 行 A–D × 6 列 1–6）：** 适配标准玻璃样品瓶（闪烁瓶），适合配制较大体积的电解液（**1,000–5,000 µL**），用于扣式电池或软包电池组装。
  * **96 孔微孔板（8 行 A–H × 12 列 1–12）：** 高通量微孔板布局，适合快速、微量配方筛选（每孔 **100–300 µL**）。
* **单瓶目标电解液体积（µL，50 至 10,000 µL）：** 每个样品瓶或微孔最终需配制的电解液总液量（24 位瓶架默认 **2,000 µL**，96 孔板默认 **200 µL**）。平台会自动计算锌盐母液、添加剂母液与去离子水的精确移液体积（**µL**），确保每份配方的最终体积严格等于目标值。

---

## 💻 在本地电脑上运行本应用

如果您希望直接在本地电脑上运行本平台，而非使用在线网页版：

### 步骤 1：安装 Python
请确认电脑已从 [python.org](https://www.python.org/downloads/) 安装 **Python 3.12**（测试基准版本；兼容 **Python 3.11+**）。<em>（在 Windows 安装过程中，请务必勾选 <strong>“Add Python to PATH”</strong>。）</em> 核心依赖已在 **Streamlit 1.68**、**`google-genai` 3.12** 与 **RDKit** 环境下完成验证。

### 步骤 2：下载本代码仓库
点击本 GitHub 页面顶部的绿色 <strong>“Code”</strong> 按钮并选择 <strong>“Download ZIP”</strong>（下载后解压到本地文件夹），或通过 Git 克隆：
```bash
git clone https://github.com/MarkJYCui/zinc-ion-battery-map.git
cd zinc-ion-battery-map
```

### 步骤 3：安装依赖包并启动
* **Windows 用户（最简方式 — 一键启动）：**  
  直接双击 **`run_app.bat`**（或右键点击 **`run_app.ps1`**，选择“使用 PowerShell 运行”）。若电脑已配置好 Python 环境，应用将直接在浏览器中启动。
* **手动配置（Windows、Mac 或 Linux 终端 / 命令提示符）：**  
  在项目根目录下打开终端并依次执行以下命令：
  ```bash
  # 1. 创建独立的虚拟环境
  python -m venv .venv

  # 2. 激活虚拟环境
  # Windows 系统：
  .venv\Scripts\activate
  # Mac / Linux 系统：
  source .venv/bin/activate

  # 3. 安装所需的科学计算依赖包
  pip install -r requirements.txt

  # 4. 启动应用
  streamlit run app.py
  ```
  启动后，应用将自动在浏览器中打开，默认访问地址为 `http://localhost:8501`。

### 可选：命令行循环数据分析工具（CLI）
您也可以在终端直接分析原始电池测试仪文件（输出结构化 JSON 报告与独立的交互式 Plotly HTML 看板）：
```bash
python -m analysis.analyzer_cli --file path/to/cycler_data.mpt --technique auto
```
* **支持的 `--technique` 选项：** `auto`（默认）、`galvanostatic_symmetric`、`galvanostatic_asymmetric`、`galvanostatic_full_cell`、`cv` 与 `lsv`。
* **可选的失效阈值与极性参数：** `--polarization-cutoff-v`（对称电池钝化极化截止电压，单位 V，默认 `1.0`）、`--short-circuit-threshold-mv`（对称/非对称电池硬短路判定阈值，单位 mV，默认 `5.0`）以及 `--plating-polarity`（电沉积极性，可选 `-1` 或 `1`）。

<a id="gemini-api-key"></a>

### 🔑 1 分钟免费获取 Google Gemini API 密钥（步骤 1 强烈推荐）
> [!IMPORTANT]
> **哪些功能 100% 离线可用，哪些功能需要 API 密钥：**  
> 标签页 1 的闭环优化模拟（<strong>🚀 运行自动化实验</strong>）、RDKit 溶解度与分子相似度计算、DoE 配方规划、Opentrons OT-2 移液方案以及步骤 3 的全部电池测试仪数据分析与报告导出均 **100% 离线运行**，无需任何 API 密钥。  
> 但对于<strong>步骤 1 的文献检索与 PDF 提取，强烈建议配置一个免费的 Google Gemini API 密钥</strong>。若未配置 API 密钥，步骤 1 将回退至基于正则表达式的基础离线规则提取，难以从各类格式的科研论文中稳定获取基础电解液、最佳浓度或作用机制。

任何人都可以在 **1 分钟内**免费获取 Gemini API 密钥（无需绑定信用卡）：
1. **生成免费密钥：** 访问 **[Google AI Studio (https://aistudio.google.com/app/apikey)](https://aistudio.google.com/app/apikey)**，使用任意 Google 账号登录并点击 <strong>“Create API key”</strong>。
2. **在步骤 1 打开密钥配置弹窗：** 在应用中进入 **步骤 1：文献检索与添加剂发现**，点击搜索栏旁的 <strong>🔑 配置 Gemini API 密钥</strong>（<strong>🔑 Gemini API Key</strong>）按钮。
3. **粘贴并保存：** 粘贴您的密钥（`AIzaSy...`），从 **5 个内置模型预设 + 自定义模型 ID** 中选择所需模型，然后点击 <strong>保存密钥</strong>：
   * **`gemini-3.5-flash-lite`** *（默认 — 免费/付费高吞吐文献提取首选）*
   * **`gemini-3.1-flash-lite`** *（额外免费配额与自动交叉备用）*
   * **`gemini-helium`** *（快速通用主力模型，适合更丰富的化学与机理信息解析）*
   * **`gemini-4-neon`** *（前沿快速推理 — 付费 / Tier 1+ API 密钥）*
   * **`gemini-4-carbon`** *（旗舰深度推理 — 付费 / Tier 1+ API 密钥）*
   * **自定义模型 ID** *（例如 `gemini-4-hydrogen`、`gemma-4-31b-it`）*

   由于平台采用<strong>每次 API 请求批量处理 5 篇论文</strong>的策略（控速 ≤ 15 次请求/分钟 ≈ 75 篇论文/分钟），可高效节约配额；免费层或付费层的实时 RPM/RPD 速率上限请以 Google AI Studio 显示为准。

<em>（本地部署可选项：您也可以将 <code>.env.example</code> 复制为 <code>.env</code>，并在其中设置 <code>GEMINI_API_KEY=your_api_key_here</code>，即可在本地电脑上永久保存密钥。）</em>

---

## 🙏 致谢与开源项目声明

科学与工程的进步离不开彼此的积累与开源协作。源于作者在锌空气电池与锌离子电池领域的实验研究背景，本平台的构建得益于一线电化学研究经验、现代 AI 辅助开发工具与开源科学社区慷慨贡献的有机结合。

本平台特别借鉴并改编了以下五个开源科学项目的代码与方法论，其原始许可证文本均完整保留在 [`third_party_licenses/`](third_party_licenses/) 目录及相应源文件中：

* **[ampworks](https://github.com/NREL/ampworks)** <em>（美国国家可再生能源实验室 NREL，BSD-3-Clause 许可证）</em> — 增量容量分析（**dQ/dV**）与微分电压分析（**dV/dQ**）算法（`analysis/processing/math_engine.py`；许可证见 [`third_party_licenses/ampworks_LICENSE.txt`](third_party_licenses/ampworks_LICENSE.txt)）。
* **[cellpy](https://github.com/jepegit/cellpy)** <em>（jepegit 与 cellpy 开发者，MIT 许可证）</em> — BioLogic `.mpr` 二进制文件解码及电化学循环拆分/汇总提取（`analysis/parsers/` 与 `analysis/processing/math_engine.py`；许可证见 [`third_party_licenses/cellpy_LICENSE.txt`](third_party_licenses/cellpy_LICENSE.txt)）。
* **[ChemCrow](https://github.com/ur-whitelab/chemcrow-public)** <em>（White Lab，MIT 许可证）</em> — 基于 RDKit 的 Morgan/Tanimoto 分子相似度筛选与 PubChem 化学结构解析（`discovery/similarity.py` 与 `discovery/pubchem_client.py`；许可证见 [`third_party_licenses/ChemCrow-LICENSE.txt`](third_party_licenses/ChemCrow-LICENSE.txt)）。
* **[LeMat-Synth](https://github.com/LeMaterial/lematerial-llm-synthesis)** <em>（LeMaterial 团队，Apache 2.0 许可证）</em> — 面向多篇论文的结构化合成条件提取与校验规范（`discovery/domain_config.py` 与 `discovery/extractor.py`；许可证见 [`third_party_licenses/LeMat-Synth-LICENSE.txt`](third_party_licenses/LeMat-Synth-LICENSE.txt)）。
* **[PaperQA2](https://github.com/Future-House/paper-qa)** <em>（FutureHouse，Apache 2.0 许可证）</em> — 科技文献文本清洗、分块、相关性评分及基于原文溯源的信息提取范式（`discovery/extractor.py`；许可证见 [`third_party_licenses/PaperQA2-LICENSE.txt`](third_party_licenses/PaperQA2-LICENSE.txt)）。

---

## 📄 开源许可证

本项目基于 <strong>MIT 许可证（MIT License）</strong> 发布。本仓库中改编的第三方开源组件仍受 [`third_party_licenses/`](third_party_licenses/) 中各自原始许可证的约束。