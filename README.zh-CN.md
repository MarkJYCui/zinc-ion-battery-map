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

一款专为<strong>水系锌离子电池（ZIB）</strong>科研人员打造的交互式研究平台，集成了文献电解液添加剂筛选、配方实验设计（DoE）、自动移液加液方案生成以及电池测试仪原始数据分析等全流程功能。

🌐 **在线体验（无需安装）：**  
👉 [在 Streamlit Community Cloud 上启动应用](https://zinc-ion-battery-map-bvpghpfevrln9egmrecfgr.streamlit.app/)

---

## 🚀 快速指南：五大功能标签页一览

无需任何编程基础即可使用本平台。所有功能均集成在一个包含五个标签页的交互式网页界面中：

* **标签页 1 — 自动化实验运行（演示模式 / Demo Mode）：**  
  点击 <strong>🚀 运行自主优化实验（Run Autonomous Optimization Experiment）</strong>，即可一键完整观看从头到尾的自动化科研工作流演示。平台会自动迁移文献中的添加剂参数、校验水溶性上限、设计多轮实验矩阵、计算机器人移液体积、分析电池循环数据并锁定最佳电解液配方——全程 **100% 离线运行**，无需上传个人文件或配置 API 密钥。
* **标签页 2 — 文献检索与添加剂发现（步骤 1）：**  
  检索同行评审学术论文（通过 Semantic Scholar 与 OpenAlex）或上传 PDF 文献，自动提取已测试的电解液添加剂、最佳浓度、基础锌盐及保护机制。随后，平台会基于 RDKit 筛选化学结构相似的候选分子，并计算其理论水溶性上限，帮助您提前确认哪些候选分子在实验室中真正可溶。  
  > 💡 **步骤 1 强烈推荐 — 使用免费的 Google Gemini API 密钥：** 虽然标签页 1 的闭环优化模拟、RDKit 溶解度/相似度计算、DoE 配方规划、OT-2 移液方案以及步骤 3 的循环数据分析均可 **100% 离线运行**，但<strong>强烈建议为步骤 1 的文献检索与 PDF 提取配置免费的 Google Gemini API 密钥</strong>。离线正则表达式规则仅作为基础兜底方案，无法从任意格式的科研论文中可靠提取基础电解液、最佳浓度和作用机制。只需免费获取一个 Gemini API 密钥（[在 Google AI Studio 1 分钟内免费申请](https://aistudio.google.com/app/apikey)），平台即可通过 **gemini-3.5-flash-lite** / **gemini-3.1-flash-lite** 采用每次 5 篇论文的批处理模式，<strong>每天免费精准解析多达 2,500 篇论文</strong>（详见下方的 [1 分钟快速配置指南](#gemini-api-key)）。
* **标签页 3 — 电解液配方与移液计划（步骤 2）：**  
  选择目标锌盐（如 **ZnSO₄**、**Zn(OTf)₂** 或 **ZnCl₂**），生成平衡的实验设计矩阵（DoE）以系统考察添加剂浓度与锌盐摩尔浓度的组合。平台会自动计算每个样品瓶所需的母液与去离子水精确移液体积（**µL**），并支持导出可直接用于 **Opentrons OT-2** 移液工作站的执行方案。
* **标签页 4 — 电池循环数据分析（步骤 3）：**  
  直接上传来自 **BioLogic**（`.mpr`、`.mpt`）、<strong>新威（Neware）</strong>、<strong>蓝电（Landt）</strong>、**Arbin** 或 **Excel/CSV** 的原始测试数据，全面支持五种常见电池电化学测试：
  * 恒流 **Zn//Zn** 对称电池循环测试
  * 恒流 **Zn//Cu** 或 **Zn//Ti** 非对称半电池测试（库仑效率与成核过电位）
  * 恒流全电池测试（容量保持率与能量效率）
  * 循环伏安法（CV）与线性扫描伏安法（LSV）
  * 电化学阻抗谱（EIS）
* **标签页 5 — 总结报告与导出（步骤 4）：**  
  查看完整的实验审计记录，横向对比各测试配方的性能表现，并将结构化总结报告导出为 <strong>Word（<code>.docx</code>）</strong>、<strong>Excel（<code>.xlsx</code>）</strong>、<strong>纯文本（<code>.txt</code>）</strong> 或 **交互式 HTML** 格式，便于组会汇报与论文撰写。

*(注：应用界面侧边栏同样支持在<strong>英语（English）</strong>、<strong>法语（Français）</strong>与<strong>简体中文</strong>之间随时切换。)*

---

## 🔬 愿景：迈向水系锌离子电池自主实验室

为水系锌离子电池开发更优的电解液——以抑制析氢反应（HER）、防止锌枝晶短路并避免表面钝化——传统上往往需要数月重复繁琐的手工实验。

本项目旨在为加速材料发现的<strong>自主自动驾驶实验室（Self-Driving Laboratory, SDL）</strong>构建一套实用的软件基础。在完全自主化的实验室中，整个科研周期可以以连续闭环的方式运转：

```mermaid
flowchart TD
    A["<b>1. 自动化文献综述</b><br>构建添加剂与作用机制的结构化知识库"] --> B
    B["<b>2. 数据驱动实验规划（DoE）</b><br>确定浓度探索区间并计算精确移液体积"] --> C
    C["<b>3. 机器人自动执行与电化学测试</b><br>驱动移液工作站（Opentrons OT-2）与电池测试仪"] --> D
    D["<b>4. 自动化数据分析与多目标优化</b><br>提取循环指标并将新知识反馈至步骤 2"]

    %% 反馈闭环回到步骤 2
    D --"新知识反馈"--> B
```

<strong>演示模式（标签页 1）</strong>完整展示了上述闭环工作流如何端到端自动运行；而 **标签页 2、3、4、5** 则经过模块化设计，让湿实验室研究人员今天就可以将每个步骤独立应用到日常科研工作中。

---

## 💡 为什么选择本平台？（如何加速科研以及结果为何可靠）

### 如何为您节省实验室时间
* **减少翻阅文献的时间：** 无需手动将表格逐项抄录到电子表格中，即可快速从文献 PDF 中提取准确的添加剂浓度、基础电解液、电流密度与循环寿命。
* **告别繁琐的手工稀释计算：** 自动将目标摩尔浓度（**M** 和 **mM**）换算为适用于 24 孔样品瓶架或 96 孔微孔板的精确微升（**µL**）移液表，并自动标记低于 **5 µL**（移液精度易下降）的加液步骤。
* **秒级处理电池测试仪数据：** 直接解析主流测试仪原生文件，自动按电极面积归一化电流密度与面容量，并在几秒内生成可用于发表的交互式图表，省去数小时重复的表格整理工作。

### 为什么可以信赖分析结果（科学可靠性保障）
湿实验室研究人员完全有理由确认一款软件工具是建立在真实化学与电化学原理之上，而非凭空猜测：

1. **行业黄金标准化学信息学工具（RDKit 与 PubChem）—— 杜绝“猜测式”化学性质：**  
   本平台不依赖聊天机器人去猜测分子性质，而是调用 **RDKit**（化工与制药研究领域公认的开源黄金标准工具包）与 **NCBI PubChem** 验证分子结构、计算分子量与极性，并通过 Morgan 分子指纹评估结构相似度。水溶性上限采用经过同行评审的 **Delaney ESOL 方程**计算，避免推荐会在水中析出沉淀的浓度。<em>（关于适用域的说明：由于 Delaney ESOL 线性回归模型仅针对<strong>中性、非离子有机分子</strong>进行参数化，因此本平台严格将其限定在该化学域内使用；对于柠檬酸钠、CTAB 等解离型离子盐、两性离子物种以及无机/金属配合物，平台会显示为 <strong>N/A</strong>，绝不盲目外推。）</em>
2. **有据可查的文献信息提取（受 PaperQA2 与 LeMat-Synth 启发）：**  
   每当平台从论文中提取添加剂浓度或循环性能指标时，都会强制同步提取原文中的<strong>逐字原句引文</strong>，并统一标准化浓度单位（**mM**、**M**、**wt%**、**vol%**）。您随时可以在表格中直接核对原始语句。
3. **内置水系锌离子电池化学规则：**  
   实验规划模块会根据所选锌盐体系（**ZnSO₄**、**Zn(OTf)₂**、**Zn(ClO₄)₂**、**Zn(TFSI)₂**、**ZnCl₂** 或 **Zn(CH₃COO)₂**）自动调整添加剂探索区间，将最高浓度限制在理论水溶性上限的 **80%** 以内，并在移取 **ZnCl₂** 或 **Zn(TFSI)₂** 等高黏度电解液时自动将 Opentrons OT-2 的吸排液速度降低 **50%**。
4. **经验证的电池数学算法与真实失效检测（基于 cellpy 与 NREL 的 ampworks）：**  
   测试仪文件解码及微分容量分析（**dQ/dV** 与 **dV/dQ**）均建立在成熟的开源电池分析库（**cellpy** 与美国国家可再生能源实验室 NREL 的 **ampworks**）之上。此外，平台还解决了 **Zn//Zn** 对称电池测试中的一个常见痛点：当电池因枝晶刺穿发生短路（极化电压骤降至接近 **0 mV**）时，测试仪往往仍会继续记录数百小时，导致汇报的循环寿命被严重虚高。本平台能够自动识别<strong>枝晶短路</strong>（<strong>&lt; 5 mV</strong>）与<strong>副产物钝化电压飙升</strong>（<strong>≥ 1.0 V</strong>），自动裁剪初始开路静置阶段以使 **t = 0** 精确对齐实际通电时刻，并将<strong>健康有效循环指标</strong>与总测试时长分开报告。
5. **通过 291+ 项自动化质量测试验证：**  
   平台中的每一项计算——从单位换算、移液稀释到库仑效率、能量效率积分及失效检测——均通过自动化测试套件（`tests/`）严格验证，确保输出结果一致且可复现。

---

## 🎛️ 侧边栏与实验控制项通俗指南

无论您是初入电池实验室的研究生，还是首次探索本平台的科研人员，以下用通俗语言为您逐一介绍左侧 <strong>MAP 控制中心（MAP Control Center）</strong> 中各项控制参数的作用：

### 1. 运行模式（Operating Mode）
* **演示模式（预载文献数据 / Demo Mode）：** 展开全部 **5 个标签页**，并预载基准水系锌离子电池文献数据、精选添加剂及模拟的多轮循环实验流程。该模式下所有侧边栏实验参数均处于解锁状态，您可以自由调整目标锌盐、添加剂或优化设置，并在标签页 1 点击 <strong>🚀 运行自主优化实验</strong>，直观体验完整的闭环自动驾驶实验室模拟，随后在标签页 5 导出完整实验报告。
* **自定义实验模式（Custom Experiment Mode）：** 将界面切换为精简的 **3 标签页湿实验工作空间**（*步骤 1：文献检索与添加剂发现*、*步骤 2：电解液配方与实验规划*、*步骤 3：电池循环与失效分析*）。所有预载演示数据将被隐藏，方便您从零开始处理自己的检索论文、上传 PDF、自定义 SMILES 分子以及原始电池循环文件。

### 2. 知识迁移与配方设置（Knowledge Transfer & Formulation Setup）
在电池研究中，某款添加剂往往最初是在标准电解液（如 **2 M ZnSO₄**）中发现的，但您可能希望将其迁移至另一种锌盐体系中进行测试。直接照搬原浓度通常效果不佳，因为不同锌盐会显著改变水分子的溶剂化结构与锌离子行为。
* **待优化的目标电解液（Target Electrolyte to Optimize）：** 选择您计划在实验室配制的水系锌盐：
  * **ZnSO₄**（*硫酸锌，默认 2.0 M，范围 1.0–3.0 M*）— 最常用、低成本的基准盐；易产生碱式硫酸锌副产物钝化。
  * **Zn(OTf)₂**（*三氟甲磺酸锌，默认 1.0 M，范围 0.5–2.5 M*）— 具有大体积含氟阴离子，有助于构筑富含 **ZnF₂** 的保护性界面层，有机添加剂用量通常比 **ZnSO₄** 低约 30%。
  * **Zn(ClO₄)₂**（*高氯酸锌，默认 2.0 M，范围 1.0–3.5 M*）— 弱配位阴离子体系，有利于 **Zn²⁺** 快速去溶剂化，具备优异的高倍率与低温性能。
  * **Zn(TFSI)₂**（*盐包水电解液 / WiSE，默认 4.0 M，范围 2.0–7.5 M*）— 高浓含氟电解液，大部分水分子已被盐离子束缚，通常只需较低浓度的添加剂。
  * **ZnCl₂**（*氯化锌，默认 5.0 M，范围 2.0–10.0 M*）— 高浓度、高黏度氯化物电解液，可压缩双电层，通常需要更高的添加剂浓度。
  * **Zn(CH₃COO)₂**（*乙酸锌，默认 1.0 M，范围 0.5–2.5 M*）— 温和 pH 缓冲型电解液（**pH ≈ 5–6**），可自然抑制析氢副反应。
* **待测试的文献添加剂（Additive to Test）：** 在演示模式中从精选添加剂池（如 *海藻糖 Trehalose*、*TEABr*、*D-山梨醇 D-Sorbitol*、*硫脲 Thiourea* 或 *葡萄糖 Glucose*）选择一款基准添加剂进行优化。
* **文献报道浓度（mM）与基础电解液（Reported Additive Conc & Baseline Electrolyte）：** 输入源论文中报道的最佳浓度（如 **15.0 mM**）及原始盐体系（如 **2 M ZnSO₄**）。  
  * **为什么浓度缩放 + 80% Delaney ESOL 上限至关重要：** 首先，平台会根据文献基础盐与您目标锌盐之间的化学差异对报道浓度进行合理缩放。其次，针对<strong>中性、非离子有机分子</strong>，平台使用 **RDKit 的 Delaney ESOL 方程**计算理论水溶性，并强制执行 **80% 溶解度安全上限**（对于超出 Delaney ESOL 适用域的离子盐、两性离子或无机配合物，理论 ESOL 饱和度将显示为 **N/A**，探索区间依据经验盐体系缩放边界确定）。由于高浓度锌盐会占用大量水分子导致“自由水”减少，将浓度控制在 80% 饱和度以下可有效防止添加剂在电池循环过程中析出或结晶。

### 3. 自动优化与主动学习（Automated Optimization & Active Learning）
* **优化轮次（Optimization Rounds，1 至 4 轮）：**
  * **1 轮（单轮初筛）：** 在安全浓度窗口内生成单批初始电解液配方用于初步筛选。
  * **2 至 4 轮（闭环主动学习）：** 启动迭代式自驱动循环。**第 1 轮**先探索一组初始配方；随后的 **第 2、3、4 轮** 会分析各电池的实际循环寿命与电压极化（过电位），自动提出更具针对性的后续配方，逐步锁定最优解。
* **实验设计方法（DoE）— 第 1 轮如何选取配方：**
  * **拉丁超立方抽样（LHS — 均匀覆盖）：** 将添加剂浓度（**mM**）和锌盐浓度（**M**）的安全区间划分为均匀的棋盘网格，确保任意两个样品瓶不共行也不共列。**适用场景：** 当您首次探索某款新添加剂或新盐体系，希望用任意数量的样品瓶（**3–12 个**）对整个浓度空间进行广泛、均匀的空间填充覆盖时最为合适。
  * **中心复合设计（CCD — 响应面法）：** 围绕缩放后的文献推荐配方构建结构化几何点阵——包括区域 **4 个顶点**（析因点）、坐标轴上的 **4 个极值边界点**（星点/轴向点）以及位于正中央的<strong>重复中心点</strong>。**适用场景：** 当您已有较为可靠的文献浓度参考，希望刻画非线性因果曲面（例如添加剂过少无法抑制枝晶、过多又会增大黏度与电压极化）以精准定位性能峰值时最为合适。
* **初始配方数（第 1 批，3–12 个） vs. 每轮后续配方数（1–6 个）：**
  * **初始配方数（3–12 个）：** 第 1 轮需要配制并测试的电解液样品瓶数量，用于构建初始性能分布图。
  * **每轮后续配方数（1–6 个）：** <em>（优化轮次 ≥ 2 时解锁）</em> 根据上一轮循环数据学到的规律，在每一轮迭代中新配制的 AI 引导电解液样品瓶数量。
* **主动学习优化偏好（Active Learning Optimization Focus）：** <em>（优化轮次 ≥ 2 时解锁）</em> 控制算法在看到第 1 轮表现最佳的样品瓶后如何推荐后续配方：
  * **最快提升（Fastest Improvement）：** 沿当前最优配方方向迈出更大幅度的探索步长，快速检验更高或更低浓度能否带来更大性能突破。
  * **精细调优（Refinement）：** 在当前最佳配方周围以较小浓度步长密集采样，精准锁定最佳配比“甜点区”。
  * **均衡策略（Balanced）：** 在探索中间空白区域与沿最优方向适度外推之间进行合理分配。

### 4. 硬件与移液配置（Hardware & Liquid Handling）
* **移液机器人载架（24 孔样品瓶架 vs. 96 孔微孔板）：**
  * **24 孔样品瓶架（4 行 A–D × 6 列 1–6）：** 适用于标准玻璃闪烁瓶，适合配制较大体积的电解液批次（**1,000–5,000 µL**），用于扣式电池或软包电池组装。
  * **96 孔微孔板（8 行 A–H × 12 列 1–12）：** 高通量微孔板布局，适合快速、微量配方筛选（每孔 **100–300 µL**）。
* **单瓶目标电解液体积（µL，50 至 10,000 µL）：** 每个样品瓶或孔位所需的最终总液量（24 孔瓶架默认 **2,000 µL**，96 孔板默认 **200 µL**）。平台会自动计算锌盐母液、添加剂母液与去离子水的精确移液体积（**µL**），确保每瓶总液量准确等于目标体积。

---

## 💻 在本地电脑上运行本应用

如果您希望直接在自己的电脑上本地运行该平台，而非通过网页版使用：

### 步骤 1：安装 Python
请确保电脑已从 [python.org](https://www.python.org/downloads/) 安装 **Python 3.11 或 3.12**。<em>（在 Windows 安装过程中，请务必勾选 <strong>“Add Python to PATH”</strong>。）</em>

### 步骤 2：下载本代码仓库
点击本 GitHub 页面顶部的绿色 <strong>“Code”</strong> 按钮并选择 <strong>“Download ZIP”</strong>（下载后解压到本地文件夹），或使用 Git 克隆：
```bash
git clone https://github.com/MarkJYCui/zinc-ion-battery-map.git
cd zinc-ion-battery-map
```

### 步骤 3：安装依赖包并启动
* **Windows 用户（最简方式 — 一键启动）：**  
  直接双击 **`run_app.bat`**（或右键点击 **`run_app.ps1`** 选择使用 PowerShell 运行）。如果您已配置好 Python 环境，应用将直接在默认浏览器中启动。
* **手动配置（Windows、Mac 或 Linux 终端 / 命令提示符）：**  
  在项目文件夹内打开终端并依次运行：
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
  应用将自动在浏览器中打开，地址为 `http://localhost:8501`。

<a id="gemini-api-key"></a>

### 🔑 1 分钟免费获取 Google Gemini API 密钥（步骤 1 强烈推荐）
> [!IMPORTANT]
> **哪些功能 100% 离线可用，哪些功能需要 API 密钥：**  
> 标签页 1 的闭环优化模拟（<strong>🚀 运行自主优化实验</strong>）、RDKit 溶解度与分子相似度计算、DoE 配方规划、Opentrons OT-2 移液方案以及步骤 3 的全部电池测试仪数据分析与报告导出均 **100% 离线运行**，完全不需要 API 密钥。  
> 但对于<strong>步骤 1 的文献检索与 PDF 提取，强烈建议配置一个免费的 Google Gemini API 密钥</strong>。若未配置 API 密钥，步骤 1 将退回到基础离线正则规则启发式提取，无法从任意格式的科研论文中稳定获取基础电解液、最佳浓度或作用机制。

任何人都可以在 **1 分钟内**免费获取 Gemini API 密钥（无需绑定信用卡）：
1. **生成免费密钥：** 访问 **[Google AI Studio (https://aistudio.google.com/app/apikey)](https://aistudio.google.com/app/apikey)**，使用任意 Google 账号登录并点击 <strong>“Create API key”</strong>。
2. **在步骤 1 打开密钥弹窗：** 在应用中进入 **步骤 1：文献检索与添加剂发现**，点击搜索栏旁的 <strong>🔑 Configure Gemini API Key</strong>（<strong>🔑 Gemini API Key</strong>）弹窗按钮。
3. **粘贴并保存：** 粘贴您的密钥（`AIzaSy...`），保持默认的 **gemini-3.5-flash-lite**（或 **gemini-3.1-flash-lite**）模型，然后点击 <strong>💾 Save Key</strong>。由于平台采用 **每次 API 请求批量处理 5 篇论文**的策略，单个免费密钥（每日 500 次请求）即可支持<strong>每天免费解析多达 2,500 篇论文</strong>！

<em>（本地部署可选项：您也可以将 <code>.env.example</code> 复制为 <code>.env</code>，并在其中设置 <code>GEMINI_API_KEY=your_api_key_here</code>，即可在本地电脑上永久保存密钥。）</em>

---

## 🙏 致谢与开源项目声明

科学与工程的进步离不开彼此的积累与开源协作。基于锌空气电池与锌离子电池的实验科研背景，本平台的开发结合了电化学领域实践经验、现代 AI 辅助开发工具以及开源科学社区的杰出贡献。

本平台特别借鉴并改编了以下五个开源科学项目的代码与方法论，其原始许可证文本均完整保留在 [`third_party_licenses/`](third_party_licenses/) 目录及相应源文件中：

* **[ampworks](https://github.com/NREL/ampworks)** <em>（美国国家可再生能源实验室 NREL，BSD-3-Clause 许可证）</em> — 增量容量分析（**dQ/dV**）与微分电压分析（**dV/dQ**）算法（`analysis/processing/math_engine.py`；许可证见 [`third_party_licenses/ampworks_LICENSE.txt`](third_party_licenses/ampworks_LICENSE.txt)）。
* **[cellpy](https://github.com/jepegit/cellpy)** <em>（jepegit 与 cellpy 开发者，MIT 许可证）</em> — BioLogic `.mpr` 二进制文件解码及电化学循环拆分/汇总提取（`analysis/parsers/` 与 `analysis/processing/math_engine.py`；许可证见 [`third_party_licenses/cellpy_LICENSE.txt`](third_party_licenses/cellpy_LICENSE.txt)）。
* **[ChemCrow](https://github.com/ur-whitelab/chemcrow-public)** <em>（White Lab，MIT 许可证）</em> — 基于 RDKit 的 Morgan/Tanimoto 分子相似度筛选与 PubChem 化学结构解析（`discovery/similarity.py` 与 `discovery/pubchem_client.py`；许可证见 [`third_party_licenses/ChemCrow-LICENSE.txt`](third_party_licenses/ChemCrow-LICENSE.txt)）。
* **[LeMat-Synth](https://github.com/LeMaterial/lematerial-llm-synthesis)** <em>（LeMaterial 团队，Apache 2.0 许可证）</em> — 面向多篇论文的结构化合成条件提取与验证模式（`discovery/domain_config.py` 与 `discovery/extractor.py`；许可证见 [`third_party_licenses/LeMat-Synth-LICENSE.txt`](third_party_licenses/LeMat-Synth-LICENSE.txt)）。
* **[PaperQA2](https://github.com/Future-House/paper-qa)** <em>（FutureHouse，Apache 2.0 许可证）</em> — 科技文献文本清洗、分块、相关性评分及基于原句引文的提取范式（`discovery/extractor.py`；许可证见 [`third_party_licenses/PaperQA2-LICENSE.txt`](third_party_licenses/PaperQA2-LICENSE.txt)）。

---

## 📄 开源许可证

本项目基于 <strong>MIT 许可证（MIT License）</strong> 发布。本仓库中改编的第三方开源组件仍受 [`third_party_licenses/`](third_party_licenses/) 中各自原始许可证的约束。