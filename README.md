<p align="center">
  🌐 <strong>English</strong> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="README.fr.md">Français</a>
</p>

# Autonomous Materials Acceleration Platform (MAP) for Aqueous Zinc-Ion Batteries

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Live_Web_App-FF4B4B.svg)](https://zinc-ion-battery-map-bvpghpfevrln9egmrecfgr.streamlit.app/)
[![RDKit](https://img.shields.io/badge/Cheminformatics-RDKit-green.svg)](https://www.rdkit.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An interactive research platform designed to help **aqueous zinc-ion battery (ZIB)** researchers screen electrolyte additives from the literature, plan formulation experiments, prepare liquid-handling pipetting schedules, and analyze raw battery cycler data—all in one place.

🌐 **Try the App Online (No Installation Required):**  
👉 [Launch on Streamlit Community Cloud](https://zinc-ion-battery-map-bvpghpfevrln9egmrecfgr.streamlit.app/)

---

## 🚀 Quick Guide: What You Can Do in 5 Tabs

You do not need any programming experience to use this platform. Everything runs through an interactive web interface organized into five tabs:

* **Tab 1 — Automated Experiment Run (Demo Mode):**  
  Click **🚀 Run Autonomous Optimization Experiment** to watch a complete demonstration of an automated research workflow from start to finish. It transfers a literature additive, checks solubility limits, designs a multi-round experimental matrix, calculates robotic pipetting volumes, analyzes cell cycling data, and identifies the winning electrolyte recipe—all in one click, **100% offline** without needing your own files or API keys.
* **Tab 2 — Literature Search & Additive Finder (Step 1):**  
  Search peer-reviewed academic papers (via Semantic Scholar & OpenAlex) or upload PDF manuscripts to automatically extract tested electrolyte additives, optimal concentrations, baseline zinc salts, and protective mechanisms. The app then screens chemically similar candidate molecules and computes their water solubility limits via RDKit so you know what can actually be dissolved in the lab.  
  > 💡 **Strongly Recommended for Step 1 — Use a Free Google Gemini API Key:** While the Tab 1 closed-loop optimization simulation (**🚀 Run Autonomous Optimization Experiment**), RDKit solubility/similarity calculations, DoE formulation planning, OT-2 pipetting schedules, and Step 3 cycler data analysis all work **100% offline**, **getting a free Google Gemini API key is strongly recommended for Step 1 Literature Search & PDF Extraction**. Rule-based offline regex heuristics are only a basic fallback and cannot reliably extract baseline electrolytes, optimal concentrations, and mechanisms from arbitrary research papers. With a free Gemini API key ([get one in under 1 minute at Google AI Studio](https://aistudio.google.com/app/apikey)), the platform batches **5 papers per API request** across **5 built-in presets + Custom Model ID** (**`gemini-3.5-flash-lite`** default, **`gemini-3.1-flash-lite`** Free-tier fallback, **`gemini-helium`**, **`gemini-4-neon`**, **`gemini-4-carbon`**, or a custom model ID) to conserve quota (see the [1-Minute Setup Guide](#gemini-api-key) below).
* **Tab 3 — Electrolyte Formulation & Pipetting Plan (Step 2):**  
  Choose your target zinc salt (such as **ZnSO₄**, **Zn(OTf)₂**, or **ZnCl₂**) and generate a balanced experimental grid (Design of Experiments) comparing additive concentration against salt molarity. The app automatically calculates exact stock-solution and water pipetting volumes (**µL**) for each vial, exports a ready-to-run schedule for an **Opentrons OT-2** liquid-handling robot, and provides an interactive **Wet-Lab Bayesian Optimization (BO) Studio** (including direct entry/import of externally ZView/RelaxIS-fitted **EIS** R<sub>ct</sub>/R<sub>s</sub> parameters when using the **EIS Pre-Screening** objective profile).
* **Tab 4 — Battery Cycler Data Analysis (Step 3):**  
  Upload single or batch raw data files directly from **BioLogic** (`.mpr`, `.mpt`), **Neware**, **Landt**, **Arbin**, or **Excel/CSV** across **five supported electrochemical testing techniques** (plus **`Auto-Detect`** with a built-in EIS guard):
  * Galvanostatic **Zn||Zn** symmetric cells (plating/stripping, hard/soft/resistive short-circuit & passivation diagnosis)
  * Galvanostatic **Zn||Cu** or **Zn||Ti** asymmetric half-cells (Coulombic efficiency & nucleation overpotential)
  * Galvanostatic **Zn||Cathode** full cells (capacity retention, energy efficiency & end-of-life/anomaly checks)
  * **Cyclic Voltammetry (CV)**
  * **Linear Sweep Voltammetry (LSV)** (electrochemical stability window & corrosion current)
  * **Multi-File Batch Workflow:** When analyzing multiple files together, Tab 4 displays a top **Batch QA Summary** card with **1-click multi-sheet Excel (`.xlsx`)** and **`.zip`** batch exports, a **Compare All Files** interactive Plotly overlay panel across shared techniques (with technique switcher for mixed batches, file multiselect, and view-mode toggles such as overpotential vs. voltage envelope for symmetric cells or capacity/retention views for full cells), and **1-click per-file inspection pills** to inspect any individual cell and send results to Bayesian Optimization.
* **Tab 5 — Summary Report & Export (Step 4):**  
  Review the complete experimental audit trail, compare tested formulations side by side, and download structured summary reports in **Word (`.docx`)**, **Excel (`.xlsx`)**, **Plain Text (`.txt`)**, or **Interactive HTML** formats for group meetings and manuscript preparation.

*(Note: The entire platform features **full trilingual localization** in **English**, **French (Français)**, and **Simplified Chinese (简体中文)**—backed by **1,306 parity-verified translation keys** spanning all UI tabs, interactive Plotly charts, BO experiment tables, multi-electrolyte compatibility and Delaney ESOL cards, tooltips, `alt` accessibility labels, and backend explanations.)*

---

## 🔬 The Vision: Toward an Autonomous Lab for Zinc-Ion Batteries

Developing better electrolytes for aqueous zinc-ion batteries—to suppress hydrogen evolution (HER), prevent zinc dendrite short-circuits, and avoid surface passivation—traditionally requires months of repetitive manual work. 

This project was built as an attempt to develop a functional software foundation for an **Autonomous Self-Driving Laboratory (SDL)** supporting accelerated materials discovery. In a fully autonomous laboratory, the entire research cycle can operate as a continuous closed loop:

```mermaid
flowchart TD
    A["<b>1. Automated Literature Review</b><br>Build a structured knowledge base of additives & mechanisms"] --> B
    B["<b>2. Data-Driven Experimental Planning (DoE)</b><br>Select concentration ranges & calculate exact pipetting volumes"] --> C
    C["<b>3. Automated Robotic Execution & Electrochemical Testing</b><br>Direct liquid handlers (Opentrons OT-2) & battery cyclers"] --> D
    D["<b>4. Automated Data Analysis & Multi-Objective Optimization</b><br>Extract cycling metrics & feed new knowledge back to Step 2"]

    %% The feedback loop back to Step 2
    D --"New Knowledge"--> B
```

While **Demo Mode (Tab 1)** illustrates how this complete closed-loop workflow operates automatically from start to finish, **Tabs 2, 3, 4, and 5** are designed so that wet-lab researchers can immediately use each step independently in their daily research today.

---

## 💡 Why Use This App? (How It Speeds Up Research & Why It Is Reliable)

### How It Saves You Time in the Lab
* **Less Time Hunting Through Papers:** Quickly pull out exact additive concentrations, base electrolytes, current densities, and lifespans from literature PDFs without manually copying tables into spreadsheets.
* **No More Manual Dilution Math:** Automatically converts target molarities (**M** and **mM**) into exact microliter (**µL**) pipetting tables for 24-vial racks or 96-well plates, flagging any volumes below **5 µL** where pipetting accuracy drops.
* **Instant Single- & Multi-File Cycler Processing:** Eliminates hours of repetitive spreadsheet work by reading native cycler files directly, normalizing current and capacity by electrode area, overlaying multi-cell comparison charts, and exporting publication-ready plots and multi-sheet batch summaries in seconds.

### Why You Can Trust the Results (Scientific Reliability)
Wet-lab researchers rightly want to know that a software tool is grounded in real chemistry and electrochemistry rather than guesswork:

1. **Gold-Standard Cheminformatics (RDKit & PubChem) — No "Guessed" Chemistry:**  
   Instead of relying on an AI chatbot to guess chemical properties, this platform uses **RDKit** (the gold-standard open-source toolkit used across chemical and pharmaceutical research) and **NCBI PubChem** to verify molecular structures, compute molecular weight and polarity, and measure structural similarity using Morgan fingerprints. Water solubility limits are calculated using the peer-reviewed **Delaney ESOL equation** so the app will not suggest additive concentrations that precipitate out of water. *(Note on Domain of Applicability: Because the Delaney ESOL linear regression model is parameterized exclusively for **neutral, non-ionic organic molecules**, it is applied strictly within that chemical domain; dissociated ionic salts such as sodium citrate or CTAB, zwitterionic species, and inorganic/metal complexes are reported as **N/A** rather than extrapolated.)*
2. **Evidence-Backed Literature Extraction (Inspired by PaperQA2 & LeMat-Synth):**  
   Whenever the app extracts an additive concentration or cycling metric from a paper, it is required to extract the **exact verbatim quote** from the text and standardize the concentration units (**mM**, **M**, **wt%**, **vol%**). You can always verify the original sentence right inside the table.
3. **Built-In Zinc-Ion Battery Chemistry Rules:**  
   The experimental planner adjusts additive exploration windows based on the specific zinc salt you select (**ZnSO₄**, **Zn(OTf)₂**, **Zn(ClO₄)₂**, **Zn(TFSI)₂**, **ZnCl₂**, or **Zn(CH₃COO)₂**), caps concentrations at **80%** of the aqueous solubility ceiling, and automatically reduces Opentrons OT-2 pipetting speeds by **50%** when dispensing high-viscosity electrolytes like **ZnCl₂** or **Zn(TFSI)₂**.
4. **Validated Battery Math & Reliable Failure Diagnosis (Built on cellpy & NREL's ampworks):**  
   Cycler file decoding and differential capacity analysis (**dQ/dV** and **dV/dQ**) build upon established open-source battery libraries (**cellpy** and NREL's **ampworks**). Across all galvanostatic cell types, the analyzer guards against misleading cycler artifacts that would otherwise distort Bayesian Optimization:
   * **Symmetric (`Zn||Zn`) & Adaptive Rest Trimming:** Automatically detects hard dendrite short-circuits (**< 5 mV**), **soft-short / voltage-collapse** anomalies, **flat-curve resistive short-circuits** (combining dual baselines—local and frozen post-conditioning—with a self-normalized waveform-flatness score, while retaining standalone **≥ 60%** voltage-drop detection and avoiding false positives during benign SEI conditioning), and **byproduct passivation spikes** (**≥ 1.0 V**, robust against single-sample switching spikes, DC-offset drift, and low-rate false triggers). Adaptive open-circuit rest detection excludes leading/trailing rest from **healthy active lifespan** so **t = 0** starts when sustained current flows.
   * **Asymmetric (`Zn||Cu` / `Zn||Ti`) & Full-Cell (`Zn||Cathode`) Quality & Failure Checks:** Filters out dead-short false positives, incomplete trailing half-cycles, CE/unit anomalies (**CE < 50%** or **> 105%**), sudden-death failures, capacity fade below 80% retention (end of life), and unviable runs so failed cells never inflate optimization scores.
   * **Unfailed-Cell Handling (`≥ 24 h` Minimum Active Cycling):** Healthy symmetric cells stopped before failure are treated by the optimizer as surviving *at least* that tested duration rather than failing at stop time. This is enabled automatically once active cycling reaches **`≥ 24 h`** so brief preliminary runs are not over-credited.
5. **Verified by 643 Automated Quality Checks:**  
   Every core calculation and UI workflow in the platform—from RDKit/ESOL descriptors, 1,306-key EN/FR/ZH i18n parity, and pipetting dilutions to multi-file comparison overlays, batch exports, dual-baseline resistive short diagnosis, Coulombic/energy efficiency integration, and BO scoring/unfailed-cell handling—is verified by **643 passing `pytest` tests** (`tests/`), validated on **Python 3.12**, **Streamlit 1.68**, and **`google-genai` 3.12**.

---

## 🎛️ Plain-Language Guide to Sidebar & Experiment Controls

Whether you are a wet-lab battery student or exploring the platform for the first time, here is what every control in the left-hand **MAP Control Center** sidebar does in everyday language:

### 1. Operating Mode
* **Demo Mode (Pre-loaded Literature Data):** Opens all **5 tabs**, pre-loaded with benchmark zinc-ion battery literature data, curated additives, and simulated multi-round cycling campaigns. In this mode, all sidebar experiment controls are unlocked so you can tweak the target salt, additive, or optimization settings and click **🚀 Run Autonomous Optimization Experiment** in Tab 1 to watch a complete closed-loop self-driving lab simulation and export full campaign reports (Tab 5).
* **Custom Experiment Mode:** Switches the interface to a streamlined **3-tab wet-lab workspace** (*Literature Search & Additive Finder*, *Electrolyte Formulation & Experiment Planning*, and *Battery Cycling & Failure Analysis*), automatically unlocking a 4th **BO Campaign Dossier & Export** tab once Bayesian Optimization observations are recorded. Pre-loaded demo data is hidden so you can start with a clean slate for your own searched papers, uploaded PDFs, custom SMILES molecules, and raw cycler files.

### 2. Knowledge Transfer & Formulation Setup
In battery research, an additive is often discovered in a standard electrolyte (like **2 M ZnSO₄**), but you may want to test it in a different electrolyte system. Simply copying the exact same concentration rarely works because different salts change how water molecules and zinc ions behave.
* **Target Electrolyte to Optimize:** Choose which aqueous zinc salt you want to formulate in the lab:
  * **ZnSO₄** (*Zinc Sulfate, default 2.0 M, range 1.0–3.0 M*) — The standard, low-cost baseline salt; prone to basic zinc sulfate byproduct passivation.
  * **Zn(OTf)₂** (*Zinc Triflate, default 1.0 M, range 0.5–2.5 M*) — Bulky fluorinated anions that help form protective **ZnF₂**-rich surface layers, typically needing ~30% less organic additive than **ZnSO₄**.
  * **Zn(ClO₄)₂** (*Zinc Perchlorate, default 2.0 M, range 1.0–3.5 M*) — Weakly coordinating anions for fast **Zn²⁺** desolvation and high-rate/low-temperature performance.
  * **Zn(TFSI)₂** (*Water-in-Salt / WiSE, default 4.0 M, range 2.0–7.5 M*) — Highly concentrated fluorinated electrolyte where most water is already bound to salt ions, requiring lower additive dosages.
  * **ZnCl₂** (*Zinc Chloride, default 5.0 M, range 2.0–10.0 M*) — Concentrated, viscous chloride electrolyte that compresses the electrical double layer and often requires higher additive concentrations.
  * **Zn(CH₃COO)₂** (*Zinc Acetate, default 1.0 M, range 0.5–2.5 M*) — Mild pH-buffered electrolyte (**pH ≈ 5–6**) that naturally suppresses hydrogen gas evolution.
* **Additive to Test (from Literature):** Pick a benchmark additive from the curated pool (such as *Trehalose*, *TEABr*, *D-Sorbitol*, *Thiourea*, or *Glucose*) to optimize in Demo Mode.
* **Reported Additive Conc (mM) & Literature Baseline Electrolyte:** Enter the optimal concentration (e.g., **15.0 mM**) and original salt (e.g., **2 M ZnSO₄**) reported in the source paper.  
  * **Why Concentration Scaling + the 80% Delaney ESOL Cap Matter:** First, the platform scales the reported concentration up or down based on the chemical differences between the paper's baseline salt and your chosen target salt. Second, for **neutral, non-ionic organic molecules**, it calculates theoretical water solubility using **RDKit's Delaney ESOL equation** and enforces a strict **80% solubility safety ceiling** (for ionic salts, zwitterions, or inorganic complexes outside the Delaney ESOL domain, theoretical ESOL saturation is displayed as **N/A** and the exploration window relies on empirical salt-scaling boundaries). Because concentrated zinc salts leave less "free water" available to dissolve organic molecules, staying below 80% saturation prevents your additive from precipitating or crystallizing out of solution during battery cycling.

### 3. Automated Optimization & Active Learning
* **Optimization Rounds (1 to 4):**
  * **1 Round (Single Screening Pass):** Generates a single initial batch of electrolyte recipes to screen across your safe concentration window.
  * **2 to 4 Rounds (Closed-Loop Active Learning):** Runs an iterative self-driving loop. **Round 1** screens an initial spread of recipes; then **Rounds 2, 3, and 4** analyze how long each battery actually lasted and its voltage loss (overpotential), automatically proposing smarter follow-up recipes to zero in on the best-performing formulation.
* **Experimental Design Method (DoE) — How Round 1 Picks Recipes:**
  * **Latin Hypercube (LHS — Uniform Coverage):** Divides the entire safe range of additive concentration (**mM**) and salt concentration (**M**) into an even chessboard-like grid and places samples so that no two vials share the same row or column. **When to choose LHS:** Best when you are exploring a new additive or salt for the first time and want broad, even, space-filling coverage across the whole concentration map with any number of vials (**3–12**).
  * **Central Composite (CCD — Surface Response):** Builds a structured geometric pattern anchored right around your scaled literature recipe—testing the **4 corners** of the box (factorial points), **4 extreme edges** along the axes (star/axial points), and **repeated center points** right at the middle. **When to choose CCD:** Best when you already have a trusted literature concentration and want to map curved cause-and-effect relationships (for example, when too little additive fails to stop dendrites, while too much increases viscosity and voltage polarization) to pinpoint the exact peak.
* **Initial Formulations (Batch 1) (3–12) vs. Follow-up Formulations per Round (1–6):**
  * **Initial Formulations (Batch 1) (3–12):** How many electrolyte vials are prepared and tested in Round 1 to build your initial map.
  * **Follow-up Formulations per Round (1–6):** *(Unlocked when Optimization Rounds ≥ 2)* How many new AI-guided electrolyte vials are mixed in each follow-up round based on what the algorithm learned from the previous round's cycling data.
* **Target Optimization Objectives (Custom Experiment Mode):** Selects the electrochemical technique and objective pair optimized by the Wet-Lab Bayesian Optimization engine:
  * **Zn||Zn Symmetric** *(Max Active Lifespan & Min Overpotential)*
  * **Zn||Cu Asymmetric** *(Max −log₁₀(1−CE) & Min Nucleation η)*
  * **Full Cell** *(Max Capacity Retention & Max Energy Efficiency)*
  * **EIS Pre-Screening** *(Min log₁₀(R<sub>ct</sub>·A) & Min log₁₀(R<sub>s</sub>·A) — using externally ZView/RelaxIS-fitted R<sub>ct</sub> and R<sub>s</sub> entered in Tab 3 BO Studio)*
  * **LSV Stability** *(Max ESW & Min log₁₀(j<sub>corr</sub>))*
* **Active Learning Optimization Focus:** *(Unlocked when Optimization Rounds ≥ 2)* Controls how the algorithm chooses follow-up recipes after seeing which Round 1 vial performed best:
  * **Fastest Improvement (Near Top Performer):** Takes bolder steps outward in the direction of the winning recipe to quickly see if higher or lower concentrations unlock even bigger gains.
  * **Refinement (Fill High-Performing Region):** Zooms in tightly around the current best recipe with small concentration steps to fine-tune the exact sweet spot.
  * **Balanced (Explore & Refine):** Splits follow-up vials between testing unexplored gaps in the middle and pushing slightly past the current best performer.

### 4. Hardware & Liquid Handling
* **Robotic Liquid Handler Rack (24-vial rack vs. 96-well plate):**
  * **24-vial rack (4 rows A–D × 6 columns 1–6):** Standard glass scintillation vials typically used for mixing larger electrolyte batches (**1,000–5,000 µL**) for coin-cell or pouch-cell assembly.
  * **96-well plate (8 rows A–H × 12 columns 1–12):** High-throughput microplate layout suited for rapid, small-volume screening (**100–300 µL** per well).
* **Target Electrolyte Volume per Vial (µL) (50 to 10,000 µL):** The final liquid volume you want in each vial or well (defaults to **2,000 µL** for a 24-vial rack or **200 µL** for a 96-well plate). The platform automatically calculates exact microliter (**µL**) transfers of salt stock, additive stock, and DI water so every vial adds up to this exact target volume.

---

## 💻 Running the App on Your Own Computer

If you prefer to run the platform locally on your own computer rather than on the web:

### Step 1: Install Python
Make sure you have **Python 3.12** (tested baseline; **Python 3.11+** supported) installed from [python.org](https://www.python.org/downloads/). *(During installation on Windows, check the box that says **"Add Python to PATH"**).* Core dependencies are tested against **Streamlit 1.68**, **`google-genai` 3.12**, and **RDKit**.

### Step 2: Download This Repository
Click the green **"Code"** button at the top of this GitHub page and select **"Download ZIP"** (then unzip the folder on your computer), or clone it using Git:
```bash
git clone https://github.com/MarkJYCui/zinc-ion-battery-map.git
cd zinc-ion-battery-map
```

### Step 3: Install the Required Packages & Launch
* **On Windows (Easiest — One-Click Launcher):**  
  Simply double-click **`run_app.bat`** (or right-click **`run_app.ps1`** and run with PowerShell). If you already have a Python environment set up, it will launch the app directly in your web browser.
* **Manual Setup (Windows, Mac, or Linux via Terminal / Command Prompt):**  
  Open a terminal inside the project folder and run:
  ```bash
  # 1. Create a clean virtual environment
  python -m venv .venv

  # 2. Activate the environment
  # On Windows:
  .venv\Scripts\activate
  # On Mac / Linux:
  source .venv/bin/activate

  # 3. Install the required scientific packages
  pip install -r requirements.txt

  # 4. Start the app
  streamlit run app.py
  ```
  The app will automatically open in your web browser at `http://localhost:8501`.

### Optional: Command-Line Cycler Analysis (CLI)
You can also analyze raw cycler files directly from the terminal (producing structured JSON reports and standalone interactive Plotly HTML dashboards):
```bash
python -m analysis.analyzer_cli --file path/to/cycler_data.mpt --technique auto
```
* **Supported `--technique` values:** `auto` (default), `galvanostatic_symmetric`, `galvanostatic_asymmetric`, `galvanostatic_full_cell`, `cv`, and `lsv`.
* **Optional failure-diagnosis & polarity overrides:** `--polarization-cutoff-v` (symmetric passivation cutoff in V, default `1.0`), `--short-circuit-threshold-mv` (hard short-circuit threshold in mV for symmetric/asymmetric cells, default `5.0`), and `--plating-polarity` (`-1` or `1`).

<a id="gemini-api-key"></a>

### 🔑 Getting a Free Google Gemini API Key in Under 1 Minute (Strongly Recommended for Step 1)
> [!IMPORTANT]
> **What works 100% offline vs. what needs an API key:**  
> The Tab 1 closed-loop optimization simulation (**🚀 Run Autonomous Optimization Experiment**), RDKit solubility & molecular similarity calculations, DoE formulation planning, Opentrons OT-2 pipetting schedules, and all Step 3 battery cycler data analyses & report exports work **100% offline** with zero API keys required.  
> However, **getting a free Google Gemini API key is strongly recommended for Step 1 Literature Search & PDF Extraction**. Without an API key, Step 1 falls back to basic rule-based offline regex heuristics, which cannot reliably extract baseline electrolytes, optimal concentrations, or mechanisms from arbitrary scientific papers.

Anyone can get a free Gemini API key in **under 1 minute** (no credit card required):
1. **Generate a Free Key:** Visit **[Google AI Studio (https://aistudio.google.com/app/apikey)](https://aistudio.google.com/app/apikey)**, sign in with any Google account, and click **"Create API key"**.
2. **Open the Key Popover in Step 1:** In the app, go to **Step 1: Literature Search & Additive Finder** and click the **🔑 Configure Gemini API Key** (**🔑 Gemini API Key**) popover button next to the search bar.
3. **Paste & Save:** Paste your key (`AIzaSy...`), choose from **5 built-in presets + Custom Model ID**, and click **Save Key**:
   * **`gemini-3.5-flash-lite`** *(Default — Free & Paid high-throughput literature extraction)*
   * **`gemini-3.1-flash-lite`** *(Extra Free-tier quota & automatic cross-fallback)*
   * **`gemini-helium`** *(Fast general-purpose daily driver for richer chemistry & mechanism parsing)*
   * **`gemini-4-neon`** *(Frontier fast reasoning — Paid / Tier 1+ API key)*
   * **`gemini-4-carbon`** *(Flagship deep reasoning — Paid / Tier 1+ API key)*
   * **Custom Model ID** *(e.g., `gemini-4-hydrogen`, `gemma-4-31b-it`)*

   Because the app batches **5 papers per API request** (paced at ≤ 15 req/min ≈ 75 papers/min), literature screening conserves quota efficiently; check your active Free or Paid tier RPM/RPD limits directly in Google AI Studio.

*(Optional for local installations: You can also save your key permanently on your own computer by copying `.env.example` to `.env` and setting `GEMINI_API_KEY=your_api_key_here`.)*

---

## 🙏 Acknowledgments & Open-Source Attributions

Science and engineering move forward faster when we build on each other's work. Coming from an experimental background in zinc-air and zinc-ion battery research, developing this platform was made possible by combining domain experience in electrochemistry with modern AI-assisted development tools and the generous work of the open-source scientific community.

In particular, this platform adapts and builds upon code and methodologies from five open-source scientific projects. Their original license texts are preserved in the [`third_party_licenses/`](third_party_licenses/) folder and within the corresponding source files:

* **[ampworks](https://github.com/NREL/ampworks)** *(National Renewable Energy Laboratory / NREL, BSD-3-Clause License)* — Incremental Capacity Analysis (**dQ/dV**) and Differential Voltage Analysis (**dV/dQ**) algorithms (`analysis/processing/math_engine.py`; license at [`third_party_licenses/ampworks_LICENSE.txt`](third_party_licenses/ampworks_LICENSE.txt)).
* **[cellpy](https://github.com/jepegit/cellpy)** *(jepegit & cellpy developers, MIT License)* — BioLogic `.mpr` binary file decoding and electrochemical cycle splitting/summary extraction (`analysis/parsers/` and `analysis/processing/math_engine.py`; license at [`third_party_licenses/cellpy_LICENSE.txt`](third_party_licenses/cellpy_LICENSE.txt)).
* **[ChemCrow](https://github.com/ur-whitelab/chemcrow-public)** *(White Lab, MIT License)* — RDKit Morgan/Tanimoto molecular similarity screening and PubChem chemical structure resolution (`discovery/similarity.py` and `discovery/pubchem_client.py`; license at [`third_party_licenses/ChemCrow-LICENSE.txt`](third_party_licenses/ChemCrow-LICENSE.txt)).
* **[LeMat-Synth](https://github.com/LeMaterial/lematerial-llm-synthesis)** *(LeMaterial Team, Apache 2.0 License)* — Structured multi-paper synthesis condition extraction and verification schemas (`discovery/domain_config.py` and `discovery/extractor.py`; license at [`third_party_licenses/LeMat-Synth-LICENSE.txt`](third_party_licenses/LeMat-Synth-LICENSE.txt)).
* **[PaperQA2](https://github.com/Future-House/paper-qa)** *(FutureHouse, Apache 2.0 License)* — Scientific text cleaning, chunking, relevance scoring, and citation-grounded extraction patterns (`discovery/extractor.py`; license at [`third_party_licenses/PaperQA2-LICENSE.txt`](third_party_licenses/PaperQA2-LICENSE.txt)).

---

## 📄 License

This project is released under the **MIT License**. Third-party components adapted in this repository remain governed by their respective licenses in [`third_party_licenses/`](third_party_licenses/).