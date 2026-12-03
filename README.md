# Rodic Sensor–IoT Case Study: Pump & Motor Condition Monitoring (Case 3 — AI4I 2020 — Variant D)

**Candidate:** Smit Menpara  
**Scope:** Water Treatment Plant (WTP) with 40 centrifugal pumps driven by 30 kW, 415 V, 3-phase motors  
**Dataset:** UCI AI4I 2020 Predictive Maintenance Dataset (CC BY 4.0)  
**Assigned Variant:** **Variant D** — *Sensor kit cannot measure shaft torque; drop `Torque [Nm]` and quantify the predictive and financial loss.*

---

## 1. Quick Start (< 5 Commands)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py
pytest -v
```

*(Optional interactive dashboard)*:
```bash
streamlit run app.py
```

---

## 2. Problem Statement & Objectives

Unplanned bearing/pump failures on 30 kW WTP motors cost **₹4,00,000** (+ 3 days of downtime), planned bearing replacements cost **₹40,000**, and mistakenly stopping a healthy pump costs **₹60,000** in lost production. This project designs an end-to-end IoT monitoring architecture under **₹20,000/pump** and validates a leak-free, cost-optimized ML + 3-level alert engine (*Advisory*, *Plan Maintenance*, *Stop*) on UCI AI4I 2020—with full **Variant D** ablation.

---

## 3. System Architecture & Sensor Selection

- **Vibration:** ST `IIS3DWB` triaxial MEMS (±16g, **26.7 kHz ODR**, 6.3 kHz −3 dB bandwidth) stud/epoxy-mounted on Motor Drive-End (DE) bearing housing — resolves 1X shaft (24.7 Hz), vane pass (148 Hz), ISO 20816-3 (10–1000 Hz), and bearing fault harmonics up to 5 kHz (> 2.56× Nyquist).
- **Bearing Temperature:** `PT100-S` waterproof RTD + `MAX31865` 15-bit SPI converter on Motor DE end-bell.
- **Ambient Air Temperature:** `DS18B20` waterproof 1-Wire probe in shaded pump bay.
- **Motor Current & Electrical Load Proxy (Variant D mitigation):** `PZEM-004T-100A` split-core CT on MCC Phase-R feeder (measures RMS current up to 100 A for 52 A motor FLA, RMS voltage, active kW, power factor—without an expensive ₹1–3L shaft torque sensor).
- **Edge Processing & Fieldbus:** `NodeMCU ESP-32S` in an IP65 ABS enclosure computes FFT/ISO 20816-3 RMS locally, cutting telemetry from 13.8 GB/day raw to **1.60 MB/pump/day** (**64 MB/day** across 40 pumps) over two isolated **RS-485 Modbus RTU** buses (20 pumps/bus) to a shared **Raspberry Pi 4 (4 GB)** concentrator.
- **Verified CapEx (Robu.in, checked 2026-12-03):** **₹9,802.60 / pump** (**₹3,92,104** for all 40 pumps — 51% below ₹20,000/pump budget).
- **Power & Annual OPEX:** Mains-fed from MCC 230 V AC (`Mean Well LRS-35-24` + `LM2596S`), drawing **0.68 W AC/pump** (**0.830 kWh/day** fleet + gateway; 1.65 hr 600 VA MCC UPS ride-through). Total annual plant OPEX = **₹18,424/year** (~₹461/pump/year).

---

## 4. Dataset Source & Leakage Discipline

- **Official Page:** https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset  
- **Direct CSV:** https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv  
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)  
- **Profile:** 10,000 records, 14 columns, 0 missing values, 339 failures (**3.39%**).  
- **Anti-Leakage Rules:** `UDI`, `Product ID`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF` are strictly dropped from features (`src/data_loader.py:assert_no_leakage`). Stratified **60/20/20** split (6,000 Train / 2,000 Val / 2,000 Test, `random_seed=42`); thresholds tuned strictly on Validation.

---

## 5. Actual Observed Results (Test Split, N = 2,000, 67 Failures)

### Model Performance (Evaluated with PR-AUC, Precision, Recall — NOT Accuracy)
| Sensor Kit | Selected Model | Val PR-AUC | Test PR-AUC | Precision (@0.5) | Recall (@0.5) | F1 (@0.5) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (With Torque)** | `HistGradientBoosting` | 0.8625 | **0.8522** | 0.7761 | 0.7761 | 0.7761 |
| **Variant D (No Torque)** | `RandomForest` | 0.5965 | **0.5886** | 0.7111 | 0.4776 | 0.5714 |

### Variant D Failure-Mode Impact (What Dropping Torque Loses)
- **Heat Dissipation (`HDF`):** PR-AUC `0.931 → 0.964` (unaffected; depends on temperature difference and RPM).
- **Power Failure (`PWF`):** PR-AUC **`0.983 → 0.298`** (Recall `0.947 → 0.263`) — depends directly on `Torque × Speed`.
- **Overstrain (`OSF`):** PR-AUC **`1.000 → 0.332`** (Recall `1.000 → 0.200`) — depends directly on `Tool Wear × Torque`.

### Cost-Optimized 3-Level Alert Evaluation (Test Set)
| Policy | Caught | Missed | False Stops | False Plans | Test Cost (INR) | Net Savings vs RTF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| No Monitoring (Run-to-Failure) | 0 | 67 | 0 | 0 | 2,68,00,000 | 0 |
| Naive 0.50 Stop (Baseline ML) | 52 | 15 | 15 | 0 | 89,80,000 | 1,78,20,000 |
| **Cost-Optimal Baseline (With Torque)** | **58** | **9** | 20 | 112 | **89,60,000** | **1,78,40,000** |
| **Cost-Optimal Variant D (No Torque)** | 55 | 12 | 15 | 308 | **1,33,20,000** | 1,34,80,000 |

- **Variant D Penalty:** Dropping Torque reduces Test PR-AUC by **0.2636** and increases expected Test maintenance cost by **₹43,60,000** (+3 missed failures, +196 unnecessary *Plan Maintenance* inspections).

---

## 6. Configuration & Expected Outputs

Edit [`config/settings.yaml`](config/settings.yaml) to adjust split ratios, random seed, or cost parameters (`unexpected_failure`, `planned_replacement`, `false_stop`). Running `python main.py` generates:
- `data/processed/{train,val,test}.csv`
- `results/metrics.json` & `results/tables/*.csv`
- `results/plots/01_eda_distributions.png` through `06_alert_engine_timeseries.png`

---

## 7. Repository Structure

```text
rodic_iot2/
├── README.md
├── requirements.txt
├── pytest.ini
├── config/settings.yaml
├── data/{raw,processed}/
├── scripts/
│   ├── download_data.py
│   ├── build_bom_power.py
│   ├── generate_diagrams.py
│   ├── generate_design_pack.py
│   └── generate_ppt.py
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── modeling.py
│   ├── alert_engine.py
│   ├── evaluation.py
│   └── visualization.py
├── notebooks/analysis.ipynb
├── tests/
├── results/{plots,tables,metrics.json}
├── docs/
│   ├── architecture/
│   ├── BOM.csv
│   ├── power_budget.xlsx
│   ├── assumptions.md
│   ├── interview_prep.md
│   ├── Rodic_Case3_Design_Pack_Smit_Menpara.pdf
│   └── Rodic_Case3_Presentation_Smit_Menpara.pptx
├── app.py
└── main.py
```

---

## 8. Assumptions & Limitations

1. AI4I 2020 uses synthetic, steady-state rule-generated failure labels (plus 18 rows where `RNF=1` with `Machine failure=0` and 9 rows where `Machine failure=1` with all subtype flags `0`) and lacks temporal degradation trajectories.
2. Live field vibration/current thresholds rely on ISO 20816-3 Zone B/C/D (2.8 / 4.5 / 7.1 mm/s) and 72-hour commissioning baselines per pump model until 12 months of plant fault logs accumulate.
3. Single-phase `PZEM-004T` CT assumes balanced 3-phase motor loading across R/Y/B phases.

---

## 9. References

1. Matzka, S. (2020). *Explainable Artificial Intelligence for Predictive Maintenance Applications*, IEEE AI4I, UCI ML Repository ID 601 (CC BY 4.0).
2. ISO 20816-3: *Mechanical vibration — Measurement and evaluation of machine vibration — Industrial machinery > 15 kW*.
3. STMicroelectronics *IIS3DWB* 3-axis ultra-wide bandwidth accelerometer datasheet.
4. Robu.in live product listings verified on `2026-12-03` (URLs recorded in `docs/BOM.csv`).
# rodic_case3
