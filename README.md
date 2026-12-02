<div align="center">

# 🧠🫀 PGNSF — Physiology-Guided Neuro-Symbolic Driver Monitoring

**Cognitive-load classification from the ECG of drivers in SAE Level 3 vehicles,<br>with clinical heart-rate-variability knowledge injected as differentiable logic.**

Guido Immediata · Fabio Narducci · Luigi Emanuele Sica<br>
<sub>Department of Computer Science, University of Salerno, Italy</sub>

📄 Accepted at **[NeSy4H 2026](https://sites.google.com/unipegaso.it/nesy4h2026/home)** — *1st Symposium on Neurosymbolic Artificial Intelligence for Healthcare*<br>
<sub>Naples, Italy · 24–25 September 2026</sub>

![Python](https://img.shields.io/badge/python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-deep%20learning-EE4C2C?logo=pytorch&logoColor=white)
![LTNtorch](https://img.shields.io/badge/LTNtorch-Logic%20Tensor%20Networks-eb6834)
![NeuroKit2](https://img.shields.io/badge/NeuroKit2-ECG%20%26%20HRV-2a78d6)
[![NeSy4H 2026](https://img.shields.io/badge/NeSy4H-2026-8e44ad)](https://sites.google.com/unipegaso.it/nesy4h2026/home)
![Protocol](https://img.shields.io/badge/evaluation-subject--independent-success)

</div>

---

## TL;DR

Conditionally automated cars let drivers do other things, but the driver must still be able to take back control when asked. Estimating **cognitive load in real time** is therefore a safety problem. The ECG is a practical signal (steering-wheel electrodes), but cardiac physiology varies a lot between people, so deep models generalize poorly to **drivers never seen during training**.

**PGNSF** (*Physiology-Guided Neuro-Symbolic Fusion*) adds physiological knowledge to a deep ECG classifier at two levels:

| Level | Component | What it does |
|---|---|---|
| 🔵 **Representation** | **HRV neural branch** | An MLP maps ~86 handcrafted HRV descriptors to a **logit correction** added to the backbone output. |
| 🟠 **Training objective** | **Logic Tensor Network axioms** | Fuzzy first-order axioms taken from clinical HRV guidelines push *P(high load)* to agree with the driver's **cardiac change against their own resting baseline**. |

The knowledge shapes the model **during training only**. At inference **the ECG alone is enough**: no rules and no baseline are needed.

<div align="center">

| Backbone | Window AUROC | Subject AUROC |
|---|:---:|:---:|
| SE-ECG Net (spectrogram) | 0.53 → **0.65** (*p* = 0.024) | 0.573 → **0.714** (*p* = 0.041) |
| CNN–BiLSTM (raw waveform) | 0.60 → **0.72** (*p* = 0.003) | 0.593 → **0.693** (*p* = 0.046) |

<sub>Subject-independent 10-fold CV, Nadeau–Bengio corrected paired t-test.</sub>

</div>

---

## 🏗️ Architecture

<p align="center">
  <img src="assets/pgnsf_architecture.png" alt="PGNSF architecture" width="100%">
</p>
<p align="center"><sub><b>Figure 1.</b> PGNSF overview. (1) Raw ECG is turned into two representations, a spectrogram and HRV features. (2) Neural fusion: the backbone and the HRV branch are summed at the logit level. (3) Symbolic layer: LTN axioms on subject-relative cardiac change are enforced through a satisfaction loss optimized together with the cross-entropy.</sub></p>

```mermaid
flowchart LR
    A["Raw ECG<br/>1000 Hz"] --> B["Preprocessing<br/>↓360 Hz · HP 0.5 Hz · notch 50 Hz"]
    B --> C["R-peak detection<br/>NeuroKit2"]
    C --> D["60 s windows<br/>centered on R-peaks, step = 10 beats"]
    D --> E["STFT spectrogram<br/>(SE-ECG Net)"]
    D --> F["Raw waveform<br/>(CNN–BiLSTM)"]
    D --> G["~86 HRV features"]
    E & F --> H["Backbone f_CNN"]
    G --> I["HRV branch g_HRV"]
    H & I --> J(("+"))
    J --> K["p_high = softmax(z)₁"]
    K -. grounds .-> L["HighLoad(x)"]
    G --> M["δ vs. subject baseline<br/>(Training-1 rest)"]
    M --> N["Fuzzy predicates"]
    L & N --> O["Knowledge base 𝒦<br/>SatAgg"]
    O --> P["ℒ = ℒ_CE + λ(1 − SatAgg)"]
    K --> P

    classDef neural fill:#eaf2fc,stroke:#2a78d6,color:#111
    classDef sym fill:#fdf0e9,stroke:#eb6834,color:#111
    class E,F,H,I,J,K neural
    class L,M,N,O,P sym
```

---

## 🔶 The neuro-symbolic core

<p align="center">
  <img src="assets/neurosymbolic_layer.svg" alt="Neuro-symbolic layer of PGNSF" width="100%">
</p>

### Why neuro-symbolic?

Clinical guidelines on heart-rate variability already say **how the heart responds to mental demand**: heart rate rises, vagal modulation (RMSSD) falls, and sympathovagal balance (LF/HF) shifts. An end-to-end CNN has to rediscover these facts from 87 subjects, and it tends to *fingerprint individuals* instead of learning load.

PGNSF writes the knowledge down **as logic** and makes it **differentiable**, so it acts as a regularizer while the network trains. The relations between workload and HRV are continuous, probabilistic and subject-dependent, which is why they are written as **soft constraints** in a *Logic Tensor Network* and not as hard rules. The model is pushed toward physiologically plausible predictions but can still **learn exceptions**.

### 1 · Grounding the predicate on the network

The symbolic predicate is the network's own probability. This is what links the logic to the neural model:

$$
\mathrm{HighLoad}(x) \;=\; p_{\text{high}}(x) \;=\; \mathrm{softmax}\big(f_{\text{CNN}}(S) + g_{\text{HRV}}(h)\big)_1
$$

### 2 · Subject-relative physiological predicates

An absolute HRV value means different things for different people. What matters is the **change against each driver's own resting baseline** $h^b$, taken from the *Training-1* rest period:

$$
\delta_m(x) = h_m(x) - h^b_m,\qquad m \in \{\text{MeanNN},\ \text{RMSSD},\ \text{LF/HF}\}
$$

$$
\mathrm{HR\_up}(x)=\sigma(-k\,\delta_{\text{MeanNN}}),\quad
\mathrm{RMSSD\_down}(x)=\sigma(-k\,\delta_{\text{RMSSD}}),\quad
\mathrm{LFHF\_up}(x)=\sigma(k\,\delta_{\text{LF/HF}})
$$

HRV features are standardized inside each training fold, so $k = 2$ gives a soft transition at about **one standard deviation** of change. Deviations near zero give an uncertain truth value; larger deviations give a stronger one.

| Predicate | Physiology | Sign |
|---|---|:---:|
| `HR_up` | Higher heart rate under load, so the mean NN interval gets shorter | MeanNN ↓ |
| `RMSSD_down` | Parasympathetic (vagal) withdrawal | RMSSD ↓ |
| `LFHF_up` | Sympathovagal balance shifts toward sympathetic activity | LF/HF ↑ |

### 3 · Knowledge base

$$
\mathcal{K} = \Big\{\;
\forall x:\ \mathrm{HighLoad}(x)\rightarrow \mathrm{HR\_up}(x),\;\;
\forall x:\ \mathrm{HighLoad}(x)\rightarrow \mathrm{RMSSD\_down}(x),\;\;
\forall x:\ \mathrm{HighLoad}(x)\rightarrow \mathrm{LFHF\_up}(x)
\;\Big\}
$$

* **Implication:** Reichenbach, $I(a,b) = 1 - a + ab$
* **Universal quantifier:** p-mean error aggregator, $p = 2$
* **Aggregation:** $\mathrm{SatAgg}(\mathcal{K}) \in [0,1]$

### 4 · Joint objective

$$
\mathcal{L} \;=\; \mathcal{L}_{\text{CE}} \;+\; \lambda\,\big(1 - \mathrm{SatAgg}(\mathcal{K})\big),\qquad \lambda = 0.5,\; k = 2
$$

`HighLoad` is grounded in $p_{\text{high}}$, so the gradient of the satisfaction term flows back **through both the backbone and the HRV branch**. The constraints are a **training-time regularizer**, not a post-hoc rule applied at inference.

During training the knowledge base stays **only partly satisfied** (SatAgg ≈ 0.67–0.74, Fig. 2c). This is the intended soft-constraint behaviour: the data can overrule the rules.

<details>
<summary><b>📄 Minimal code (from <code>ltn_axioms.py</code>)</b></summary>

```python
import ltn, torch

Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach())          # I(a,b) = 1 - a + ab
Forall  = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=2), quantifier="f")

def axiom(antecedent, consequent):
    x = ltn.Variable("x", torch.stack([antecedent, consequent], 1), add_batch_dim=False)
    A = ltn.Predicate(func=lambda v: v[:, 0]); B = ltn.Predicate(func=lambda v: v[:, 1])
    return Forall(x, Implies(A(x), B(x))).value

# inside the training loop
p_high = torch.softmax(logits, dim=1)[:, 1]                  # HighLoad(x)
d = hrv - baseline                                           # subject-relative deviation
hr_up      = torch.sigmoid(-k * d[:, i_meannn])
rmssd_down = torch.sigmoid(-k * d[:, i_rmssd])
lfhf_up    = torch.sigmoid( k * d[:, i_lfhf])
sat  = torch.stack([axiom(p_high, t) for t in (hr_up, rmssd_down, lfhf_up)]).mean()
loss = ce + lam * (1 - sat)
```
</details>

<details>
<summary><b>🧪 Extended knowledge base in the code (beyond the paper)</b></summary>

`ltn_axioms.py` and `train_compare.py` also include experimental extensions, selected with environment variables:

| Variable | Values | Meaning |
|---|---|---|
| `NSA_KB` | `old` | **Paper KB:** the 3 forward axioms, unweighted |
| | `w` | Forward axioms, each weighted by its AUROC on the training fold, $w=\mathrm{clip}(2(\mathrm{AUROC}-0.5),0,1)$, so axioms the data refute are switched off |
| | `bi` | Forward axioms plus the **converse** axiom $\forall x:\ \bigwedge_i \mathrm{marker}_i(x) \rightarrow \mathrm{HighLoad}(x)$ |
| | `biw` *(code default)* | Converse axiom + weights |
| `NSA_REST=1` | | **Rest axiom** $\forall x \in \mathrm{Rest}:\ \neg\mathrm{HighLoad}(x)$ on *unlabeled* Training-1 windows |
| `NSA_LTN_WEIGHT` | float | λ (default 0.5) |
| `NSA_LTN_K` | float | k (default 2.0) |
| `NSA_LABEL_FRACTION` | (0,1] | Label-scarcity study: cross-entropy sees only a fraction of training subjects, while the axioms apply to all of them |

Why the converse axiom: with Reichenbach implication, $\partial I/\partial a = -(1-b) \le 0$, so the forward axioms alone can only **lower** $p_{\text{high}}$. The converse axiom lets agreeing physiological evidence **raise** it as well.

> ⚠️ **To reproduce the paper numbers, run with `NSA_KB=old`.**
</details>

---

## 📊 Results

<p align="center">
  <img src="assets/results_overview.png" alt="Results overview" width="100%">
</p>
<p align="center"><sub><b>Figure 2.</b> Over the 10 subject-independent folds: (a) mean ROC with ±1 std bands; (b) window-level AUROC for both backbones with and without the neuro-symbolic layer (+0.12 on both); (c) cross-entropy and knowledge-base satisfaction during training.</sub></p>

### Backbone vs. PGNSF

| Metric | SE-ECG Net | CNN–BiLSTM | *p* (SE / BiLSTM) |
|---|:---:|:---:|:---:|
| *Window-level* | | | |
| Accuracy (%) | 52.3 → **59.2** | 56.5 → **65.0** | 0.139 / **0.030** |
| AUROC | 0.53 → **0.65** | 0.60 → **0.72** | **0.024** / **0.003** |
| Macro-F1 | 0.51 → **0.58** | 0.56 → **0.64** | 0.130 / **0.031** |
| ECE ↓ | 0.37 → **0.30** | 0.40 → **0.31** | 0.216 / **0.043** |
| *Subject-level* | | | |
| Accuracy (%) | 50.6 → **64.1** | 57.4 → **64.1** | 0.063 / 0.303 |
| Macro-F1 (%) | 48.1 → **62.8** | 55.8 → **62.9** | **0.048** / 0.278 |
| AUROC | 0.573 → **0.714** | 0.593 → **0.693** | **0.041** / **0.046** |

The gain carries over to **two encoders with unrelated inductive biases** (time-frequency CNN vs. raw-waveform recurrent model). This supports the view that the benefit comes from the **injected physiological knowledge** and not from a particular input representation.

### Sensitivity to the symbolic hyperparameters (SE-ECG Net)

| | λ=0 (LTN off) | λ=0.25 | **λ=0.5, k=2 (ref.)** | λ=1.0 | k=1 | k=4 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Window AUROC | 0.657 | 0.682 | **0.655** | 0.681 | 0.663 | 0.656 |
| Subject AUROC | 0.680 | 0.699 | **0.714** | 0.708 | 0.673 | 0.659 |
| *p* vs. backbone | 0.033 | 0.008 | 0.024 | 0.008 | 0.020 | 0.033 |

Every configuration improves on the backbone, and none differs significantly from the reference (*p* ≥ 0.12). The chosen setting is an ordinary point on a **plateau**.

### Scope: a non-deep reference

On the same ~86 HRV features, folds and preprocessing, an ℓ2 logistic regression reaches **0.813** window AUROC (0.917 subject-level). Mature feature engineering is still the strongest predictor on this dataset. The contribution of PGNSF is **how much of that gap physiological knowledge closes for models that learn from the signal**: the window-level gap shrinks from 0.21 to 0.09. Learning from the signal remains worthwhile because it can see waveform morphology and can work with short windows and consumer sensors.

---

## 🔬 Evaluation protocol (leakage-free)

* **Dataset:** **AdVitam** (Meteier et al., 2023), *Exp2*: 87 subjects, 13,079 windows, fixed-base SAE L3 simulator, verbal secondary task (backward counting).
* The load manipulation is **between-subjects** (the label is constant within each participant), so window-level splits would let the model **identify the person** rather than the load.
* **`StratifiedGroupKFold` (10 folds), grouped by subject.** Train and test subjects are checked to be disjoint.
* Median imputation and standardization are **fitted on training subjects only**, separately for every fold.
* No validation-based model selection or early stopping. Fixed epochs, fixed seeds, deterministic cuDNN.
* **Nadeau–Bengio corrected resampled paired t-test** (k = 10, two-sided). AUROC is the primary endpoint.

---

## 📁 Repository structure

```
NeSy/
├── ecg_preprocessing.py      # ECG loading, resampling, filtering, R-peaks, windowing, STFT, HRV (NeuroKit2)
├── se_ecg_net.py             # SE-ECG Net backbone (2D CNN + Squeeze-and-Excitation)
├── cnn_bilstm_net.py         # CNN–BiLSTM backbone on the raw 1D waveform
├── nsa_ecg_net.py            # SE-ECG Net + HRV logit branch (neuro-symbolic wrapper)
├── nsa_cnn_bilstm_net.py     # CNN–BiLSTM + HRV logit branch
├── ltn_axioms.py             # 🔶 LTN knowledge base: predicates, axioms, satisfaction loss
├── train_compare.py          # Main experiment: backbone vs. PGNSF on identical folds
├── baseline_hrv.py           # Non-deep references (logistic regression, gradient boosting)
├── logreg_ltn.py             # Does the LTN term help a linear model too?
├── compute_satisfaction.py   # Post-hoc axiom satisfaction of every configuration
├── make_figures.py           # ROC, per-fold AUROC, loss/satisfaction, reliability diagrams
├── make_combined_figure.py   # Cross-backbone AUROC figure
└── make_ablation_table.py    # Factorial ablation (HRV-only / LTN-only / both)
```

---

## 🚀 Getting started

### 1. Environment

```bash
git clone https://github.com/guimme01/NeSy.git
cd NeSy
python -m venv .venv && source .venv/bin/activate
pip install torch numpy pandas scipy scikit-learn matplotlib neurokit2 LTNtorch
```

### 2. Data

Download the **AdVitam** dataset and place *Exp2* so that this path exists:

```
Exp2/Exp2/Raw/Physio/Txt/<SUBJECT>.txt
Exp2/Exp2/Raw/Physio/Txt/<SUBJECT>-markers.txt
```

The first run preprocesses all subjects and caches them in `processed_real_dataset_*subj_rawhrv_raw1d.pkl`. Later runs load the cache.

### 3. Train backbone vs. PGNSF

```bash
# Paper configuration (3 forward axioms, λ = 0.5, k = 2)
NSA_KB=old python train_compare.py seecg       # SE-ECG Net   vs SE-ECG Net + PGNSF
NSA_KB=old python train_compare.py cnnlstm     # CNN–BiLSTM   vs CNN–BiLSTM + PGNSF
```

Both models are trained on **the same folds, seeds and schedule**, then compared with the corrected paired test.

### 4. Ablations and analyses

```bash
# Factorial ablation: HRV branch only / LTN axioms only
python train_compare.py seecg hrv
python train_compare.py seecg ltn
python make_ablation_table.py

# Hyperparameter sensitivity
NSA_KB=old NSA_LTN_WEIGHT=1.0 python train_compare.py seecg
NSA_KB=old NSA_LTN_K=4       python train_compare.py seecg

# Non-deep references and post-hoc satisfaction
python baseline_hrv.py
python logreg_ltn.py
python compute_satisfaction.py
```

### 5. Figures

```bash
python make_figures.py seecg
python make_figures.py cnnlstm
python make_combined_figure.py
```

Quick self-tests for the modules: `python ltn_axioms.py`, `python nsa_ecg_net.py`.

---

## ⚠️ Limitations

* The HRV branch and the LTN objective are evaluated **jointly** in the paper. A full factorial ablation is left to future work (the scripts are included here).
* Absolute performance is modest under the strict subject-independent protocol, and lower than a logistic regression on the same HRV features.
* Results come from a **simulator** dataset. Other scenarios, secondary tasks and real-world recordings are still needed.

---

## 📚 Citation

```bibtex
@inproceedings{immediata2026pgnsf,
  title     = {Physiology-Guided Neuro-Symbolic Driver Monitoring},
  author    = {Immediata, Guido and Narducci, Fabio and Sica, Luigi Emanuele},
  booktitle = {1st Symposium on Neurosymbolic Artificial Intelligence for Healthcare (NeSy4H 2026)},
  address   = {Naples, Italy},
  year      = {2026}
}
```
<sub>Add the proceedings series, pages and DOI once available.</sub>

## 🙏 Acknowledgements

* SE-ECG Net: Shi et al., *Transportation Research Record*, 2024
* Logic Tensor Networks: Badreddine et al., *Artificial Intelligence*, 2022 ([LTNtorch](https://github.com/tommasocarraro/LTNtorch))
* AdVitam dataset: Meteier et al., *Data in Brief*, 2023
* NeuroKit2: Makowski et al., *Behavior Research Methods*, 2021

<div align="center"><sub>University of Salerno · Department of Computer Science</sub></div>
