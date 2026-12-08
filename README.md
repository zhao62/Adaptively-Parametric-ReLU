# Deep Residual Networks with Adaptively Parametric Rectifier Linear Units for Fault Diagnosis

*Minghang Zhao, Shisheng Zhong, Xuyun Fu, Baoping Tang, Shaojiang Dong, and Michael Pecht*  
*Harbin Institute of Technology, Chongqing University, Chongqing Jiaotong University, and University of Maryland*

[![DOI](https://img.shields.io/badge/DOI-10.1109%2FTIE.2020.2972458-blue)](https://doi.org/10.1109/TIE.2020.2972458)
[![Free PDF](https://img.shields.io/badge/PDF-Author's_Manuscript-brightgreen)](https://zhao62.github.io/Adaptively-Parametric-ReLU/ResNet-APReLU-for-Fault-Diagnosis.pdf)
[![Project Page](https://img.shields.io/badge/Website-Project_Page-informational)](https://zhao62.github.io/Adaptively-Parametric-ReLU/)
[![Journal](https://img.shields.io/badge/IEEE_TIE-2021-orange)](https://doi.org/10.1109/TIE.2020.2972458)
[![Google Scholar](https://img.shields.io/badge/Google_Scholar-Profile-4285F4)](https://scholar.google.com/citations?user=k82TzLwAAAAJ&hl=en)

---

### 📄 Free Full-Text Access (Author's Manuscript)

* **Download Free PDF:** **[ResNet-APReLU-for-Fault-Diagnosis.pdf](https://zhao62.github.io/Adaptively-Parametric-ReLU/ResNet-APReLU-for-Fault-Diagnosis.pdf)**
* **Publisher Version (Version of Record):** [IEEE Xplore](https://doi.org/10.1109/TIE.2020.2972458)

> *Copyright Notice: © 2020 IEEE. Personal use is permitted. Permission from IEEE must be obtained for all other uses, in any current or future media, including reprinting/republishing this material for advertising or promotional purposes, creating new collective works, for resale or redistribution to servers or lists, or reuse of any copyrighted component of this work in other works.*

---

## 💻 Code Implementation

The **Adaptively Parametric ReLU (APReLU)** is a dynamic activation function that performs signal-dependent nonlinear transformations for individual inputs. Although originally proposed for vibration-based fault diagnosis, it is a general drop-in module applicable to image classification, audio/speech processing, and time-series analytics:

* `ResNet_APReLU_Keras_Cifar10.py`: TensorFlow / Keras implementation of ResNet-APReLU applied to image classification (CIFAR-10).
* `ResNet_APReLU_TFLearn.py`: TensorFlow 1.0.1 / TFLearn 0.3.2 implementation of ResNet-APReLU.

<p align="center">
  <img src="Basic-idea-of-APReLU.png" alt="Basic idea of APReLU" width="80%">
</p>
<p align="center">
  <em>Core mechanism of APReLU: adaptively learning channel-wise slopes for each input sample.</em>
</p>

---

## 🔍 Research Problem: Fixed Nonlinearities Under Variable Operating Conditions

In deep learning-based **Prognostics and Health Management (PHM)**, vibration signals collected under the same health state often exhibit drastically different waveforms under varying rotational speeds and torsional loads, whereas signals from different fault modes may look similar across operating regimes. Conventional activation functions (Sigmoid, Tanh, ReLU, Leaky ReLU, and standard PReLU) apply **fixed** nonlinear transformations during inference regardless of the input sample.

<p align="center">
  <img src="fig1.png" alt="Fig. 1. Fixed vs. adaptive nonlinear transformations" width="65%">
</p>
<p align="center">
  <em>Fig. 1. (a) Classical deep neural networks apply identical nonlinear transformations; (b) ResNet-APReLU assigns signal-dependent nonlinear transformations to enhance feature separability.</em>
</p>

---

## ⚙️ Methodology Overview (APReLU & ResNet-APReLU)

<p align="center">
  <img src="fig3.png" alt="Fig. 3. Architecture of APReLU and ResNet-APReLU" width="85%">
</p>
<p align="center">
  <em>Fig. 3. (a) Adaptively Parametric Rectifier Linear Unit (APReLU), (b) residual building block with APReLU, and (c) overall ResNet-APReLU architecture.</em>
</p>

1. **Dual-Branch Positive/Negative Context Extraction:** Inside each **APReLU**, the input feature map splits into positive (`ReLU`) and negative (`min(x, 0)`) paths, compressed via Global Average Pooling (GAP) into compact 1D descriptors to mitigate impulse shift variations while preserving negative-feature cues.
2. **Input-Dependent Slope Estimation (`α`):** The concatenated descriptors pass through an embedded sub-network (`FC → BN → ReLU → FC → BN → Sigmoid`) to predict sample-specific, channel-wise negative slopes (`α ∈ (0, 1)`) for `y = max(x, 0) + α · min(x, 0)`.
3. **Drop-In Residual Integration:** Preserving exact input–output tensor dimensions, APReLU directly replaces standard ReLUs inside residual building blocks (`ResBlock`) while retaining identity shortcuts to stabilize optimization.

---

## 🌐 Key Findings & Cross-Disciplinary Relevance

Qualitative takeaways across variable-speed, variable-load, and noisy planetary gearbox evaluations as well as the public **PHM 2009 Challenge** dataset (see full paper for detailed experiments & t-SNE visualizations):
* **Sample-Specific Nonlinearity:** Learned slopes dynamically adapt to each individual input signal rather than relying on a single static constant at test time.
* **Identity Shortcut Synergy:** Combining APReLU with residual identity shortcuts resolves optimization difficulties in deeper architectures and tightens intra-class feature clusters.
* **Both Positive and Negative Context Matter:** Jointly leveraging global averages of both positive and negative feature branches yields stronger discriminative representations than using a single branch or direct averaging.

---

## 🔗 Related Work in Our Group (PHM & Intelligent Diagnostics)

* **CAAN (Ships and Offshore Structures, 2026):** *Control-aware affine network: a novel framework for reliable fault diagnosis of marine diesel engines in dynamic maneuvers* — [Project Page & Free PDF](https://zhao62.github.io/Control-Aware-Affine-Network/)
* **CA-DANN (Transactions of the Institute of Measurement and Control, 2026):** *Fault diagnosis of marine diesel engine via control-aware domain adversarial network: A control-diagnosis collaboration perspective* — [Project Page & Free PDF](https://zhao62.github.io/Control-Aware-Domain-Adversarial-Network/)
* **TSRF (Measurement, 2025):** *Thermodynamic Simulation-assisted Random Forest: Towards explainable fault diagnosis of combustion chamber components of marine diesel engines* — [Project Page & Free PDF](https://zhao62.github.io/Thermodynamic-Simulation-Assisted-Random-Forest/)
* **SDTL (Journal of Power Sources, 2025):** *Deep transfer learning enabled online state-of-health estimation of lithium-ion batteries under small samples across different cathode materials, ambient temperature and charge-discharge protocols* — [Project Page & Free PDF](https://zhao62.github.io/SDTL-Battery-SOH/)
* **BMSFormer (Energy, 2024):** *BMSFormer: An efficient deep learning model for online state-of-health estimation of lithium-ion batteries under high-frequency early SOC data with strong correlated single health indicator* — [Project Page & Free PDF](https://zhao62.github.io/BMSFormer/)
* **RWE (IEEE TIM, 2022):** *Data Augmentation via Randomized Wavelet Expansion and Its Application in Few-Shot Fault Diagnosis of Aviation Hydraulic Pumps* — [Project Page & Free PDF](https://zhao62.github.io/Randomized-Wavelet-Expansion/)

---

## 📝 Citation

If you find this code or paper helpful for your research, please consider citing:

```bibtex
@article{zhao2021aprelu,
  title={Deep Residual Networks With Adaptively Parametric Rectifier Linear Units for Fault Diagnosis},
  author={Zhao, Minghang and Zhong, Shisheng and Fu, Xuyun and Tang, Baoping and Dong, Shaojiang and Pecht, Michael},
  journal={IEEE Transactions on Industrial Electronics},
  volume={68},
  number={3},
  pages={2587--2597},
  year={2021},
  publisher={IEEE},
  doi={10.1109/TIE.2020.2972458}
}
```

---

## 📬 Contact

For academic inquiries or full-text PDF requests for personal, non-commercial academic use, please feel free to contact the corresponding author: Minghang Zhao (`zhaomh@hit.edu.cn`). I am always happy to share a personal copy.

* **Google Scholar:** [Minghang Zhao's Google Scholar](https://scholar.google.com/citations?user=k82TzLwAAAAJ&hl=en)

---

**Topics:** `Activation Function` · `APReLU` · `Deep Residual Networks` · `Fault Diagnosis` · `Vibration Signal` · `Planetary Gearbox` · `PHM` · `TensorFlow` · `Keras`
