# Step-by-Step Diffusion (Code)

This repository contains a clean, didactic implementation of diffusion-model training and sampling, following the logic in **“Step-by-Step Diffusion: An Elementary Tutorial” by Preetum Nakkiran, Arwen Bradley, Hattie Zhou, and Madhu Advani**. The goal is to mirror the math → algorithm mapping in the PDF and make it easy to run the DDPM-like and DDIM-like procedures described there. 

---

## 1. What’s in here?

This repo walks through the same conceptual path as the tutorial:

1. **Forward diffusion**  
   - Implements the variance-exploding forward process  
   - \(x_{t+\Delta t} = x_t + \mathcal{N}(0, \sigma_q^2 \Delta t)\)  
   - Matches Sec. 1–2 of the PDF. :contentReference[oaicite:1]{index=1}

2. **Denoising regression objective**  
   - Train a network \(f_\theta(x_{t+\Delta t}, t+\Delta t)\) to predict the *less noised* point \(x_t\)  
   - This is exactly the “learn the conditional mean by regression” step. (Eq. (14) in the PDF.) :contentReference[oaicite:2]{index=2}

3. **Stochastic reverse sampler (DDPM-like)**  
   - Sampling step:  
     \[
     \hat x_{t-\Delta t} \leftarrow \mu_{t-\Delta t}(x_t) + \mathcal{N}(0, \sigma_q^2 \Delta t)
     \]
   - This is Pseudocode 2 in the tutorial. :contentReference[oaicite:3]{index=3}

4. **Deterministic reverse sampler (DDIM-like)**  
   - Sampling step:
     \[
     \hat x_{t-\Delta t} \leftarrow x_t + \lambda\big(\mu_{t-\Delta t}(x_t) - x_t\big)
     \]
   - This is Pseudocode 3 in the tutorial. :contentReference[oaicite:4]{index=4}

5. **Hooks for extensions**  
   - Predicting \(x_0\) (variance reduction)  
   - Changing noise schedules  
   - Flow-matching style vector fields (Sec. 4) later on :contentReference[oaicite:5]{index=5}

---

## 2. Repo structure (suggested)

```text
.
├── README.md
├── requirements.txt
├── tutorial_pdf/               # optional: put the PDF here
│   └── step-by-step-diffusion.pdf
├── data/
│   └── ...                      # your dataset (e.g. MNIST, CIFAR, toy 2D)
├── diffusion/
│   ├── __init__.py
│   ├── schedules.py             # σ_t, step grid, time sampling
│   ├── forward.py               # forward/noising process
│   ├── models.py                # UNet/MLP denoiser f_θ
│   ├── losses.py                # denoising regression (Eq. 14)
│   ├── sampler_ddpm.py          # Pseudocode 2
│   └── sampler_ddim.py          # Pseudocode 3
├── train.py                     # trains f_θ across random t
└── sample.py                    # runs DDPM or DDIM to generate samples
