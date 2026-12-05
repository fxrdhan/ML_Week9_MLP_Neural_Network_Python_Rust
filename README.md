# Machine Learning Week 9 — Multi-Layer Perceptron & Neural Network (Python + Rust)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fxrdhan/ML_Week9_MLP_Neural_Network_Python_Rust/blob/main/ML_Week9_MLP_Neural_Network_Python_Rust.ipynb)

Repositori pengerjaan **Machine Learning Week 9** (Telkom University — Dosen: Risman Adnan Mattotorang, Ph.D.): membongkar **Multi-Layer Perceptron (MLP)** dan **backpropagation** dari nol dengan Python (PyTorch & NumPy) dan Rust tanpa library eksternal, dilengkapi seluruh pengerjaan **Homework 1–6** secara bertahap per commit.

- **Notebook utama:** [`ML_Week9_MLP_Neural_Network_Python_Rust.ipynb`](ML_Week9_MLP_Neural_Network_Python_Rust.ipynb) (97 cell, seluruh output & grafik sudah dieksekusi)
- **Dataset:** 100% *offline* (Spiral, XOR, Moons, sintetis linear/sinus, dan `load_digits` 8×8 dari `scikit-learn`)

## Struktur Notebook

| Bagian | Isi |
| --- | --- |
| **Part 1 (Bagian 1–16)** | Setup & `cfg`, kerangka supervised learning, perceptron vs regresi logistik (XOR), evolusi basis function, forward pass & `NumpyMLP` backprop dari nol, dinamika training, trade-off generalisasi, studi kasus Digits 8×8, save/load, dan inference |
| **Part 2 (Bagian 17–21)** | Implementasi `rust_mlp` dari nol (`matrix.rs`, `data.rs`, `mlp.rs`, `main.rs`) tanpa dependency eksternal + unit test + parity test Rust vs Python |
| **Part 3 (Homework 1a–6)** | Pengerjaan lengkap 6 soal Homework (dipecah menjadi 7 tahap terverifikasi) |

## Ringkasan Hasil Pengerjaan Homework

| Tahap | Topik | Hasil Kunci | Commit |
| --- | --- | --- | --- |
| **HW 1a** | `d2l.ai` Bab 3: Linear & Softmax Regression (*from scratch* vs *concise*) | Parity Linear Reg `max \|Δloss\| = 0.00e+00`; Softmax Digits `max \|ΔW\| = 2.98e-07`, test acc **96.39%**; Softmax Spiral (linear) mentok di **60.00%** | `7213b8e` |
| **HW 1b** | `d2l.ai` Bab 4: MLP (*from scratch* & *concise*) vs `NumpyMLP` | Akurasi Spiral naik **60.00% → 98.89%** (Digits **96.67%**); parity apel-ke-apel `NumpyMLP` vs PyTorch di Digits `[64,32,10]`: `max \|ΔW\| = 3.33e-16`, test acc identik **96.39%** | `c444b88` |
| **HW 2** | `NumpyMLPReLU` & bagian `backward` yang diganti | Ganti 1 baris turunan aktivasi ke `(zs[i-1] > 0)`; gradient check vs `F.relu`: `max \|ΔdW\| = 2.78e-17`; Spiral acc **100.00%** (loss `0.0006`, ~30% lebih cepat dari Tanh) | `8163d0b` |
| **HW 3** | `NumpyMLPRegressor` (tanpa softmax + MSE) pada $y = \sin(x) + \epsilon$ | Gradient check vs `F.mse_loss`: `0.00e+00` (ReLU) & `8.33e-17` (Tanh); ReLU capai `MSE test = 0.0168`, `R² = 0.9618` (dekat *noise floor* $\sigma^2 = 0.0144$) + analisis interpolasi vs ekstrapolasi | `1fe3754` |
| **HW 4** | Sweep Learning Rate terbesar stabil (SGD, tanpa clipping) & efek Batch Size | Pada `batch=64`, LR terbesar stabil **`lr = 3.5`** (optimal `1.5`, test acc **100.00%**); batas LR stabil naik seiring batch membesar (`bs=8 → 0.5`, `16 → 1.0`, `32 → 1.5`, `64 → 3.5`, `128 → 3.0`) | `7118994` |
| **HW 5** | Trade-off Generalisasi Bagian 13 dengan `n = 600` titik latih | Model 256 neuron (`param/sampel`: `21.4 → 2.1`): error latih tertahan di **0.1000** (gagal menghafal 10% label salah), error data baru turun >3× (**`0.1930 → 0.0605`**); *early stopping* tekan lagi ke **`0.0385`** | `3abb926` |
| **HW 6** | Rust Challenge: Mini-Batch (`SplitMix64`) & $L_2$ Weight Decay di `rust_mlp` | **8/8 unit test Rust lulus**; parity Rust vs Python (`bs=64, wd=0.01`, 100 epoch / 2.300 update): `max \|Δloss\| = 1.33e-15`, `max \|ΔW\| = 1.57e-15`, prediksi **100.0%** identik (acc **97.22%**); `\|\|W\|\|_2` turun hampir setengahnya (`12.75 → 6.58`) | `27e3220` |

## Cara Menjalankan

### 1. Google Colab (Disarankan)
Klik tombol **Open In Colab** di bagian atas, lalu jalankan **Runtime → Run all** (CPU cukup; GPU T4 opsional).

### 2. Lokal (Python 3.12 + Rust)
```bash
git clone https://github.com/fxrdhan/ML_Week9_MLP_Neural_Network_Python_Rust.git
cd ML_Week9_MLP_Neural_Network_Python_Rust

uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch numpy pandas matplotlib seaborn scikit-learn ipykernel jupyter
```
Pastikan toolchain Rust (`rustc` dan `cargo`) terpasang untuk menjalankan **Part 2** dan **Homework 6**, lalu buka `ML_Week9_MLP_Neural_Network_Python_Rust.ipynb` menggunakan kernel `.venv`.
