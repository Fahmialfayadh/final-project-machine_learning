# Perbandingan Lintas Eksperimen — e1–e4

Ringkasan angka **validation 2026** (`n=4.247` city-days) dan **OOD karhutla**
(`n=4.774` city-days) untuk membandingkan model dan tahap fitur. Detail per
eksperimen ada di `experiment<k>/laporan.md`.

---

## 1. Snapshot

| Eksperimen | Fitur | Model tunggal terbaik | MAE | Ensemble terbaik | MAE | Status |
|---|---|---:|---:|---|---:|---|
| e1 | 11 (base) | — | — | — | — | belum ada model |
| e2 | 18 (+lag) | Random Forest | 3,78 | Avg | **3,75** | lengkap |
| e3 | 27 (+temp) | XGBoost | 3,25 | Avg | **3,21** | ringkasan baru |
| e4 | 35 (+ctx) | XGBoost | **3,21** | — | — | ensemble pending |

Bacaan cepat:

- Lompatan terbesar terjadi di **e2 → e3** (fitur rolling + hourly malam): MAE terbaik `3,78 → 3,25`.
- **e3 → e4** hanya perbaikan tipis (target encoding + kalender): `3,25 → 3,21`.
- **Ensemble Avg** konsisten terbaik di e2 dan e3; e4 belum dijalankan.

---

## 2. MAE per Model

| Model | e1 | e2 | e3 | e4 |
|---|---:|---:|---:|---:|
| Ridge | — | 3,85 | 3,32 | 3,29 |
| Random Forest | — | **3,78** | 3,26 | 3,24 |
| XGBoost | — | 3,79 | **3,25** | **3,21** |
| xRFM | — | 3,82 | 3,29 | 3,31 |
| Persistence | — | 4,23 | 4,23 | 4,23 |

## 3. RMSE per Model

| Model | e1 | e2 | e3 | e4 |
|---|---:|---:|---:|---:|
| Ridge | — | 5,84 | 5,06 | 5,04 |
| Random Forest | — | 5,85 | 5,07 | 5,02 |
| XGBoost | — | 5,86 | 5,01 | **4,93** |
| xRFM | — | 5,85 | **5,03** | 5,05 |
| Persistence | — | 6,58 | 6,58 | 6,58 |

## 4. R² per Model

| Model | e1 | e2 | e3 | e4 |
|---|---:|---:|---:|---:|
| Ridge | — | 0,877 | 0,908 | 0,909 |
| Random Forest | — | 0,877 | 0,908 | 0,909 |
| XGBoost | — | 0,876 | 0,910 | **0,912** |
| xRFM | — | 0,877 | 0,909 | 0,909 |
| Persistence | — | 0,844 | 0,844 | 0,844 |

---

## 5. Ensemble (OOF)

Format sel: **MAE / RMSE / R²**.

| Eksperimen | Avg | Blend | Stack |
|---|---|---|---|
| e2 | **3,75 / 5,76 / 0,881** | 3,76 / 5,77 / 0,880 | 3,79 / 5,83 / 0,878 |
| e3 | **3,21 / 4,94 / 0,912** | 3,22 / 4,96 / 0,912 | 3,22 / 4,97 / 0,911 |
| e4 | — | — | — |

- `Avg` = rata-rata empat model; `Blend` = bobot Optuna dari OOF walk-forward; `Stack` = Ridge meta-learner.
- Di e2 dan e3, `Avg` mengungguli model tunggal terbaik (`-0,03` dan `-0,04` MAE).

---

## 6. Margin vs Persistence

Baseline persistence: MAE `4,23` · RMSE `6,58` · R² `0,844`.

| Eksperimen | Model tunggal terbaik | Margin | Ensemble terbaik | Margin |
|---|---|---:|---|---:|
| e2 | Random Forest `3,78` | `-10,6%` | Avg `3,75` | `-11,3%` |
| e3 | XGBoost `3,25` | `-23,2%` | Avg `3,21` | `-24,1%` |
| e4 | XGBoost `3,21` | `-24,1%` | — | — |

---

## 7. OOD Karhutla

Blok **OOD**: target `2026-06-15`–`2026-11-15`, tidak dipakai saat training/tuning,
memuat lonjakan karhutla (max `1.228 µg/m³`). Angka di bawah adalah **MAE**.

| Model | e2 | e3 | e4 |
|---|---:|---:|---:|
| Persistence | 9,49 | 9,49 | 9,49 |
| **Ridge** | **9,17** | **9,24** | **9,26** |
| Random Forest | 12,93 | 12,22 | — |
| XGBoost | 12,75 | 12,13 | 12,13 |
| xRFM | 14,80 | 14,19 | 14,62 |
| Ensemble Avg | 11,67 | 11,61 | — |
| Ensemble Blend | 10,71 | 10,75 | — |
| Ensemble Stack | 9,92 | 10,63 | — |

Temuan:

- **Ridge satu-satunya model yang mengalahkan persistence** di semua eksperimen
  (`9,17`/`9,24`/`9,26` vs `9,49`), dengan margin hanya `2,4%–3,4%`.
- Model nonlinear jatuh di OOD. XGBoost paling tahan di antara mereka
  (`12,75 → 12,13 → 12,13`); xRFM paling buruk (`14,19–14,80`).
- **Ensemble tidak memperbaiki drift.** Semua varian kalah dari Ridge; `Stack`
  adalah ensemble terbaik tetapi masih di atas persistence (`9,92` dan `10,63`
  vs `9,49`). Bobot/meta-learner dilatih pada OOF in-distribution, sehingga
  tetap mengandalkan model nonlinear yang gagal ekstrapolasi.
- **e3 → e4 nyaris tidak berubah** untuk XGBoost (`12,13` keduanya); fitur
  context e4 tidak membantu kondisi OOD.

Sumber: `experiments/OOD/ood_benchmark.ipynb`. e4 belum punya RF dan ensemble.

---

## 8. Catatan

- **Sumber angka**: e2 dari run cuML; e3 dari ringkasan run terbaru (backend tidak tercatat); e4 dari run scikit-learn CPU. Perbandingan antar eksperimen tidak sepenuhnya *apples-to-apples*.
- Angka bisa bergeser walau `random_state=42` karena hyperparameter Optuna, backend, versi library, dan urutan reduksi float paralel dapat berbeda.
- **OOD**: e2 Random Forest di tabel OOD `12,93`, berbeda dari branch `e2-ood` (`12,49`) karena versi scikit-learn dan model RF yang tersimpan berbeda.
- **e1** belum punya model; notebook-nya masih template data → split.
- **e4** belum punya hasil ensemble; `ensemble_e4.pkl` baru terbentuk setelah notebook dijalankan ulang.
- Detail segmen `≥100 µg/m³`, permutation importance, dan parameter Optuna tetap ada di laporan masing-masing eksperimen.
