# Perbandingan Lintas Eksperimen — e1–e4

Ringkasan angka **validation 2026** (`n=4.247` city-days) dan **OOD karhutla**
(`n=4.774` city-days) untuk membandingkan model dan tahap fitur. Detail per
eksperimen ada di `experiment<k>/laporan.md`.

---

## 1. Snapshot

| Eksperimen | Fitur | Model tunggal terbaik | MAE | Ensemble terbaik | MAE | Status |
|---|---|---:|---:|---|---:|---|
| e1 | 11 (base) | Random Forest | 3,84 | Avg | **3,83** | lengkap |
| e2 | 18 (+lag) | Random Forest | 3,78 | Avg | **3,75** | lengkap |
| e3 | 27 (+temp) | XGBoost | 3,25 | Avg | **3,21** | ringkasan baru |
| e4 | 35 (+ctx) | XGBoost | 3,21 | Avg | **3,19** | lengkap |

Bacaan cepat:

- Lompatan terbesar terjadi di **e2 → e3** (fitur rolling + hourly malam): MAE terbaik `3,78 → 3,25`.
- **e3 → e4** hanya perbaikan tipis (target encoding + kalender): `3,25 → 3,21`.
- **Ensemble Avg** konsisten terbaik di e1–e4.

---

## 2. MAE per Model

| Model | e1 | e2 | e3 | e4 |
|---|---:|---:|---:|---:|
| Ridge | 4,02 | 3,85 | 3,32 | 3,29 |
| Random Forest | **3,84** | **3,78** | 3,26 | 3,22 |
| XGBoost | 3,86 | 3,79 | **3,25** | **3,21** |
| xRFM | 3,92 | 3,82 | 3,29 | 3,29 |
| Persistence | 4,23 | 4,23 | 4,23 | 4,23 |

## 3. RMSE per Model

| Model | e1 | e2 | e3 | e4 |
|---|---:|---:|---:|---:|
| Ridge | 6,08 | 5,84 | 5,06 | 5,04 |
| Random Forest | **5,97** | 5,85 | 5,07 | 5,00 |
| XGBoost | 5,98 | 5,86 | 5,01 | **4,94** |
| xRFM | 6,05 | 5,85 | **5,03** | 5,00 |
| Persistence | 6,58 | 6,58 | 6,58 | 6,58 |

## 4. R² per Model

| Model | e1 | e2 | e3 | e4 |
|---|---:|---:|---:|---:|
| Ridge | 0,867 | 0,877 | 0,908 | 0,909 |
| Random Forest | **0,872** | 0,877 | 0,908 | 0,910 |
| XGBoost | 0,871 | 0,876 | 0,910 | **0,912** |
| xRFM | 0,868 | 0,877 | 0,909 | 0,910 |
| Persistence | 0,844 | 0,844 | 0,844 | 0,844 |

---

## 5. Ensemble (OOF)

Format sel: **MAE / RMSE / R²**.

| Eksperimen | Avg | Blend | Stack |
|---|---|---|---|
| e1 | **3,83 / 5,88 / 0,876** | 3,83 / 5,90 / 0,875 | 3,94 / 6,11 / 0,866 |
| e2 | **3,75 / 5,76 / 0,881** | 3,76 / 5,77 / 0,880 | 3,79 / 5,83 / 0,878 |
| e3 | **3,21 / 4,94 / 0,912** | 3,22 / 4,96 / 0,912 | 3,22 / 4,97 / 0,911 |
| e4 | **3,19 / 4,90 / 0,914** | 3,20 / 4,91 / 0,913 | 3,20 / 4,92 / 0,913 |

- `Avg` = rata-rata empat model; `Blend` = bobot Optuna dari OOF walk-forward; `Stack` = Ridge meta-learner.
- Di e1–e4, `Avg` mengungguli model tunggal terbaik (`-0,01`, `-0,03`, `-0,04`, `-0,02` MAE).

---

## 6. Margin vs Persistence

Baseline persistence: MAE `4,23` · RMSE `6,58` · R² `0,844`.

| Eksperimen | Model tunggal terbaik | Margin | Ensemble terbaik | Margin |
|---|---|---:|---|---:|
| e1 | Random Forest `3,84` | `-9,2%` | Avg `3,83` | `-9,5%` |
| e2 | Random Forest `3,78` | `-10,6%` | Avg `3,75` | `-11,3%` |
| e3 | XGBoost `3,25` | `-23,2%` | Avg `3,21` | `-24,1%` |
| e4 | XGBoost `3,21` | `-24,1%` | Avg `3,19` | `-24,6%` |

---

## 7. OOD Karhutla

Blok **OOD**: target `2026-06-15`–`2026-11-15`, tidak dipakai saat training/tuning,
memuat lonjakan karhutla (max `1.228 µg/m³`). Angka di bawah adalah **MAE**.

| Model | e1 | e2 | e3 | e4 |
|---|---:|---:|---:|---:|
| Persistence | 9,49 | 9,49 | 9,49 | 9,49 |
| **Ridge** | 9,30 | **9,17** | **9,24** | **9,26** |
| Random Forest | 13,42 | 12,93 | 12,22 | 12,18 |
| XGBoost | 13,10 | 12,75 | 12,13 | 12,13 |
| xRFM | 15,33 | 14,80 | 14,19 | 14,62 |
| Ensemble Avg | 12,14 | 11,67 | 11,61 | 11,70 |
| Ensemble Blend | 11,91 | 10,71 | 10,75 | 10,88 |
| Ensemble Stack | 11,16 | 9,92 | 10,63 | 10,76 |

Temuan:

- **Ridge mengalahkan persistence di e1–e4** (`9,30`/`9,17`/`9,24`/`9,26` vs `9,49`),
  margin hanya `2,0%–3,4%`.
- Model nonlinear jatuh di OOD. XGBoost paling tahan
  (`13,10 → 12,75 → 12,13 → 12,13`), diikuti RF
  (`13,42 → 12,93 → 12,22 → 12,18`); xRFM paling buruk
  (`15,33 → 14,80 → 14,19 → 14,62`).
- **Ensemble tidak memperbaiki drift.** Semua varian kalah dari Ridge; `Stack`
  adalah ensemble terbaik tetapi masih di atas persistence (`11,16`, `9,92`,
  `10,63`, `10,76` vs `9,49`). Bobot/meta-learner dilatih pada OOF in-distribution,
  sehingga tetap mengandalkan model nonlinear yang gagal ekstrapolasi.
- **e3 → e4 nyaris tidak berubah**: XGBoost `12,13` keduanya, RF `12,22 → 12,18`;
  fitur context e4 tidak membantu kondisi OOD.

Sumber: `experiments/OOD/ood_benchmark.ipynb`. e1–e4 sudah lengkap (model + ensemble).

### Apakah MAE ~10 dapat diterima?

Distribusi target OOD: mean `40,56`, median `22,36`, p95 `100,54`, max `1.228,37`;
`244` baris (`5,1%`) ≥100. Bulan terberat adalah Oktober (mean `69,68`), jadi
"mean mendekati 100" berlaku di puncak/ekor, bukan seluruh blok.

- Relatif terhadap mean OOD, MAE `9,17–9,30` setara `22,6%–22,9%`; jika memakai
  mean Oktober `69,68`, sekitar `13%`. Untuk PM2.5 yang sangat skewed, angka ini
  tidak besar secara absolut.
- Tetapi **skill terhadap persistence tipis**: persistence `9,49`, Ridge e1–e4
  hanya `2,0%–3,4%` lebih baik. Model hampir tidak menambah informasi dibanding
  "nilai kemarin".
- **RMSE jauh di atas MAE** (Ridge e1–e4 `28,30`/`27,74`/`33,56`/`33,91` pada run
  lokal) → error didominasi lonjakan ekstrem, bukan error harian biasa.
- **R² Ridge e1/e2 `0,865`/`0,871` di atas persistence `0,856`**, tetapi e3/e4
  `0,811`/`0,807` justru di bawahnya (run lokal) — error kuadratik di ekor lebih
  buruk.
- Segmen `≥100` adalah masalah utama: persistence MAE `66,21`; RMSE model
  nonlinear di run OOD sebelumnya `60–75`, menunjukkan ekstrapolasi ekstrem
  masih buruk.

Kesimpulan: MAE ~10 **bisa diterima sebagai error harian kasar**, tetapi
**belum cukup untuk klaim skill prediksi karhutla**. Untuk early warning,
laporkan juga MAE segmen `≥100`, RMSE, bias, dan skill score
`1 - MAE_model / MAE_persistence`.

---

## 8. Catatan

- **Sumber angka**: e1 dari output notebook e1; e2 dari run cuML; e3 dari ringkasan run terbaru (backend tidak tercatat); e4 dari run cuML terbaru. Perbandingan antar eksperimen tidak sepenuhnya *apples-to-apples*.
- **e1 dijalankan ulang** dengan definisi 11 fitur yang menyertakan `pm2_5_mean`; angka e1 di laporan ini berasal dari run tersebut.
- Angka bisa bergeser walau `random_state=42` karena hyperparameter Optuna, backend, versi library, dan urutan reduksi float paralel dapat berbeda.
- **OOD**: e2 Random Forest di tabel OOD `12,93`, berbeda dari branch `e2-ood` (`12,49`) karena versi scikit-learn dan model RF yang tersimpan berbeda.
- **e1** model dan ensemble sudah tersedia (`ensemble_e1.pkl`).
- **e4** ensemble sudah tersedia (`ensemble_e4.pkl`); `best_rf_model_e4.pkl` ~335 MB tetap di-`.gitignore`.
- Detail segmen `≥100 µg/m³`, permutation importance, dan parameter Optuna tetap ada di laporan masing-masing eksperimen.
