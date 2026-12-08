# Perbandingan Lintas Eksperimen — e1–e5

Ringkasan angka **validation 2026** (`n=4.247` city-days) dan **OOD karhutla**
(`n=4.774` city-days) untuk membandingkan model dan tahap fitur. Detail per
eksperimen ada di `experiment<k>/laporan.md`.

e5 bukan tahap fitur berikutnya, melainkan eksperimen representasi: targetnya
perubahan `y(t+1) - y(t)`, bukan level absolut. Angka val e5 karena itu tidak
sepenuhnya *apples-to-apples* dengan e1–e4. Kolom `e5 last*` tetap
disandingkan di tabel 2–7; tanda bintang menandai target yang berbeda.
Pembahasan mekanisme ada di bagian 8.

---

## 1. Snapshot

| Eksperimen | Fitur | Model tunggal terbaik | MAE | Ensemble terbaik | MAE | Status |
|---|---|---:|---:|---|---:|---|
| e1 | 11 (base) | Random Forest | 3,84 | Avg | **3,83** | lengkap |
| e2 | 18 (+lag) | Random Forest | 3,78 | Avg | **3,75** | lengkap |
| e3 | 27 (+temp) | XGBoost | 3,25 | Avg | **3,21** | ringkasan baru |
| e4 | 35 (+ctx) | XGBoost | 3,21 | Avg | **3,19** | lengkap |
| e5 | 34 (anchored) | XGBoost | 3,29 | Avg | 3,31 | representasi residual |

Baris e5 memakai target dan fitur yang berbeda; angka val-nya tidak
apples-to-apples dengan e1–e4. Keunggulan e5 baru terlihat di OOD (§7).

Bacaan cepat:

- Lompatan terbesar terjadi di **e2 → e3** (fitur rolling + hourly malam): MAE terbaik `3,78 → 3,25`.
- **e3 → e4** hanya perbaikan tipis (target encoding + kalender): `3,25 → 3,21`.
- **Ensemble Avg** konsisten terbaik di e1–e4.
- **e5 bukan lanjutan fitur.** Val sedikit lebih buruk (`3,29–3,38` vs `abs` `3,20–3,31`), tetapi OOD turun ke `8,49` vs persistence `9,49`. e5 `last` mengisi kolom terakhir tabel 2–7.

---

## 2. MAE per Model

| Model | e1 | e2 | e3 | e4 | e5 last* |
|---|---:|---:|---:|---:|---:|
| Ridge | 4,02 | 3,85 | 3,32 | 3,29 | 3,38 |
| Random Forest | **3,84** | **3,78** | 3,26 | 3,22 | 3,36 |
| XGBoost | 3,86 | 3,79 | **3,25** | **3,21** | **3,29** |
| xRFM | 3,92 | 3,82 | 3,29 | 3,29 | 3,36 |
| Persistence | 4,23 | 4,23 | 4,23 | 4,23 | 4,23 |

## 3. RMSE per Model

| Model | e1 | e2 | e3 | e4 | e5 last* |
|---|---:|---:|---:|---:|---:|
| Ridge | 6,08 | 5,84 | 5,06 | 5,04 | 5,21 |
| Random Forest | **5,97** | 5,85 | 5,07 | 5,00 | 5,25 |
| XGBoost | 5,98 | 5,86 | 5,01 | **4,94** | **5,13** |
| xRFM | 6,05 | 5,85 | **5,03** | 5,00 | 5,28 |
| Persistence | 6,58 | 6,58 | 6,58 | 6,58 | 6,58 |

## 4. R² per Model

| Model | e1 | e2 | e3 | e4 | e5 last* |
|---|---:|---:|---:|---:|---:|
| Ridge | 0,867 | 0,877 | 0,908 | 0,909 | 0,902 |
| Random Forest | **0,872** | 0,877 | 0,908 | 0,910 | 0,901 |
| XGBoost | 0,871 | 0,876 | 0,910 | **0,912** | **0,906** |
| xRFM | 0,868 | 0,877 | 0,909 | 0,910 | 0,900 |
| Persistence | 0,844 | 0,844 | 0,844 | 0,844 | 0,844 |

`*` `e5 last` = arm final target perubahan; angka val tidak sepenuhnya
*apples-to-apples*. Keunggulan e5 di OOD (§7).

---

## 5. Ensemble (OOF)

Format sel: **MAE / RMSE / R²**.

| Eksperimen | Avg | Blend | Stack |
|---|---|---|---|
| e1 | **3,83 / 5,88 / 0,876** | 3,83 / 5,90 / 0,875 | 3,94 / 6,11 / 0,866 |
| e2 | **3,75 / 5,76 / 0,881** | 3,76 / 5,77 / 0,880 | 3,79 / 5,83 / 0,878 |
| e3 | **3,21 / 4,94 / 0,912** | 3,22 / 4,96 / 0,912 | 3,22 / 4,97 / 0,911 |
| e4 | **3,19 / 4,90 / 0,914** | 3,20 / 4,91 / 0,913 | 3,20 / 4,92 / 0,913 |
| e5 last* | 3,31 / 5,14 / 0,905 | — | — |

- `Avg` = rata-rata empat model; `Blend` = bobot Optuna dari OOF walk-forward; `Stack` = Ridge meta-learner.
- Di e1–e4, `Avg` mengungguli model tunggal terbaik (`-0,01`, `-0,03`, `-0,04`, `-0,02` MAE).
- e5 hanya memakai `Avg`; `Blend`/`Stack` tidak dihitung.

---

## 6. Margin vs Persistence

Baseline persistence: MAE `4,23` · RMSE `6,58` · R² `0,844`.

| Eksperimen | Model tunggal terbaik | Margin | Ensemble terbaik | Margin |
|---|---|---:|---|---:|
| e1 | Random Forest `3,84` | `-9,2%` | Avg `3,83` | `-9,5%` |
| e2 | Random Forest `3,78` | `-10,6%` | Avg `3,75` | `-11,3%` |
| e3 | XGBoost `3,25` | `-23,2%` | Avg `3,21` | `-24,1%` |
| e4 | XGBoost `3,21` | `-24,1%` | Avg `3,19` | `-24,6%` |
| e5 last* | XGBoost `3,29` | `-22,3%` | Avg `3,31` | `-21,9%` |

Margin val e5 lebih kecil dari e4; keunggulan e5 muncul saat level shift OOD
(§7), bukan pada validation in-distribution.

---

## 7. OOD Karhutla

Blok **OOD**: target `2026-06-15`–`2026-11-15`, tidak dipakai saat training/tuning,
memuat lonjakan karhutla (max `1.228 µg/m³`). Angka di bawah adalah **MAE**.

| Model | e1 | e2 | e3 | e4 | e5 `last` |
|---|---:|---:|---:|---:|---:|
| Persistence | 9,49 | 9,49 | 9,49 | 9,49 | 9,49 |
| **Ridge** | 9,30 | **9,17** | **9,24** | **9,26** | 9,50 |
| Random Forest | 13,42 | 12,93 | 12,22 | 12,18 | **8,57** |
| XGBoost | 13,10 | 12,75 | 12,13 | 12,13 | **8,51** |
| xRFM | 15,33 | 14,80 | 14,19 | 14,62 | **8,58** |
| Ensemble Avg | 12,14 | 11,67 | 11,61 | 11,70 | **8,49** |
| Ensemble Blend | 11,91 | 10,71 | 10,75 | 10,88 | — |
| Ensemble Stack | 11,16 | 9,92 | 10,63 | 10,76 | — |

e5 hanya memakai simple average; blend dan stack tidak dihitung.

### 7.1 e5 vs e1–e4 — sisi langsung

Diurutkan berdasarkan OOD MAE. Kolom val e5 memakai target perubahan, jadi
bukan perbandingan mutlak; yang menunjukkan keunggulan adalah OOD.

| Arm | Val MAE | OOD MAE | OOD skill vs persistence |
|---|---:|---:|---:|
| e5 `last` Avg | 3,31 | **8,49** | **+10,5%** |
| e5 `last` XGBoost | 3,29 | **8,51** | **+10,3%** |
| e5 `last` Random Forest | 3,36 | **8,57** | **+9,7%** |
| e5 `last` xRFM | 3,36 | **8,58** | **+9,6%** |
| e4 Ridge | 3,29 | 9,26 | +2,4% |
| Persistence | 4,23 | 9,49 | 0,0% |
| e5 `last` Ridge | 3,38 | 9,50 | -0,1% |
| e4 XGBoost | 3,21 | 12,13 | -27,8% |

Temuan:

- **e5 `last` mengalahkan persistence dan seluruh e1–e4 secara agregat.** Simple average `8,49`;
  XGBoost `8,51`, RF `8,57`, xRFM `8,58`. Ridge `last` tetap `9,50`.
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

Sumber: `experiments/OOD/ood_benchmark.ipynb`; detail e5 di
`experiments/experiment5/laporan.md`. e1–e5 sudah lengkap (model + ensemble;
e5 hanya simple average).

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

e5 `last` menurunkan MAE agregat ke `8,49` (skill `10,5%` vs persistence),
tetapi segmen `≥100` tetap setara persistence (`66,19`). Peningkatan agregat
berasal dari mencegah error ekstrem, bukan dari prediksi magnitudo ekstrem.

Kesimpulan: MAE ~10 pada e1–e4 **bisa diterima sebagai error harian kasar**,
tetapi **belum cukup untuk klaim skill prediksi karhutla**. Dengan e5, skill
agregat naik ke `10,5%`, tetapi keterbatasan segmen ekstrem tetap. Untuk early
warning, laporkan juga MAE segmen `≥100`, RMSE, bias, dan skill score
`1 - MAE_model / MAE_persistence`.

---

## 8. e5 — Local-level anchor

e5 mengganti target dari level absolut menjadi perubahan:

$$
r(t+1) = y(t+1) - y(t), \qquad \hat{y}(t+1) = y(t) + \hat{r}(t+1)
$$

Fitur level PM2.5 dan co-pollutant diekspresikan relatif terhadap level lokal;
`city_target_enc` diganti `city_scale`, yaitu rata-rata `|y(t+1) - y(t)|` per
kota pada train. Hyperparameter e4 dibekukan; tidak ada tuning ulang.

| Model | `abs` val | `last` val | `abs` OOD | `last` OOD |
|---|---:|---:|---:|---:|
| Ridge | 3,29 | 3,38 | 9,26 | 9,50 |
| Random Forest | 3,22 | 3,36 | 12,13 | **8,57** |
| XGBoost | 3,22 | 3,29 | 12,11 | **8,51** |
| xRFM | 3,31 | 3,36 | 13,90 | **8,58** |
| Simple average | 3,20 | 3,31 | 11,54 | **8,49** |
| Persistence | 4,23 | 4,23 | 9,49 | 9,49 |

- **Val:** `last` lebih buruk `0,05–0,14` MAE dari `abs`. Level absolut masih
  mudah diprediksi saat distribusi belum bergeser.
- **OOD:** `last` average `8,49`, lebih baik `1,00` (`-10,5%`) dari persistence
  dan `0,77` dari e4 terbaik (Ridge `9,26`). XGBoost `8,51`, RF `8,57`,
  xRFM `8,58`; Ridge `last` tidak membaik (`9,50`).
- **Bootstrap:** `last` average − persistence `−1,00` [`−1,21`; `−0,79`];
  `last` average − `abs` `−3,05` [`−4,92`; `−0,80`]. Ridge tidak signifikan.
- **Mekanisme:** bias `abs` RF `+7,92` vs `last` `+1,26`; slope `1,89` vs
  `0,96`; prediksi RF di atas target maksimum train `0%` vs `1,1%`. Gain
  berasal dari segmen ekstrem dan periode `established` (MAE `20,75 → 13,26`);
  `transition` hampir tetap (`12,55 → 12,31`), dan segmen `≥100` setara
  persistence (`66,19` vs `66,21`).
- **Atribusi:** transformasi target adalah mekanisme utama. Arm `med14_tgt`
  (target residual, fitur absolut) mencapai `9,94`/`9,87` (RF/XGB);
  `med14_feat` (target absolut, fitur anchored) justru `15,70`/`15,07`.
- Arm final yang dipertahankan adalah `last`. Detail:
  `experiments/experiment5/laporan.md`.

---

## 9. Catatan

- **Sumber angka**: e1 dari output notebook e1; e2 dari run cuML; e3 dari ringkasan run terbaru (backend tidak tercatat); e4 dari run cuML terbaru. Perbandingan antar eksperimen tidak sepenuhnya *apples-to-apples*.
- **e1 dijalankan ulang** dengan definisi 11 fitur yang menyertakan `pm2_5_mean`; angka e1 di laporan ini berasal dari run tersebut.
- Angka bisa bergeser walau `random_state=42` karena hyperparameter Optuna, backend, versi library, dan urutan reduksi float paralel dapat berbeda.
- **OOD**: e2 Random Forest di tabel OOD `12,93`, berbeda dari branch `e2-ood` (`12,49`) karena versi scikit-learn dan model RF yang tersimpan berbeda.
- **e1** model dan ensemble sudah tersedia (`ensemble_e1.pkl`).
- **e4** ensemble sudah tersedia (`ensemble_e4.pkl`); `best_rf_model_e4.pkl` ~335 MB tetap di-`.gitignore`.
- **e5** memakai hyperparameter e4 yang dibekukan; sumber angka `experiments/experiment5/metrics/e5_metrics.csv`. Kolom `e5 last*` di tabel 2–7 memakai target perubahan, jadi angka val bukan peringkat mutlak. Model `last_*.pkl` tidak di-commit (gitignored); OOD benchmark memuat kolom `e5 last` jika model tersedia.
- Detail segmen `≥100 µg/m³`, permutation importance, dan parameter Optuna tetap ada di laporan masing-masing eksperimen.
