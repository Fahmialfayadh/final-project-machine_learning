# Laporan Eksperimen 5 — e5 (Representasi Perubahan Harian: `abs` vs. `last`)

Notebook: `experiments/experiment5/experiment5.ipynb` · Evaluasi: `val` (`4.247` city-days) & `test` OOD (`4.774` city-days)

---

## 1. Perubahan Utama: Target adalah Perubahan Harian, Bukan Level Absolut

Eksperimen `e1`–`e4` memprediksi level absolut PM2.5:

$$
\hat{y}(t+1) = f(X_t), \qquad y(t+1) = \text{pm2\_5\_mean}(t+1)
$$

Pada `e5`, representasi `last` memprediksi perubahan harian terhadap `y(t)` dan merekonstruksi prediksi level absolut:

$$
\hat{r}(t+1) = g(Z_t), \qquad r(t+1) = y(t+1) - y(t), \qquad \hat{y}(t+1) = y(t) + \hat{r}(t+1)
$$

Model tidak lagi diminta menebak level absolut dari fitur level; level saat ini dibawa langsung oleh `y(t)`, sehingga model hanya mempelajari arah dan besaran deviasi harian.

### 1.1 Konsekuensi pada Fitur

| Kelompok | `abs` (`e4` baseline) | `last` (representasi perubahan) |
|---|---|---|
| Level PM2.5 | Nilai absolut $x$ (`13` fitur: harian, *lag*, *rolling*, malam) | $x - y(t)$ untuk `12` fitur (`pm2_5_mean - y(t) ≡ 0` dihilangkan) |
| Co-pollutant (`6` fitur) | Nilai absolut harian $x$ | $x - \text{trailing median}_{14}(x)$ per polutan |
| Invarian (`5` fitur) | `roll3/7/14_std`, `diff1`, `diff7` | Tetap |
| Spasial & cuaca (`3` fitur) | `uv_index_mean`, `latitude`, `longitude` | Tetap |
| Kalender (`7` fitur) | Tanggal target `t+1` | Tetap |
| Kota (`1` fitur) | `city_target_enc` (*train-only mean* level) | `city_scale_last` (*train-only mean* $\|y(t+1)-y(t)\|$) |

Total fitur aktif adalah **`35`** untuk `abs` dan **`34`** untuk `last`. `city_scale_last` mempertahankan skala variabilitas masing-masing kota tanpa membawa level absolutnya.

### 1.2 Standardisasi Target

Target masing-masing arm distandarkan memakai mean dan standar deviasi `train`:

$$
z = \frac{\text{target} - \mu}{\sigma}, \qquad \widehat{\text{target}} = \hat{z}\sigma + \mu
$$

Untuk arm `last`, $\mu = 0{,}0010$ dan $\sigma = 7{,}0419$. Standardisasi menjaga kesetaraan skala regularisasi `Ridge` dan `xRFM` terhadap hyperparameter yang dibekukan dari `e4`.

### 1.3 Alasan `e5` Diperlukan

Pada blok *test* OOD karhutla, model pohon absolut tidak dapat memprediksi di atas maksimum target latih (`278,13 µg/m³`), sementara `test` mencapai `1.228,37 µg/m³`. Representasi `last` memindahkan kebutuhan ekstrapolasi level ke `y(t)`, sementara model hanya mempelajari perubahan harian yang jauh lebih stasioner.

---

## 2. Desain Eksperimen

### 2.1 Split

| Split | Periode target | Baris | Peran |
|---|---|---:|---|
| Train | `2022-08-05` – `2025-12-31` | `38.161` | *Fitting* (setelah *warm-up* 14 hari) |
| Val | `2026-01-15` – `2026-05-31` | `4.247` | Evaluasi *in-distribution* |
| Test (OOD) | `2026-06-15` – `2026-11-15` | `4.774` | Evaluasi OOD karhutla |

### 2.2 Hyperparameter

Hyperparameter dibekukan dari hasil tuning `e4` (tanpa tuning ulang di `e5`) agar efek representasi (`abs` vs `last`) terisolasi bersih:

| Model | Parameter |
|---|---|
| Ridge | `alpha=24,6583` |
| Random Forest | `n_estimators=600`, `min_samples_leaf=5`, `max_features=0,4273` |
| XGBoost | `n_estimators=400`, `learning_rate=0,01995`, `max_depth=6`, `subsample=0,6456` |
| xRFM | `n_trees=2`, `max_leaf_size=2310`, `bandwidth=8,762`, `reg=0,000985` |

Keempat model dijalankan untuk `abs` dan `last`; ensemble yang dievaluasi adalah *Simple Average* dari keempat prediksi pada ruang asli `µg/m³`.

### 2.3 Anti-Leakage dan Protokol Evaluasi

- Semua fitur memakai informasi hingga `t`; kalender memakai tanggal target `t+1`.
- `city_target_enc`, `city_scale_last`, dan parameter standardisasi target ($\mu, \sigma$) di-*fit* hanya pada `train`; *trailing rolling median* 14 hari co-pollutant dihitung per kota pada histori `≤ t`.
- Metrik evaluasi: `MAE`, `RMSE`, `R²`, `bias` ($\overline{y - \hat{y}}$; positif = *underprediction*), *calibration slope* ($y \sim \hat{y}$), segmen `<100` vs `≥100 µg/m³`, periode onset (`normal`, `transition` 7 hari pasca-onset pertama melebihi `P99` train kota masing-masing, `established`, `no_onset`), dan *paired 14-day block bootstrap* (500 replikasi).

---

## 3. Hasil

### 3.1 Validation (*In-Distribution*, `n = 4.247`)

| Model | `abs` MAE | `last` MAE | `last` RMSE | `last` R² |
|---|---:|---:|---:|---:|
| Ridge | 3,29 | 3,38 | 5,21 | 0,902 |
| Random Forest | 3,22 | 3,36 | 5,25 | 0,901 |
| XGBoost | 3,22 | **3,29** | **5,13** | **0,905** |
| xRFM | 3,31 | 3,36 | 5,28 | 0,900 |
| Simple average | **3,20** | 3,31 | 5,14 | 0,905 |
| Persistence | 4,23 | 4,23 | 6,58 | 0,844 |

![Perbandingan model validation e5 last](figures/model_comparison_val.png)

Pada blok `val`, `last` lebih buruk `0,05–0,14` MAE dibanding `abs`, konsisten dengan karakteristik rezim stasioner di mana level absolut masih mudah dipelajari langsung.

### 3.2 Test OOD (`n = 4.774`)

| Model | `abs` MAE | `last` MAE | `last` RMSE | `last` R² | `last` Bias |
|---|---:|---:|---:|---:|---:|
| Persistence | 9,49 | 9,49 | 29,26 | 0,856 | +0,01 |
| Ridge | 9,26 | 9,50 | 34,82 | 0,796 | +3,05 |
| Random Forest | 12,13 | 8,57 | 28,67 | 0,862 | +1,26 |
| XGBoost | 12,11 | 8,51 | 28,66 | 0,862 | +1,07 |
| xRFM | 13,90 | 8,58 | 28,83 | 0,860 | +0,86 |
| Simple average | 11,54 | **8,49** | **28,10** | **0,867** | +1,56 |

![Perbandingan model OOD test e5 last](figures/model_comparison_test.png)

- **`last` Simple Average** mencapai MAE **`8,49`** (**`-10,5%`** vs *persistence* `9,49`), diikuti `XGBoost` (`8,51`), `Random Forest` (`8,57`), dan `xRFM` (`8,58`).
- `Ridge last` (`9,50`) tidak mengungguli *persistence* maupun `Ridge abs` (`9,26`); perbaikan berasal dari pemulihan kemampuan ekstrapolasi model nonlinear.

### 3.3 Mekanisme: Bias, Kalibrasi, Segmen, dan Periode Onset

| Indikator Diagnostik (OOD Test, Random Forest) | `abs` RF | `last` RF | Persistence |
|---|---:|---:|---:|
| MAE keseluruhan (`n = 4.774`) | 12,13 | **8,57** | 9,49 |
| Signed bias ($y - \hat{y}$) | +7,92 | **+1,26** | +0,01 |
| Calibration slope ($y \sim \hat{y}$) | 1,89 | **0,96** | 0,93 |
| Proporsi prediksi > max train (`278,13 µg/m³`) | 0,000 | 0,011 | 0,012 |
| MAE `<100` (`n = 4.530`) | **5,27** | 5,47 | 6,44 |
| MAE `≥100` (`n = 244`) | 139,46 | **66,19** | 66,21 |
| MAE `normal` (`n = 1.964`) | **3,63** | 3,77 | 4,32 |
| MAE `transition` (`n = 201`) | 12,55 | **12,31** | 13,04 |
| MAE `established` (`n = 2.301`) | 20,75 | **13,26** | 14,58 |

- `abs` RF mengalami *underprediction* sistematis (`bias +7,92`, `slope 1,89`, `clip_frac = 0,000`). Representasi `last` menurunkan bias ke `+1,26`, memulihkan *slope* ke `0,96`, dan membuka prediksi di atas batas maksimum *train* (`1,1%` baris).
- Perbaikan berasal terutama dari periode `established` (`20,75 → 13,26`) dan pencegahan galat masif pada segmen `≥100` (`139,46 → 66,19`). Namun pada segmen `≥100`, `last` hanya setara *persistence* (`66,19` vs `66,21`; `last avg` `66,06`), dan pada minggu `transition` perbaikan sangat tipis (`12,31` vs `12,55`).

### 3.4 Block Bootstrap (`test` OOD)

Selisih MAE ($\Delta\text{MAE} = \text{MAE}_{\text{last}} - \text{MAE}_{\text{ref}}$; nilai negatif berarti `last` lebih baik):

| Perbandingan | ΔMAE | 95% CI |
|---|---:|---:|
| `last` avg − persistence | −1,001 | [−1,250; −0,739] |
| `last` XGB − persistence | −0,976 | [−1,252; −0,718] |
| `last` RF − persistence | −0,918 | [−1,158; −0,658] |
| `last` xRFM − persistence | −0,907 | [−1,074; −0,702] |
| `last` Ridge − persistence | +0,014 | [−0,472; +0,563] |
| `last` avg − `abs` | −3,054 | [−5,827; −0,666] |
| `last` RF − `abs` | −3,557 | [−6,823; −0,859] |
| `last` XGB − `abs` | −3,600 | [−6,983; −0,845] |
| `last` xRFM − `abs` | −5,319 | [−9,979; −1,433] |
| `last` Ridge − `abs` | +0,247 | [−0,187; +0,561] |

### 3.5 Perbandingan dengan `e4` pada OOD

| Model | `e4` | `e5 last` |
|---|---:|---:|
| Persistence | 9,49 | 9,49 |
| Ridge | **9,26** | 9,50 |
| Random Forest | 12,18 | **8,57** |
| XGBoost | 12,13 | **8,51** |
| xRFM | 14,62 | **8,58** |
| Ensemble Avg | 11,70 | **8,49** |
| Ensemble Blend | 10,88 | — |
| Ensemble Stack | 10,76 | — |

`e5 last Simple Average` (`8,49`) mengungguli model `e4` terbaik pada blok OOD (`Ridge 9,26`) sebesar `0,77 µg/m³`. *(Catatan: kolom `abs` pada §3.1–§3.4 merupakan re-fit target absolut di dalam pipeline `e5` dengan target distandarkan, bukan objek model `e4` terpisah.)*

---

## 4. Keterbatasan

1. **Trade-off *in-distribution*:** `last` menambah `0,05–0,14` MAE pada `val` (`3,31` vs `3,20`).
2. **Ekstrem & transisi:** pada `≥100 µg/m³` (`66,19`) dan `transition` (`12,31`), `last` hanya setara *persistence* karena tidak ada fitur eksogen (hotspot/cuaca `t+1`).
3. **Cakupan terbatas:** `e5` hanya menguji dua representasi (`abs` vs `last`) pada satu musim karhutla (Jun–Nov 2026) dengan hyperparameter `e4` yang dibekukan dan `Simple Average` saja.
4. **Ridge tidak membaik:** regularisasi linear pada target residual (`9,50`) lebih buruk dari `Ridge abs` (`9,26`).

---

## 5. Artefak

| Lokasi | Isi |
|---|---|
| `experiments/experiment5/experiment5.ipynb` | Notebook `e5` (`abs` vs `last`) |
| `experiments/experiment5/metrics/e5_metrics.csv` | Metrik lengkap per arm, model, split, periode, dan segmen |
| `experiments/experiment5/metrics/e5_bootstrap.csv` | Hasil *paired 14-day block bootstrap* |
| `experiments/experiment5/metrics/e5_fit_log.csv` | Log fitur, deviasi target, dan waktu fit |
| `experiments/experiment5/metrics/e5_results.md` | Ringkasan hasil OOD |
| `experiments/experiment5/figures/model_comparison_{val,test}.png` | Grafik perbandingan `last` vs *persistence* |
| `experiments/experiment5/model/` | Model tersimpan (*gitignored*) |

Untuk menjalankan ulang pada CPU tanpa GPU, jalankan `export RF_BACKEND=sklearn` sebelum mengeksekusi notebook.

---

## 6. Kesimpulan

1. Mengubah target menjadi perubahan harian `r(t+1) = y(t+1) - y(t)` dengan anchor `y(t)` (`e5 last`) menurunkan MAE OOD *Simple Average* ke **`8,49`** (**`-10,5%`** vs *persistence* `9,49`), mengungguli model `e4` terbaik (`Ridge 9,26`).
2. Perbaikan muncul karena `y(t)` membawa level sehingga model nonlinear (`XGBoost 8,51`, `RF 8,57`, `xRFM 8,58`) tidak terbentur batas atas latih `278,13 µg/m³` dan kalibrasi pulih (`slope 1,89 → 0,96`).
3. Segmen ekstrem `≥100 µg/m³` dan minggu `transition` tetap setara *persistence*, menegaskan kebutuhan fitur eksogen untuk memprediksi lonjakan onset karhutla.
