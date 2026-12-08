# Laporan Eksperimen 5 — e5 (Local-level anchor)

Notebook: `experiments/experiment5/experiment5.ipynb`
Evaluasi: `val` 4.247 city-days · `test` OOD 4.774 city-days

---

## 1. Perubahan utama: target adalah perubahan, bukan niali exact

Eksperimen e1–e4 memprediksi level absolut PM2.5:

$$
\hat{y}(t+1) = f(X_t), \qquad y(t+1) = \text{pm2.5 mean hari } t+1
$$

e5 dengan arm final `last` memprediksi perubahan harian:

$$
\hat{r}(t+1) = g(Z_t), \qquad r(t+1) = y(t+1) - y(t)
$$

$$
\hat{y}(t+1) = y(t) + \hat{r}(t+1)
$$

Perbedaan ini bukan sekadar transformasi fitur. Model tidak lagi diminta menebak level absolut dari fitur level; model hanya memprediksi selisih harian, sedangkan level hari ini dibawa langsung oleh anchor `y(t)`.

Contoh: jika `y(t) = 100` dan model memprediksi `r(t+1) = +5`, output adalah `105`. Model absolut harus memprediksi `105` secara langsung dari fitur level; model anchored cukup memprediksi `+5`.

### 1.1 Konsekuensi pada fitur

| Kelompok | e1–e4 (absolut) | e5 `last` |
|---|---|---|
| Level PM2.5 (13 fitur) | `y(t)` | `x - y(t)` |
| Co-pollutant (6 fitur) | `rolling median 14` | `x - rolling median 14` per polutan |
| Invarian (5 fitur) | rolling std, diff1, diff7 | tetap |
| Spasial & cuaca (3 fitur) | `uv_index_mean`, `latitude`, `longitude` | tetap |
| Kalender (7 fitur) | tanggal target `t+1` | tetap |
| Kota (1 fitur) | `city_target_enc` | `city_scale_last` |

Total kolom sebelum pembersihan adalah 35. Pada arm `last`, `rel_pm2_5_mean` bernilai konstan 0 sehingga dibuang; model dilatih dengan **34 fitur**.

`city_target_enc` diganti `city_scale_last`, yaitu rata-rata deviasi absolut per kota pada train. Fitur ini mempertahankan skala variabilitas kota tanpa membawa level absolutnya.

### 1.2 Standardisasi target

Target residual distandarkan dengan mean dan std train:

$$
z = \frac{r - \mu}{\sigma}, \qquad \hat{r} = \hat{z}\sigma + \mu
$$

Untuk arm `last`, `μ = 0,001` dan `σ = 7,0419`. Standardisasi membuat regularisasi yang dibekukan dari e4 tetap sebanding antara target absolut dan residual; model dan hyperparameter tidak berubah.

### 1.3 Alasan e5 diperlukan

Pada test OOD karhutla, model absolut tidak dapat mengekstrapolasi level. Random Forest dan XGBoost absolut tidak pernah memprediksi di atas target maksimum train (`278,13 µg/m³`), sementara target test mencapai `1.228,37 µg/m³`. Akibatnya prediksi tertahan di kisaran train dan terjadi underprediction besar.

Representasi anchored memindahkan tugas ekstrapolasi level ke anchor `y(t)`. Model hanya perlu mempelajari deviasi harian yang skalanya jauh lebih stabil, sehingga level shift tidak harus dipelajari dari fitur absolut.

---

## 2. Desain eksperimen

### 2.1 Split

| Split | Periode target | Baris | Peran |
|---|---|---:|---|
| Train | 2022-08-05 – 2025-12-31 | 38.161 | Fitting |
| Val | 2026-01-15 – 2026-05-31 | 4.247 | Evaluasi in-distribution |
| Test | 2026-06-15 – 2026-11-15 | 4.774 | Evaluasi OOD |

Jarak antar-blok adalah 14 hari. Baris train berkurang 434 karena warm-up lag/rolling.

### 2.2 Hyperparameter

Hyperparameter e4 dibekukan; tidak ada tuning ulang di e5.

| Model | Parameter |
|---|---|
| Ridge | `alpha = 24,6583` |
| Random Forest | `n_estimators = 600`, `min_samples_leaf = 5`, `max_features = 0,4273` |
| XGBoost | `n_estimators = 400`, `learning_rate = 0,01995`, `max_depth = 6`, `subsample = 0,6456` |
| xRFM | `n_trees = 2`, `max_leaf_size = 2310`, `bandwidth = 8,762`, `reg = 0,000985` |

Empat model dijalankan untuk arm `last`. Ensemble yang dipakai adalah simple average dari keempat prediksi.

### 2.3 Anti-leakage

- Semua fitur memakai informasi sampai `t`; kalender memakai tanggal target `t+1`.
- `city_scale_last` dan statistik target (`μ`, `σ`) di-fit hanya pada train.
- Anchor rolling dihitung pada seri kontinu per kota; nilai pada hari `t` hanya memakai observasi sampai `t`.
- Test tidak dipakai untuk fitting maupun pemilihan hyperparameter.

### 2.4 Evaluasi

Metrik utama adalah MAE, RMSE, dan R². Analisis tambahan memakai bias (`y - ŷ`; positif berarti underprediction), slope regresi `y` terhadap `ŷ`, segmen `<100` dan `≥100 µg/m³`, periode onset, serta paired block bootstrap 14 hari (500 replikasi).

Periode test didefinisikan per kota:

| Periode | Definisi |
|---|---|
| `normal` | Sebelum onset pertama |
| `transition` | 7 hari pertama setelah onset |
| `established` | Setelah jendela transisi |
| `no_onset` | Kota tanpa kejadian di atas P99 train |

---

## 3. Hasil

### 3.1 Validation (in-distribution)

| Model | `abs` MAE | `last` MAE |
|---|---:|---:|
| Ridge | 3,29 | 3,38 |
| Random Forest | 3,22 | 3,36 |
| XGBoost | 3,22 | 3,29 |
| xRFM | 3,31 | 3,36 |
| Simple average | 3,20 | 3,31 |
| Persistence | 4,23 | 4,23 |

Pada val, `last` lebih buruk `0,05–0,14` MAE dari `abs`. Selisih ini konsisten dengan trade-off representasi: level absolut masih mudah diprediksi saat distribusi belum bergeser.

### 3.2 Test OOD

| Model | `abs` MAE | `last` MAE | `last` RMSE | `last` R² | `last` bias |
|---|---:|---:|---:|---:|---:|
| Persistence | 9,49 | 9,49 | 29,26 | 0,856 | +0,01 |
| Ridge | 9,26 | 9,50 | 34,82 | 0,796 | +3,05 |
| Random Forest | 12,13 | **8,57** | 28,67 | 0,862 | +1,26 |
| XGBoost | 12,11 | **8,51** | 28,66 | 0,862 | +1,07 |
| xRFM | 13,90 | **8,58** | 28,83 | 0,860 | +0,86 |
| Simple average | 11,54 | **8,49** | 28,10 | 0,867 | +1,56 |

Temuan utama:

- `last` average mencapai MAE `8,49`, lebih rendah `1,00` (`-10,5%`) dari persistence `9,49`.
- XGBoost `last` (`8,51`), RF (`8,57`), dan xRFM (`8,58`) semuanya mengalahkan persistence.
- Ridge `last` (`9,50`) tidak memperbaiki persistence; gain berasal dari model nonlinear.
- Model absolut nonlinear memburuk tajam: RF `12,13`, XGB `12,11`, xRFM `13,90`. Hanya Ridge absolut yang mendekati persistence (`9,26`).

### 3.3 Mekanisme: bias, kalibrasi, dan segmen

Perbandingan Random Forest:

| Indikator | `abs` RF | `last` RF |
|---|---:|---:|
| MAE | 12,13 | 8,57 |
| Bias | +7,92 | +1,26 |
| Slope | 1,89 | 0,96 |
| Proporsi prediksi di atas target maksimum train | 0,000 | 0,011 |
| MAE `<100` (`n = 4.530`) | 5,27 | 5,47 |
| MAE `≥100` (`n = 244`) | 139,46 | 66,19 |
| MAE `normal` | 3,63 | 3,77 |
| MAE `transition` | 12,55 | 12,31 |
| MAE `established` | 20,75 | 13,26 |

Interpretasi:

- Bias `abs` RF `+7,92` menunjukkan underprediction sistematis; `last` menurunkannya ke `+1,26`.
- Slope `abs` `1,89` menunjukkan prediksi terkompresi ke arah mean. Slope `last` `0,96` mendekati 1, artinya kalibrasi jauh lebih baik.
- RF/XGB absolut tidak pernah memprediksi di atas `278,13 µg/m³` (`clip_frac = 0`). `last` memprediksi di atas batas itu pada sekitar `1,1%` baris, sesuai kebutuhan test.
- Gain agregat berasal dari segmen ekstrem dan periode `established`. Pada segmen `<100`, `last` justru sedikit lebih buruk (`5,47` vs `5,27`).
- Pada segmen `≥100`, `last` setara persistence (`66,19` vs `66,21`), sedangkan `abs` RF jauh lebih buruk (`139,46`). Dengan demikian, `last` tidak menambah skill pada magnitudo ekstrem; ia mencegah error ekstrem.
- `transition` nyaris tidak berubah (`12,31` vs `12,55`). Model anchored tetap kesulitan pada minggu onset.

### 3.4 Block bootstrap

ΔMAE negatif berarti model pertama lebih baik.

| Perbandingan | ΔMAE | 95% CI |
|---|---:|---:|
| `last` avg − persistence | −1,00 | [−1,21; −0,79] |
| `last` RF − persistence | −0,92 | [−1,13; −0,72] |
| `last` XGB − persistence | −0,98 | [−1,19; −0,75] |
| `last` xRFM − persistence | −0,91 | [−1,07; −0,76] |
| `last` Ridge − persistence | +0,01 | [−0,35; +0,41] |
| `last` avg − `abs` | −3,05 | [−4,92; −0,80] |
| `last` RF − `abs` | −3,56 | [−5,68; −0,95] |
| `last` XGB − `abs` | −3,60 | [−5,72; −0,90] |
| `last` xRFM − `abs` | −5,32 | [−8,38; −1,60] |
| `last` Ridge − `abs` | +0,25 | [−0,01; +0,53] |

Semua model nonlinear `last` lebih baik dari persistence dan `abs` dengan CI yang tidak melewati nol. Ridge tidak menunjukkan perbedaan signifikan.

### 3.5 Atribusi: transformasi target vs re-ekspresi fitur

Dua arm ablasi memisahkan sumber gain pada anchor `med14`:

| Arm | Target | Fitur | OOD MAE RF | OOD MAE XGB |
|---|---|---|---:|---:|
| `abs` | absolut | absolut | 12,13 | 12,11 |
| `med14_tgt` | residual | absolut | 9,94 | 9,87 |
| `med14_feat` | absolut | anchored | 15,70 | 15,07 |

Transformasi target saja (`med14_tgt`) menurunkan MAE sekitar `2,2` dari `abs`. Re-ekspresi fitur tanpa transformasi target (`med14_feat`) justru memperburuk. Mekanisme utama e5 adalah **memprediksi perubahan**, bukan sekadar mengubah skala fitur.

Arm median lain (`med7`, `med14`, `med30`) diuji dan tidak melampaui `last`; arm tersebut tidak dijadikan kandidat final dan tidak dibahas lebih lanjut.

### 3.6 Perbandingan dengan e4 pada OOD

| Model | e4 | e5 `last` |
|---|---:|---:|
| Persistence | 9,49 | 9,49 |
| Ridge | 9,26 | 9,50 |
| Random Forest | 12,18 | 8,57 |
| XGBoost | 12,13 | 8,51 |
| xRFM | 14,62 | 8,58 |
| Simple average | 11,70 | 8,49 |
| Blending | 10,88 | — |
| Stacking | 10,76 | — |

`last` average `8,49` adalah hasil OOD terbaik, lebih baik `0,77` dari model e4 terbaik (Ridge `9,26`). Ridge e5 tidak memperbaiki Ridge e4; keunggulan e5 terletak pada model nonlinear yang sebelumnya gagal mengekstrapolasi.

Catatan: kolom `abs` di laporan ini adalah re-fit e4 di dalam pipeline e5, dengan target absolut distandarkan memakai mean/std train. Modelnya bukan objek e4 yang sama persis. Selisihnya kecil (mis. xRFM `13,90` vs `14,62`), tetapi angka e4 pada tabel di atas diambil dari benchmark OOD e4, bukan dari kolom `abs`.

---

## 4. Batasan

1. **Val lebih buruk.** `last` menambah `0,05–0,14` MAE pada val. Representasi ini bukan peningkatan universal; nilainya muncul saat terjadi level shift.
2. **Pemilihan arm bersifat post-hoc.** Keluarga anchor sudah ditetapkan sebelum evaluasi, tetapi `last` dipilih setelah hasil OOD diketahui. Justifikasi utamanya adalah mekanisme bias/extrapolasi, bukan angka test semata.
3. **Satu blok OOD.** Test hanya mencakup satu musim karhutla. Generalisasi ke tahun lain belum diuji.
4. **Magnitudo ekstrem belum terpecahkan.** Pada `≥100 µg/m³`, `last` setara persistence. Gain berasal dari mencegah error ekstrem, bukan dari memprediksi besaran ekstrem.
5. **Minggu transisi belum terpecahkan.** MAE `transition` tetap sekitar `12–13` di semua arm.
6. **Ridge tidak membaik.** Regularisasi linear pada target residual tidak memberikan keuntungan yang sama dengan model nonlinear.
7. **Ensemble terbatas pada simple average.** Blending dan stacking tidak dievaluasi untuk e5.

---

## 5. Artefak dan reproduksi

### 5.1 Artefak

| Lokasi | Isi |
|---|---|
| `experiments/experiment5/experiment5.ipynb` | Notebook lengkap dengan output |
| `experiments/experiment5/metrics/e5_metrics.csv` | Metrik per arm, model, split, periode, segmen |
| `experiments/experiment5/metrics/e5_bootstrap.csv` | Paired block bootstrap |
| `experiments/experiment5/metrics/e5_fit_log.csv` | Jumlah fitur, target std, durasi fit |
| `experiments/experiment5/metrics/e5_results.md` | Ringkasan mentah hasil OOD |
| `experiments/experiment5/figures/` | Lima figure evaluasi |
| `experiments/experiment5/model/` | 26 model pickle (gitignored, ~1,4 GB) |

Figure:

| File | Isi |
|---|---|
| `fig_mae_test.png` | MAE test per arm dan model |
| `fig_delta_vs_abs.png` | Selisih MAE terhadap `abs` |
| `fig_bias_by_period.png` | Bias per periode onset |
| `fig_anchor_tracking.png` | Pergerakan anchor dan target |
| `fig_calibration_med14.png` | Kalibrasi arm `med14` |

Model `last_*.pkl` diperlukan oleh `experiments/OOD/ood_benchmark.ipynb`. File ini tidak di-commit; OOD benchmark akan melewati kolom e5 jika model tidak tersedia. Notebook benchmark tersebut sudah memuat kolom `e5 last` di samping e1–e4.

### 5.2 Cara menjalankan

1. Buka notebook di Colab dengan runtime GPU.
2. Jalankan instalasi: `requirements.txt`, `requirements-gpu.txt`, lalu `xrfm[cu12]`.
3. Jalankan seluruh cell. Artefak ditulis ke `MyDrive/final-project-machine_learning/experiments/experiment5`.
4. Untuk menimpa lokasi output, set `E5_OUTPUT_ROOT`.
5. Di mesin lokal tanpa cuML, set `RF_BACKEND=sklearn` agar Random Forest berjalan di CPU. xRFM tetap membutuhkan `torch` dan biasanya GPU.

---

## 6. Kesimpulan

1. e5 mengubah target dari level absolut menjadi perubahan harian: `r(t+1) = y(t+1) - y(t)`, dengan rekonstruksi `ŷ(t+1) = y(t) + r̂(t+1)`.
2. Pada test OOD, `last` average mencapai MAE `8,49` (`-10,5%` vs persistence `9,49`); XGBoost `8,51`, RF `8,57`, xRFM `8,58`.
3. Mekanisme utama adalah transformasi target. Re-ekspresi fitur tanpa transformasi target justru merusak; model absolut nonlinear memburuk tajam karena tidak dapat memprediksi di atas rentang train.
4. Keterbatasan utama: val sedikit lebih buruk, minggu transisi belum membaik, dan magnitudo ekstrem belum terpecahkan. Arm final yang dipertahankan adalah `last`.
