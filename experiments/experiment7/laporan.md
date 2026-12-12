# Laporan Eksperimen 7 — e7 (Representasi Log-Anchored: `e5_last` vs `log_tgt` vs `log_full`)

Notebook: `experiments/experiment7/experiment7.ipynb` · Evaluasi: `val` (`4.247` city-days) & `test` OOD (`4.774` city-days)

---

## 1. Pertanyaan dan Desain

`e7` menguji apakah target **log-anchored** memperbaiki akurasi OOD pada segmen ekstrem tanpa mengorbankan akurasi in-distribution. Tiga arm memakai baris, hyperparameter, model, dan split yang sama; hanya transformasi target dan representasi fitur yang berbeda.

| Arm | Target | Fitur |
|---|---|---|
| `e5_last` | $y(t+1) - y(t)$ | `34` fitur aditif `e5` |
| `log_tgt` | $\log(1+y(t+1)) - \log(1+y(t))$ | `34` fitur aditif `e5` |
| `log_full` | $\log(1+y(t+1)) - \log(1+y(t))$ | `34` fitur log-anchored |

Rekonstruksi level:

$$
\hat{y}(t+1) =
\begin{cases}
y(t) + \hat{r}(t+1), & \text{arm aditif} \\
\max\left(0,\ \exp\left(\min(20,\ \log(1+y(t)) + \hat{d}(t+1))\right) - 1\right), & \text{arm log}
\end{cases}
$$

Fitur `log_full` (`34`): `12` level PM2.5 relatif terhadap `log1p(y(t))`, `6` co-pollutant relatif terhadap `log1p(trailing median 14 hari)`, `3` rolling std dan `2` diff pada seri `log1p(PM2.5)`, `3` spasial/UV, `7` kalender, dan `1` `city_scale_log` (rata-rata $|\Delta\log|$ per kota, train-only).

Protokol: hyperparameter `e4` dibekukan, standardisasi target memakai mean/std `train`, `test` tidak dipakai untuk fitting, tuning, smearing, maupun pemilihan periode. Diagnostik tambahan: `avg_nonlinear` (RF + XGB + xRFM) dan OOF Duan smearing.

---

## 2. Stasioneritas Target

| Split | Std aditif | Std log | Rasio aditif | Rasio log |
|---|---:|---:|---:|---:|
| Train | 7,0419 | 0,2777 | 1,0000 | 1,0000 |
| Val | 6,5851 | 0,2765 | 0,9351 | 0,9956 |
| Test OOD | 29,2654 | 0,2800 | **4,1559** | **1,0083** |

Transformasi log berhasil menstabilkan **varians marginal** target: skala OOD hanya `1,008×` train, sedangkan target aditif membesar `4,16×`. Namun stabilitas varians tidak sama dengan stabilitas **conditional mean**; justru bagian kedua inilah yang menentukan error OOD.

---

## 3. Validation (`n = 4.247`)

| Model | `e5_last` MAE | `log_tgt` MAE | `log_full` MAE |
|---|---:|---:|---:|
| Ridge | 3,38 | 3,79 | 3,32 |
| Random Forest | 3,36 | 3,40 | 3,32 |
| XGBoost | 3,29 | 3,32 | **3,25** |
| xRFM | 3,36 | 3,49 | 3,32 |
| Simple average | 3,31 | 3,36 | **3,27** |
| Persistence | 4,23 | 4,23 | 4,23 |

`log_full` unggul tipis dan konsisten: `-0,04` MAE pada XGBoost (`3,25` vs `3,29`) dan `-0,04` pada average (`3,27` vs `3,31`), atau sekitar `-1,2%`. `log_tgt` lebih buruk dari kontrol pada semua model; `log_tgt` Ridge melemah paling jauh (`3,79`).

---

## 4. Test OOD (`n = 4.774`)

| Model | `e5_last` | `log_full` | `log_tgt` |
|---|---:|---:|---:|
| Ridge | 9,50 | 9,36 | 23,34 |
| Random Forest | 8,57 | 8,66 | 9,39 |
| XGBoost | 8,51 | 8,69 | 9,54 |
| xRFM | 8,62 | 8,84 | 8,94 |
| Simple average | **8,50** | 8,71 | 12,49 |
| Avg non-linear | **8,50** | 8,66 | 9,07 |
| Persistence | 9,49 | 9,49 | 9,49 |

| Ringkasan OOD (avg) | `e5_last` | `log_full` | `log_tgt` |
|---|---:|---:|---:|
| RMSE | **28,11** | 30,75 | 62,01 |
| R² | **0,867** | 0,841 | 0,354 |
| Bias ($y-\hat{y}$) | **+1,55** | +2,89 | +7,09 |
| Skill vs persistence | **+10,4%** | +8,2% | −31,6% |
| Prediksi maksimum | 1.144 | 994 | 757 |

Temuan utama:

- `e5_last` tetap terbaik: average `8,50` (`-10,4%` vs persistence). `log_full` average `8,71` (`+0,21`, `+2,5%` vs `e5_last`), dan `log_tgt` average rusak (`12,49`).
- `log_tgt` average tercemar oleh Ridge yang berekstrapolasi di skala log (MAE `23,34`, RMSE `285,56`, prediksi maksimum `16.282`). Tanpa Ridge (`avg_nonlinear`), `log_tgt` membaik ke `9,07` tetapi tetap kalah dari `e5_last`.
- `log_full` justru menstabilkan Ridge (`9,36` vs `9,50`), tetapi tidak memperbaiki ensemble nonlinear.
- Kontrol `e5_last` dijalankan ulang di pipeline `e7`; selisih `0,01` dari angka `8,49` di laporan `e5` berasal dari run ulang.

---

## 5. Segmen dan Periode Onset (`avg`)

| Slice | n | `e5_last` MAE | `log_full` MAE | `log_tgt` MAE |
|---|---:|---:|---:|---:|
| `<100` | 4.530 | 5,40 | **5,31** | 5,65 |
| `≥100` | 244 | **66,14** | 71,79 | 139,43 |
| `normal` | 1.976 | 3,71 | **3,68** | 3,85 |
| `transition` | 201 | 12,25 | **11,93** | 14,04 |
| `established` | 2.289 | **13,23** | 13,72 | 21,27 |
| `no_onset` | 308 | 1,66 | **1,65** | 1,69 |

Bias pada segmen `≥100`: `e5_last` `+28,43`, `log_full` `+50,11`, `log_tgt` `+124,69`. Pola trade-off-nya jelas: `log_full` sedikit lebih baik pada kondisi rendah/normal (`<100`, `normal`, `transition`), tetapi **lebih buruk pada ekor** (`≥100`, `established`) karena prediksi terkompresi ke bawah.

---

## 6. Duan Smearing

| Arm | Faktor smearing | Perubahan MAE OOD (direct → smear) |
|---|---:|---:|
| `log_tgt` | 1,0048–1,0114 | ≤ 0,15 (Ridge); model lain ≤ 0,01 |
| `log_full` | 0,9937–0,9994 | ≤ 0,01 |

Faktor smearing mendekati `1` karena residual OOF diestimasi pada `train` yang tidak memuat ekstrem. Koreksi retransformasi **bukan** penyebab utama; peringkat model tidak berubah. Masalahnya ada pada distribusi kondisional target, bukan pada inverse `expm1`.

---

## 7. Block Bootstrap vs `e5_last`

$\Delta\text{MAE} = \text{MAE}_{\text{arm}} - \text{MAE}_{\text{e5\_last}}$; nilai positif berarti arm lebih buruk.

| Arm | Model | ΔMAE | 95% CI |
|---|---|---:|---:|
| `log_full` | avg | +0,208 | [−0,172; +0,677] |
| `log_full` | avg_nonlinear | +0,165 | [−0,293; +0,738] |
| `log_full` | XGBoost | +0,174 | [−0,244; +0,682] |
| `log_full` | Random Forest | +0,084 | [−0,289; +0,605] |
| `log_full` | xRFM | +0,212 | [−0,323; +0,879] |
| `log_full` | Ridge | −0,147 | [−0,545; +0,212] |
| `log_tgt` | avg | +3,990 | [+1,496; +7,181] |
| `log_tgt` | avg_nonlinear | +0,574 | [+0,128; +1,268] |
| `log_tgt` | XGBoost | +1,029 | [+0,275; +2,117] |
| `log_tgt` | Random Forest | +0,814 | [+0,229; +1,703] |
| `log_tgt` | xRFM | +0,316 | [+0,073; +0,616] |
| `log_tgt` | Ridge | +13,836 | [+4,751; +26,466] |

Semua CI `log_full` melewati nol: **tidak ada bukti perbaikan maupun degradasi OOD yang signifikan**; estimasi titik sedikit lebih buruk. Semua CI `log_tgt` di atas nol: **signifikan lebih buruk** dari `e5_last`. Terhadap persistence, `e5_last` avg `−0,989` [−1,236; −0,728] dan `log_full` avg `−0,781` [−1,277; −0,241] tetap signifikan, sedangkan `log_tgt` avg justru lebih buruk (`+3,000` [+0,659; +6,113]).

---

## 8. Mengapa Log Tidak Berhasil

1. **Loss relatif, metrik absolut.** Target log dengan squared error berarti meminimalkan error relatif, sedangkan evaluasi memakai MAE/RMSE absolut. Model jadi toleran terhadap error besar di level tinggi; ini terlihat dari bias `≥100` yang naik (`+28,43 → +50,11`) dan prediksi maksimum yang tertahan di sekitar `1.000` padahal target mencapai `1.228`.
2. **Shock OOD bersifat aditif, bukan multiplikatif.** Target log mengasumsikan perubahan proporsional terhadap level. Lonjakan karhutla menambah massa PM dari luar, sehingga bentuk yang tepat adalah aditif. Fitur `e5` sudah relatif terhadap `y(t)`, jadi manfaat utama log (stabilisasi varians) tidak menyentuh pergeseran conditional mean.
3. **Tidak ada ekstrapolasi baru.** Model pohon tetap terbatas pada range latih; log tidak menambah jangkauan. Ridge pada `log_tgt` justru berekstrapolasi eksponensial (`max 16.282`). Selain itu, average pada skala delta-log adalah **geometric mean**, yang bias ke bawah; ini menjelaskan `log_tgt` avg `12,49` vs avg_nonlinear `9,07`.

---

## 9. Keterbatasan

1. Hanya satu musim OOD (Jun–Nov 2026) dan hyperparameter `e4` beku; tidak ada tuning ulang per arm.
2. Tidak ada fitur eksogen hotspot/api; model tidak dapat membedakan rezim aditif karhutla dari rezim lokal.
3. `avg` pada arm log memakai rata-rata delta-log (geometric mean), sehingga `avg_nonlinear` lebih layak dibandingkan untuk `log_tgt`.
4. Artefak run ini tersimpan di Google Drive (Colab), bukan di repo; angka berasal dari output notebook yang dieksekusi penuh.

---

## 10. Artefak

| Lokasi | Isi |
|---|---|
| `experiments/experiment7/experiment7.ipynb` | Notebook `e7` (3 arm × 4 model + avg) |
| `experiments/experiment7/metrics/e7_metrics.csv` | Metrik per arm, model, split, periode, segmen |
| `experiments/experiment7/metrics/e7_bootstrap.csv` | Paired 14-day block bootstrap (500 replikasi) |
| `experiments/experiment7/metrics/e7_smearing.csv`, `experiments/experiment7/metrics/e7_smearing_factors.csv` | Diagnostik direct vs Duan smearing |
| `experiments/experiment7/metrics/e7_predictions.csv` | Prediksi `val` dan `test` per model |
| `experiments/experiment7/metrics/e7_fit_log.csv` | Konfigurasi fit dan waktu latih |
| `experiments/experiment7/metrics/e7_results.md` | Ringkasan hasil OOD |
| `experiments/experiment7/figures/e7_model_comparison_test.png` | Grafik MAE/RMSE/R² OOD per arm dan model |
| `experiments/experiment7/figures/e7_ood_actual_vs_pred.png` | Garis actual vs prediksi harian 31 kota (OOD test) |
| `experiments/experiment7/model/` | `12` model tersimpan (`.pkl`, gitignored) |

Untuk run ulang di Colab: `pip install optuna "xrfm[cuda12]"` lalu jalankan notebook dari atas. Tanpa GPU, set `RF_BACKEND=sklearn`.

---

## 11. Kesimpulan

1. Transformasi log **tidak meningkatkan akurasi OOD**. `e5_last` avg tetap terbaik (`8,50`), `log_full` avg `8,71` (selisih tidak signifikan), dan `log_tgt` avg `12,49` (signifikan lebih buruk).
2. `log_full` hanya unggul tipis di `val` (`3,27` vs `3,31`) dan pada segmen rendah/normal; ia kalah di segmen `≥100` (`71,79` vs `66,14`) dan periode `established` (`13,72` vs `13,23`).
3. Penyebab utamanya adalah ketidaksesuaian loss relatif vs metrik absolut, shock OOD yang aditif, dan kompresi ekor — bukan kegagalan inverse transform (smearing ≈ `1`).
4. Rekomendasi: **pertahankan `e5_last`** sebagai representasi utama. Log hanya relevan jika metrik evaluasi bersifat relatif, atau jika dipakai bersama fitur eksogen/gating rezim, bukan sebagai pengganti target aditif.
