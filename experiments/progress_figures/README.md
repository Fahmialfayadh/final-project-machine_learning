# Visualisasi Prediksi dan Feature Importance (`e1`–`e5`)

Direktori ini berisi indeks grafik prediksi agregat dan *permutation importance* yang direkonstruksi dari artefak model tersimpan. Prediksi dihitung **per kota**, lalu nilai aktual dan prediksi dirata-ratakan lintas `31` kota pada setiap `target_date` (garis pada grafik merepresentasikan *mean* 31 kota, bukan satu model agregat nasional).

`e1`–`e4` menampilkan model tunggal dan *Simple Average* dari empat model. `e5` menampilkan arm final `last` dengan prediksi diambil dari `experiments/experiment5/metrics/e5_predictions.csv`. Angka pada tabel di bawah berasal dari [`metrics.csv`](metrics.csv); perbedaan pembulatan/versi kecil terhadap [`experiments/perbandingan.md`](../perbandingan.md) (`±0,01–0,06`, mis. `e4 Avg 3,1955 → 3,20` dan `e3 xRFM 3,35` vs `3,29`) muncul karena evaluasi ulang dilakukan pada file `.pkl` tersimpan.

---

## 1. Batas Maksimum Data Latih vs. OOD

![Data split and training-range ceiling](extrapolation_train_max.png)

Maksimum PM2.5 pada `train` sebesar `278,13 µg/m³`, sedangkan maksimum `OOD` mencapai `1.228,37 µg/m³`; sebanyak `57` *city-days* OOD (`1,19%`) melampaui batas atas *train* (statistik mentah: [`extrapolation_stats.csv`](extrapolation_stats.csv)).

---

## 2. Feature Importance · Simple Average

Nilai dihitung dengan *permutation importance* terhadap prediksi rata-rata empat model (`ΔMAE` ketika satu fitur diacak, `µg/m³`). Data mentah tersedia pada [`importance/avg_importance.csv`](importance/avg_importance.csv).

| Eksperimen | Validation | OOD test |
|---|---|---|
| `e4` | [buka](importance/e4_avg_val.png) | [buka](importance/e4_avg_test.png) |
| `e5 last` | [buka](importance/e5_avg_val.png) | [buka](importance/e5_avg_test.png) |

Top-10 fitur pada OOD *test* (`Simple Average`), data mentah [`importance/ppt/avg_top10_ood_importance.csv`](importance/ppt/avg_top10_ood_importance.csv):

| Eksperimen | Grafik |
|---|---|
| `e1` | [buka](importance/ppt/e1_avg_top10_ood.png) |
| `e2` | [buka](importance/ppt/e2_avg_top10_ood.png) |
| `e3` | [buka](importance/ppt/e3_avg_top10_ood.png) |
| `e4` | [buka](importance/ppt/e4_avg_top10_ood.png) |
| `e5` | [buka](importance/ppt/e5_avg_top10_ood.png) |

---

## 3. Validation 2026 (`n = 4.247`)

| Eksperimen | Model | MAE | RMSE | R² | Grafik |
|---|---|---:|---:|---:|---|
| `e1` | Simple Average | 3,83 | 5,88 | 0,876 | [buka](validation/e1/avg.png) |
| `e1` | Random Forest | 3,84 | 5,97 | 0,872 | [buka](validation/e1/rf.png) |
| `e1` | Ridge | 4,02 | 6,08 | 0,867 | [buka](validation/e1/ridge.png) |
| `e1` | XGBoost | 3,86 | 5,98 | 0,871 | [buka](validation/e1/xgb.png) |
| `e1` | xRFM | 3,92 | 6,05 | 0,868 | [buka](validation/e1/xrfm.png) |
| `e2` | Simple Average | 3,75 | 5,77 | 0,880 | [buka](validation/e2/avg.png) |
| `e2` | Random Forest | 3,78 | 5,85 | 0,877 | [buka](validation/e2/rf.png) |
| `e2` | Ridge | 3,85 | 5,84 | 0,877 | [buka](validation/e2/ridge.png) |
| `e2` | XGBoost | 3,79 | 5,86 | 0,876 | [buka](validation/e2/xgb.png) |
| `e2` | xRFM | 3,83 | 5,91 | 0,875 | [buka](validation/e2/xrfm.png) |
| `e3` | Simple Average | 3,22 | 4,94 | 0,912 | [buka](validation/e3/avg.png) |
| `e3` | Random Forest | 3,26 | 5,07 | 0,908 | [buka](validation/e3/rf.png) |
| `e3` | Ridge | 3,32 | 5,06 | 0,908 | [buka](validation/e3/ridge.png) |
| `e3` | XGBoost | 3,24 | 5,00 | 0,910 | [buka](validation/e3/xgb.png) |
| `e3` | xRFM | 3,35 | 5,08 | 0,907 | [buka](validation/e3/xrfm.png) |
| `e4` | Simple Average | 3,20 | 4,90 | 0,914 | [buka](validation/e4/avg.png) |
| `e4` | Random Forest | 3,22 | 5,00 | 0,910 | [buka](validation/e4/rf.png) |
| `e4` | Ridge | 3,29 | 5,04 | 0,909 | [buka](validation/e4/ridge.png) |
| `e4` | XGBoost | 3,21 | 4,93 | 0,912 | [buka](validation/e4/xgb.png) |
| `e4` | xRFM | 3,31 | 5,05 | 0,909 | [buka](validation/e4/xrfm.png) |
| `e5` | Simple Average | 3,31 | 5,14 | 0,905 | [buka](validation/e5/avg.png) |
| `e5` | Random Forest | 3,36 | 5,25 | 0,901 | [buka](validation/e5/rf.png) |
| `e5` | Ridge | 3,38 | 5,21 | 0,902 | [buka](validation/e5/ridge.png) |
| `e5` | XGBoost | 3,29 | 5,13 | 0,905 | [buka](validation/e5/xgb.png) |
| `e5` | xRFM | 3,36 | 5,28 | 0,900 | [buka](validation/e5/xrfm.png) |

---

## 4. OOD Test 2026 (`n = 4.774`)

| Eksperimen | Model | MAE | RMSE | R² | Grafik |
|---|---|---:|---:|---:|---|
| `e1` | Simple Average | 12,14 | 53,42 | 0,520 | [buka](ood/e1/avg.png) |
| `e1` | Random Forest | 13,42 | 64,67 | 0,297 | [buka](ood/e1/rf.png) |
| `e1` | Ridge | 9,30 | 28,30 | 0,865 | [buka](ood/e1/ridge.png) |
| `e1` | XGBoost | 13,10 | 60,87 | 0,377 | [buka](ood/e1/xgb.png) |
| `e1` | xRFM | 15,33 | 75,30 | 0,047 | [buka](ood/e1/xrfm.png) |
| `e2` | Simple Average | 11,67 | 52,54 | 0,536 | [buka](ood/e2/avg.png) |
| `e2` | Random Forest | 12,93 | 63,60 | 0,320 | [buka](ood/e2/rf.png) |
| `e2` | Ridge | 9,17 | 27,74 | 0,871 | [buka](ood/e2/ridge.png) |
| `e2` | XGBoost | 12,75 | 60,84 | 0,378 | [buka](ood/e2/xgb.png) |
| `e2` | xRFM | 14,80 | 74,89 | 0,057 | [buka](ood/e2/xrfm.png) |
| `e3` | Simple Average | 11,61 | 56,22 | 0,469 | [buka](ood/e3/avg.png) |
| `e3` | Random Forest | 12,22 | 60,96 | 0,375 | [buka](ood/e3/rf.png) |
| `e3` | Ridge | 9,24 | 33,56 | 0,811 | [buka](ood/e3/ridge.png) |
| `e3` | XGBoost | 12,13 | 60,57 | 0,383 | [buka](ood/e3/xgb.png) |
| `e3` | xRFM | 14,19 | 75,24 | 0,048 | [buka](ood/e3/xrfm.png) |
| `e4` | Simple Average | 11,70 | 56,54 | 0,462 | [buka](ood/e4/avg.png) |
| `e4` | Random Forest | 12,18 | 61,02 | 0,374 | [buka](ood/e4/rf.png) |
| `e4` | Ridge | 9,26 | 33,91 | 0,807 | [buka](ood/e4/ridge.png) |
| `e4` | XGBoost | 12,13 | 60,53 | 0,384 | [buka](ood/e4/xgb.png) |
| `e4` | xRFM | 14,62 | 75,96 | 0,030 | [buka](ood/e4/xrfm.png) |
| `e5` | Simple Average | 8,49 | 28,10 | 0,867 | [buka](ood/e5/avg.png) |
| `e5` | Random Forest | 8,57 | 28,67 | 0,862 | [buka](ood/e5/rf.png) |
| `e5` | Ridge | 9,50 | 34,82 | 0,796 | [buka](ood/e5/ridge.png) |
| `e5` | XGBoost | 8,51 | 28,66 | 0,862 | [buka](ood/e5/xgb.png) |
| `e5` | xRFM | 8,58 | 28,83 | 0,860 | [buka](ood/e5/xrfm.png) |
