# Perbandingan Lintas Eksperimen — e1–e7

Ringkasan metrik **validation 2026** (`n=4.247` city-days) dan **OOD karhutla** (`n=4.774` city-days). Detail per tahap tersedia di `experiment<k>/laporan.md`.

`e5` mengganti target latih menjadi perubahan `y(t+1) - y(t)` lalu merekonstruksi prediksi ke `µg/m³` menggunakan hyperparameter `e4` tanpa tuning ulang; `e6` melakukan studi ablasi fitur di atas `e5 last`; `e7` menguji target log-anchored (`log_tgt`, `log_full`) terhadap kontrol `e5_last`.

---

## 1. Snapshot

| Eksperimen | Fitur | Model tunggal terbaik (val) | MAE | Ensemble terbaik (val) | MAE | Status |
|---|---|---:|---:|---|---:|---|
| e1 | 11 (base) | Random Forest | 3,84 | Avg | **3,83** | lengkap |
| e2 | 18 (+lag) | Random Forest | 3,78 | Avg | **3,75** | lengkap |
| e3 | 27 (+temp) | XGBoost | 3,25 | Avg | **3,21** | lengkap |
| e4 | 35 (+ctx) | XGBoost | 3,21 | Avg | **3,19** | lengkap |
| e5 (`last`) | 34 (anchored) | XGBoost | 3,29 | Avg | 3,31 | OOD `8,49` |
| e6 (`dedup` / `pruned_val_005`) | 32 / 18 (ablasi) | XGBoost (`pruned_val_010`) | 3,27 | Avg | 3,30 / 3,29 | OOD `8,50` / `8,51` |
| e7 (`e5_last` / `log_tgt` / `log_full`) | 34 / 34 / 34 | XGBoost (`log_full`) | **3,25** | Avg (`log_full`) | **3,27** | OOD `8,50` / `8,71` |

Bacaan cepat:

- Lompatan terbesar terjadi di **e2 → e3** (fitur rolling + hourly malam): MAE terbaik `3,78 → 3,25`.
- **e3 → e4** hanya perbaikan tipis (target encoding + kalender): `3,25 → 3,21`.
- **Ensemble Avg** konsisten terbaik di e1–e4.
- **e5 `last`** sedikit lebih tinggi di `val` (`3,31` vs `e4 3,19`) karena anchor `y(t)` menambah varians jangka pendek pada kondisi stasioner dan memakai hyperparameter `e4` beku, tetapi OOD turun ke **`8,49`** (vs persistence `9,49`).
- **e6** mengonfirmasi penghapusan duplikat `diff1`/`diff7` (`dedup`, `32` fitur) mempertahankan akurasi OOD terbaik (`8,496`), sementara `pruned_val_005` (`18` fitur) memangkas `47%` fitur tanpa degradasi OOD signifikan.
- **e7** menunjukkan target log-anchored tidak memperbaiki OOD: `log_full` unggul tipis di `val` (`3,27` vs `3,31`) tetapi kalah di OOD (`8,71` vs `8,50`; `avg_nonlinear` `8,66`), dan `log_tgt` paling buruk (`avg_nonlinear 9,07`). Log menstabilkan varians target (rasio OOD `1,008` vs `4,16` aditif) tetapi tidak memperbaiki conditional mean.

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

`*` `e5 last` = target perubahan harian dengan hyperparameter `e4` tanpa tuning ulang. Keunggulan `e5` muncul di OOD (§7).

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

Diurutkan berdasarkan OOD MAE.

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
- **RMSE jauh di atas MAE** (Ridge e1–e4 `28,30`/`27,74`/`33,56`/`33,91`; model nonlinear absolut `60,53–75,96`) → error didominasi lonjakan ekstrem, bukan error harian biasa.
- **R² Ridge e1/e2 `0,865`/`0,871` di atas persistence `0,856`**, tetapi e3/e4
  `0,811`/`0,807` justru di bawahnya — error kuadratik di ekor lebih
  buruk.
- Segmen `≥100` adalah masalah utama: persistence MAE `66,21` (RMSE `120,18`), sementara model absolut nonlinear masih kolaps pada ekor ekstrem.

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
- **Bootstrap:** `last` average − persistence `−1,001` [`−1,250`; `−0,739`];
  `last` average − `abs` `−3,054` [`−5,827`; `−0,666`]. Ridge tidak signifikan.
- **Mekanisme:** bias `abs` RF `+7,92` vs `last` `+1,26`; slope `1,89` vs
  `0,96`; prediksi RF di atas target maksimum train `0%` vs `1,1%`. Gain
  berasal dari segmen ekstrem dan periode `established` (MAE `20,75 → 13,26`);
  `transition` hampir tetap (`12,55 → 12,31`), dan segmen `≥100` setara
  persistence (`66,19` vs `66,21`).
- Detail: `experiments/experiment5/laporan.md`.

---

## 9. e6 — Studi Ablasi Fitur (`e5 last`)

`e6` mengevaluasi 11 arm ablasi berbasis `e5 last` pada split `val` (`4.247`) dan `OOD test` (`4.774`):

| Arm | Fitur Aktif | Val `Avg` MAE | OOD `Avg` MAE | ΔMAE OOD vs `full_e5` [95% CI] |
|---|---:|---:|---:|---|
| `full_e5` (kontrol) | 34 | 3,306 | 8,501 | — |
| `dedup` (−`diff1`, `diff7`) | 32 | 3,304 | **8,496** | −0,005 [−0,016; +0,006] |
| `no_calendar` | 25 | 3,302 | 8,504 | +0,003 [−0,021; +0,029] |
| `no_night` (`21:00–23:00`) | 29 | 3,804 | 8,952 | **+0,451 [+0,192; +0,733]** |
| `pruned_val_005` | 18 | 3,288 | 8,510 | +0,008 [−0,045; +0,074] |
| `pruned_val_010` | 13 | **3,274** | 8,523 | +0,022 [−0,078; +0,129] |

- Fitur malam (`21:00–23:00`) adalah blok non-redundan terkuat.
- `dedup` (`32` fitur) paling aman untuk OOD, sedangkan `pruned_val_005` (`18` fitur) menjadi kompromi terbaik efisiensi fitur tanpa degradasi OOD signifikan.
- Detail lengkap: `experiments/experiment6/laporan.md`.

---

## 10. e7 — Representasi Log-Anchored

`e7` membandingkan kontrol `e5_last` dengan `log_tgt` (target log, fitur aditif) dan `log_full` (target log + fitur log-anchored). Hyperparameter `e4` dibekukan; `test` OOD `4.774` baris.

| Model | e5_last val | log_full val | e5_last OOD | log_full OOD |
|---|---:|---:|---:|---:|
| Ridge | 3,38 | 3,32 | 9,50 | 9,36 |
| Random Forest | 3,36 | 3,32 | 8,57 | 8,66 |
| XGBoost | 3,29 | **3,25** | 8,51 | 8,69 |
| xRFM | 3,36 | 3,32 | 8,62 | 8,84 |
| Simple average | 3,31 | **3,27** | **8,50** | 8,71 |
| Persistence | 4,23 | 4,23 | 9,49 | 9,49 |

- `log_full` unggul `-0,04` MAE di `val` tetapi kalah `+0,21` di OOD; seluruh CI vs `e5_last` melewati nol, jadi selisihnya **tidak signifikan**.
- `log_tgt` avg `12,49` karena Ridge berekstrapolasi (`max 16.282`); `avg_nonlinear` `9,07`, tetap signifikan lebih buruk dari `e5_last` (`+0,574` [+0,128; +1,268]).
- Segmen `≥100`: `e5_last` `66,14` vs `log_full` `71,79`. `log_full` hanya menang di `<100` (`5,31` vs `5,40`), `normal` (`3,68` vs `3,71`), dan `transition` (`11,93` vs `12,25`).
- Faktor smearing `0,994–1,011` dan perubahan MAE ≤ `0,15`; retransformasi bukan penyebab utama.
- Detail: `experiments/experiment7/laporan.md`.

---

## 11. Catatan

- **Sumber angka**: `e1`–`e4` pada `val` memakai output notebook `cuML` GPU (`experiment1..4.ipynb`); `OOD` memakai `ood_benchmark.ipynb`; `e5` dan `e6` memakai CSV di `experiments/experiment{5,6}/metrics/`; `e7` memakai output `experiments/experiment7/experiment7.ipynb` (artefak run Colab di Google Drive).
- **Selisih figur evaluasi**: evaluasi ulang dari artefak `.pkl` pada `experiments/progress_figures/metrics.csv` berbeda tipis (`±0,01–0,06` pada `e3`/`e4` `xRFM`) akibat perbedaan serialisasi antar-run.
- **Artefak besar**: model `.pkl` berukuran `>100 MB` (termasuk `best_rf_model_e4.pkl`) masuk `.gitignore` sehingga tidak tersimpan di remote Git.
