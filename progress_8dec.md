# Laporan Progres — 8 Desember 2026

**Proyek:** Prediksi rata-rata PM2.5 harian `t+1` lintas 31 kota Indonesia

**Status:** `e1`–`e5` selesai, benchmark OOD selesai, API test belum

**Tim:** Rakha Makarim (5054251010), M. Azka Ananta K. (5054251004), Fahmi Alfayadh (5054251015), Suhail Ainur R. (5054251046), Sulaiman Faiz T. (5054251048)

---

## Ringkasan

Proyek ini memprediksi `y(c, t+1) = pm2_5_mean(c, t+1)` untuk 31 kota di Indonesia dengan data Agustus 2022–November 2026. Evaluasi utama memakai split kronologis: train, validation 2026, dan blok test OOD saat karhutla 2026.

Hasil utama:

| Aspek | Hasil |
|---|---|
| Validation terbaik | `e4` Simple Average: MAE `3,19`, RMSE `4,90`, R² `0,914` (`-24,6%` vs persistence `4,23`) |
| OOD terbaik | `e5 last` Simple Average: MAE `8,49`, RMSE `28,10`, R² `0,867` (`+10,5%` vs persistence `9,49`) |
| Masalah utama | Model absolut nonlinear kolaps saat level shift; segmen `≥100 µg/m³` dan minggu transisi belum terpecahkan |
| Pekerjaan tersisa | API rolling test, verifikasi ulang CI bootstrap, fitur eksogen untuk onset |

---

## 1. Latar Belakang dan Pertanyaan Penelitian

Target prediksi adalah rata-rata PM2.5 harian satu hari ke depan pada tingkat kota. Data berasal dari dataset hourly Open-Meteo/CAMS yang diagregasi ke harian. Masalah utama bukan hanya akurasi rata-rata, tetapi ketahanan model ketika distribusi PM2.5 bergeser jauh dari rentang latih.

Tiga pertanyaan penelitian:

| RQ | Fokus | Cakupan |
|---|---|---|
| RQ1 | Model dan ensemble | Ridge, Random Forest, XGBoost, xRFM, ensemble OOF, dan persistence baseline |
| RQ2 | Kontribusi fitur | Lag, rolling, `pm2_5_max`, UV, dan sinyal hourly malam 21:00–23:00 |
| RQ3 | Out-of-time dan drift | Ketahanan terhadap karhutla 2026 dan rolling API test lintas 31 kota |

Batasan proyek: tabular classical ML, tanpa deep learning, dan tanpa massive preprocessing. Seluruh fitur memakai nilai `≤ t`; fitur kalender memakai tanggal target `t+1`; scaling dan target encoding hanya di-fit pada train.

---

## 2. Data dan Rancangan Evaluasi

### 2.1 Dataset dan target

| Item | Nilai |
|---|---|
| Cakupan | 31 kota Indonesia, Agustus 2022–November 2026 |
| Unified daily | `48.515` baris × `20` kolom |
| Baris setelah target `t+1` dibentuk | `48.484` city-days |
| Target | `y(c, t+1) = pm2_5_mean(c, t+1)` |
| Baseline | Persistence: `ŷ(c, t+1) = pm2_5_mean(c, t)` |
| Sumber | Kaggle *Indonesia Air Quality — Hourly PM2.5* (Open-Meteo/CAMS) |

### 2.2 Split kronologis

| Split | Periode `target_date` | Baris | Mean PM2.5 | Max PM2.5 | Peran |
|---|---|---:|---:|---:|---|
| Train | 2022-08-05 – 2025-12-31 | `38.161` | `19,09` | `278,13` | Tuning dan fitting |
| Validation | 2026-01-15 – 2026-05-31 | `4.247` | `19,62` | `110,27` | Evaluasi in-distribution |
| Test OOD | 2026-06-15 – 2026-11-15 | `4.774` | `40,56` | `1.228,37` | Evaluasi level shift karhutla |

Dari `38.595` baris train awal, `434` baris awal total (`14 hari × 31 kota`) dibuang karena warm-up lag/rolling 14 hari. Gap antar-split adalah `14 hari`.

Angka persistence yang dipakai di laporan ini adalah `4,23` (validation) dan `9,49` (OOD). Angka `6,80` yang masih muncul di `rencana.md` adalah versi lama dan tidak dipakai.

### 2.3 Karakteristik data

| Fakta | Angka | Implikasi |
|---|---:|---|
| Skewness target | `16,5` | Error dikuasai sedikit hari ekstrem |
| Hari `≥100 µg/m³` | `0,88%` dari seluruh data | RMSE jauh di atas MAE |
| Hari di atas ambang WHO `15 µg/m³` | `44,3%` | Banyak hari normal–moderat, tetapi ekor sangat berat |
| Mean / median / P95 | `21,28` / `13,57` / `63,24` | Distribusi right-skewed |
| Max train vs max OOD | `278,13` vs `1.228,37` | Model absolut tidak punya contoh level ekstrem |
| Korelasi PM10–PM2.5 | `r = 0,98` | Multikolinearitas; Ridge lebih stabil dari OLS |
| Puncak diurnal | `22:00` = `26,7` | Dasar fitur malam 21:00–23:00 |
| Terendah diurnal | `10:00` = `15,6` | Pola harian kuat |

Konteks spasial: rata-rata tertinggi di Jawa (`40,9`; Jakarta `67,6`, Bandung `55,8`), terendah di Papua (`7,0`; Sorong `6,51`).

---

## 3. Metodologi

### 3.1 Model, tuning, dan ensemble

- **Ridge:** StandardScaler + L2, untuk multikolinearitas.
- **Random Forest:** bagging tree; cuML GPU atau scikit-learn CPU.
- **XGBoost:** gradient boosted trees.
- **xRFM:** kernel/tree-partitioned feature machine dengan wrapper sklearn.
- **Tuning:** Optuna, expanding-window walk-forward CV, `4` fold, validasi `120` hari, gap `14` hari.
- **Ensemble OOF:** Simple Average (`Avg`), Weighted Blending (`Blend`), Stacking Ridge (`Stack`).
- **Metrik:** MAE, RMSE, R², skill vs persistence, bias, calibration slope, segmen `<100` vs `≥100`.

### 3.2 Progresi fitur `e1`–`e4`

| Tahap | Jumlah fitur | Tambahan |
|---|---:|---|
| `e1` Base | `11` | PM2.5 mean/max, PM10, CO, NO₂, SO₂, O₃, dust, UV, lat, lon |
| `e2` +Lag | `18` | Lag PM2.5 `1,2,3,7,14` + `diff1`, `diff7` |
| `e3` +Temp | `27` | Rolling mean/std `3,7,14` + sinyal malam `21–23` |
| `e4` +Ctx | `35` | `city_target_enc` + 7 fitur kalender `t+1` |
| `e5` Local-level anchor | `34` aktif | Target perubahan + fitur level relatif terhadap anchor |

### 3.3 `e5` local-level anchor

`e5` mengubah target dari level absolut menjadi perubahan harian:

```text
r(t+1) = y(t+1) - y(t)
ŷ(t+1) = y(t) + r̂(t+1)
```

Arm final adalah `last`, yaitu anchor `y(t)`. Fitur level dan co-pollutant diekspresikan relatif terhadap anchor; `city_target_enc` diganti `city_scale_last`, yaitu rata-rata `|y(t+1) - y(t)|` per kota pada train. Target residual distandarkan dengan `μ = 0,001` dan `σ = 7,0419`.

Detail arm `last`: `34` fitur aktif; `13` fitur level relatif, `6` co-pollutant relatif terhadap trailing median `14` hari, `5` fitur invarian, `3` cuaca/spasial, dan `7` kalender. Arm `med7`, `med14`, dan `med30` diuji tetapi tidak dipertahankan; `med14_tgt` dan `med14_feat` hanya dipakai sebagai ablasi.

### 3.4 Penambahan `e5`

Rencana awal hanya mencakup `e1`–`e4` dan API test. `e5` ditambahkan pada 6 Desember 2026, 13:46–14:07 WIB, setelah evaluasi OOD menunjukkan model absolut nonlinear tidak dapat melakukan ekstrapolasi. Hyperparameter `e4` dibekukan agar efek representasi target dapat diisolasi. Pemilihan arm `last` bersifat post-hoc setelah hasil OOD diketahui.

---

## 4. Hasil

### 4.1 Validation

MAE per model (`val`, µg/m³):

| Model | `e1` | `e2` | `e3` | `e4` | `e5 last*` |
|---|---:|---:|---:|---:|---:|
| Ridge | 4,02 | 3,85 | 3,32 | 3,29 | 3,38 |
| Random Forest | **3,84** | **3,78** | 3,26 | 3,22 | 3,36 |
| XGBoost | 3,86 | 3,79 | **3,25** | **3,21** | **3,29** |
| xRFM | 3,92 | 3,82 | 3,29 | 3,29 | 3,36 |
| Persistence | 4,23 | 4,23 | 4,23 | 4,23 | 4,23 |

`*` `e5 last` memakai target perubahan; angka validation tidak sepenuhnya *apples-to-apples*.

RMSE dan R² (`val`):

| Model | `e1` | `e2` | `e3` | `e4` | `e5 last*` |
|---|---|---|---|---|---|
| Ridge | 6,08 / 0,867 | 5,84 / 0,877 | 5,06 / 0,908 | 5,04 / 0,909 | 5,21 / 0,902 |
| Random Forest | **5,97 / 0,872** | **5,85 / 0,877** | 5,07 / 0,908 | 5,00 / 0,910 | 5,25 / 0,901 |
| XGBoost | 5,98 / 0,871 | 5,86 / 0,876 | **5,01 / 0,910** | **4,94 / 0,912** | **5,13 / 0,906** |
| xRFM | 6,05 / 0,868 | 5,85 / 0,877 | 5,03 / 0,909 | 5,00 / 0,910 | 5,28 / 0,900 |
| Persistence | 6,58 / 0,844 | 6,58 / 0,844 | 6,58 / 0,844 | 6,58 / 0,844 | 6,58 / 0,844 |

Ensemble OOF (`val`), format **MAE / RMSE / R²**:

| Eksperimen | Avg | Blend | Stack |
|---|---|---|---|
| `e1` | **3,83 / 5,88 / 0,876** | 3,83 / 5,90 / 0,875 | 3,94 / 6,11 / 0,866 |
| `e2` | **3,75 / 5,76 / 0,881** | 3,76 / 5,77 / 0,880 | 3,79 / 5,83 / 0,878 |
| `e3` | **3,21 / 4,94 / 0,912** | 3,22 / 4,96 / 0,912 | 3,22 / 4,97 / 0,911 |
| `e4` | **3,19 / 4,90 / 0,914** | 3,20 / 4,91 / 0,913 | 3,20 / 4,92 / 0,913 |
| `e5 last*` | 3,31 / 5,14 / 0,905 | — | — |

Margin terhadap persistence (`val`):

| Eksperimen | Model tunggal terbaik | Margin | Ensemble terbaik | Margin |
|---|---|---:|---|---:|
| `e1` | Random Forest `3,84` | `-9,2%` | Avg `3,83` | `-9,5%` |
| `e2` | Random Forest `3,78` | `-10,6%` | Avg `3,75` | `-11,3%` |
| `e3` | XGBoost `3,25` | `-23,2%` | Avg `3,21` | `-24,1%` |
| `e4` | XGBoost `3,21` | `-24,1%` | Avg `3,19` | `-24,6%` |
| `e5 last*` | XGBoost `3,29` | `-22,3%` | Avg `3,31` | `-21,9%` |

Temuan validation:

1. Lompatan terbesar terjadi pada `e2 → e3`: MAE terbaik `3,78 → 3,25` (`-14,0%`). Fitur rolling dan sinyal malam 21:00–23:00 adalah kontributor utama.
2. `e3 → e4` hanya tipis: `3,25 → 3,21`. `city_target_enc` berkontribusi kecil; fitur kalender hampir nol.
3. `e4` Simple Average adalah model terbaik di validation: MAE `3,19`, RMSE `4,90`, R² `0,914`, margin `-24,6%`.
4. `e5` lebih buruk `0,05–0,14` MAE pada validation. Keunggulannya baru muncul pada blok OOD.

### 4.2 OOD

Distribusi blok OOD:

| Statistik OOD | Nilai |
|---|---:|
| Mean PM2.5 | `40,56` |
| Median | `22,36` |
| P95 | `100,54` |
| Max | `1.228,37` |
| Baris `≥100 µg/m³` | `244` (`5,1%`) |
| Mean Oktober | `69,68` |

MAE OOD lintas eksperimen:

| Model | `e1` | `e2` | `e3` | `e4` | `e5 last` |
|---|---:|---:|---:|---:|---:|
| Persistence | 9,49 | 9,49 | 9,49 | 9,49 | 9,49 |
| Ridge | 9,30 | **9,17** | **9,24** | **9,26** | 9,50 |
| Random Forest | 13,42 | 12,93 | 12,22 | 12,18 | **8,57** |
| XGBoost | 13,10 | 12,75 | 12,13 | 12,13 | **8,51** |
| xRFM | 15,33 | 14,80 | 14,19 | 14,62 | **8,58** |
| Ensemble Avg | 12,14 | 11,67 | 11,61 | 11,70 | **8,49** |
| Ensemble Blend | 11,91 | 10,71 | 10,75 | 10,88 | — |
| Ensemble Stack | 11,16 | 9,92 | 10,63 | 10,76 | — |

Perbandingan langsung `e5` vs `e1`–`e4`:

| Arm | Val MAE | OOD MAE | OOD skill vs persistence |
|---|---:|---:|---:|
| `e5 last` Avg | 3,31 | **8,49** | **+10,5%** |
| `e5 last` XGBoost | 3,29 | **8,51** | **+10,3%** |
| `e5 last` Random Forest | 3,36 | **8,57** | **+9,7%** |
| `e5 last` xRFM | 3,36 | **8,58** | **+9,6%** |
| `e4` Ridge | 3,29 | 9,26 | +2,4% |
| Persistence | 4,23 | 9,49 | 0,0% |
| `e5 last` Ridge | 3,38 | 9,50 | -0,1% |
| `e4` XGBoost | 3,21 | 12,13 | -27,8% |

Angka OOD `e5 last`:

| Model | MAE | RMSE | R² | Bias |
|---|---:|---:|---:|---:|
| Avg | `8,49` | `28,10` | `0,867` | `+1,56` |
| XGBoost | `8,51` | `28,66` | `0,862` | `+1,07` |
| Random Forest | `8,57` | `28,67` | `0,862` | `+1,26` |
| xRFM | `8,58` | `28,83` | `0,860` | `+0,86` |
| Ridge | `9,50` | `34,82` | `0,796` | `+3,05` |

Model absolut nonlinear (`e1`–`e4`) berada di MAE `12,13–15,33`, lebih buruk dari persistence `9,49`. Ensemble OOF juga gagal (`9,92–12,14`). Hanya Ridge absolut yang tipis menang (`9,17–9,30`).

Rentang target per split:

| Split | Min | Median | P95 | Max |
|---|---:|---:|---:|---:|
| Train | `0,48` | `12,95` | `56,87` | `278,13` |
| Validation | `1,58` | `13,89` | `56,68` | `110,27` |
| OOD test | `2,03` | `22,36` | `100,54` | `1.228,37` |

Sebanyak `57` city-days OOD (`1,19%`) berada di atas max train `278,13`. Model tree tidak dapat menghasilkan prediksi di luar rentang target training, sehingga batas ini menjadi sumber error ekstrapolasi.

![Data split and training-range ceiling](experiments/progress_figures/extrapolation_train_max.png)

### 4.3 Mekanisme `e5`

Mekanisme Random Forest pada OOD:

| Indikator OOD | `abs` RF | `last` RF | Persistence |
|---|---:|---:|---:|
| MAE keseluruhan | 12,13 | **8,57** | 9,49 |
| Signed bias `y - ŷ` | +7,92 | **+1,26** | +0,01 |
| Calibration slope | 1,89 | **0,96** | — |
| Prediksi > max train | 0,000 | 0,011 | — |
| MAE `<100` | **5,27** | 5,47 | 6,44 |
| MAE `≥100` | 139,46 | **66,19** | 66,21 |
| MAE `normal` | **3,63** | 3,77 | — |
| MAE `transition` | 12,55 | **12,31** | — |
| MAE `established` | 20,75 | **13,26** | — |

`e5` memotong bias dan memulihkan slope, terutama pada periode `established`. Pada segmen `≥100` dan `transition`, error hampir setara persistence. `e5` mencegah kolaps ekstrapolasi, tetapi tidak memprediksi magnitude lonjakan baru.

Signifikansi statistik OOD:

| Perbandingan | ΔMAE | 95% CI |
|---|---:|---:|
| `last` Avg − persistence | −1,00 | [−1,21; −0,79] |
| `last` XGB − persistence | −0,98 | [−1,19; −0,75] |
| `last` RF − persistence | −0,92 | [−1,13; −0,72] |
| `last` xRFM − persistence | −0,91 | [−1,07; −0,76] |
| `last` Ridge − persistence | +0,01 | [−0,35; +0,41] |
| `last` Avg − `abs` | −3,05 | [−4,92; −0,80] |

CI berasal dari paired 14-day block bootstrap 500 replikasi. Implementasi di notebook memakai masker `np.isin` yang menyatukan blok terambil ganda; estimasi titik tidak terpengaruh, tetapi CI perlu diverifikasi ulang sebelum publikasi final.

Ablasi target vs fitur:

| Arm ablasi | Target | Fitur | OOD MAE RF | OOD MAE XGB |
|---|---|---|---:|---:|
| `abs` | absolut | absolut | 12,13 | 12,11 |
| `med14_tgt` | residual | absolut | **9,94** | **9,87** |
| `med14_feat` | absolut | anchored | 15,70 | 15,07 |

Transformasi target adalah mekanisme utama. Re-ekspresi fitur tanpa transformasi target justru merusak performa.

### 4.4 Ringkasan temuan

1. Pada validation, representasi absolut `e4` masih yang terbaik (`3,19`).
2. Pada OOD, model absolut nonlinear kolaps; `e5 last` turun ke `8,49` dan mengalahkan persistence.
3. Keunggulan `e5` berasal dari transformasi target, bukan dari fitur anchored.
4. Segmen ekstrem `≥100` dan minggu transisi belum terpecahkan.

---

## 5. Visualisasi dan Cakupannya

### 5.1 Chart prediksi per eksperimen dan model

Chart prediksi dibuat ulang dari prediksi tingkat kota, lalu dirata-ratakan ke 31 kota pada setiap `target_date`. Setiap eksperimen memiliki folder sendiri, dan setiap model memiliki file terpisah: `ridge.png`, `rf.png`, `xgb.png`, `xrfm.png`, dan `avg.png`.

| Split | Folder | Isi |
|---|---|---|
| Validation 2026 | `experiments/progress_figures/validation/e1/` … `e5/` | Actual mean vs prediction mean per model |
| OOD test 2026 | `experiments/progress_figures/ood/e1/` … `e5/` | Actual mean vs prediction mean per model |

Setiap chart menampilkan tiga garis: actual mean 31 kota, prediction mean model, dan persistence. Judul chart memuat MAE, RMSE, dan R² tingkat city-day. Indeks lengkap ada di `experiments/progress_figures/README.md`, dan metriknya di `experiments/progress_figures/metrics.csv`. Angka pada chart dihitung ulang dari prediksi, sehingga perbedaan pembulatan kecil terhadap tabel `perbandingan.md` dapat muncul.

Model terbaik pada masing-masing blok:

![e4 Simple Average validation](experiments/progress_figures/validation/e4/avg.png)

![e5 last Simple Average OOD](experiments/progress_figures/ood/e5/avg.png)

### 5.2 Figure lama dan cakupannya

Seluruh figure di bawah adalah visualisasi agregat dari hasil evaluasi, bukan sample acak. Tidak ada figure yang memilih satu kota secara acak.

| Figure | Cakupan | Model/arm | Isi | Catatan |
|---|---|---|---|---|
| `experiments/experiment4/figures/comparison_mae.png` | Validation `e4` | Ridge, RF, XGBoost, xRFM | MAE tiap model tunggal; garis putus-putus persistence `4,23` | Tidak menampilkan `e4` Simple Average `3,19`; angka ensemble ada di tabel |
| `experiments/experiment4/figures/eval_xgb.png` | Validation `e4` | XGBoost | Dashboard evaluasi XGBoost | Hanya XGBoost, bukan ensemble terbaik |
| `experiments/experiment4/figures/importance_xgb.png` | Validation `e4` | XGBoost | Permutation importance `ΔMAE` | Hanya XGBoost; ranking fitur, bukan performa model |
| `experiments/experiment5/figures/fig_mae_test.png` | OOD test | Semua arm dan model, termasuk `avg` | MAE per arm dan model; garis persistence `9,49` | Figure agregat utama untuk `e5`; `last` avg `8,49` terlihat di sini |
| `experiments/experiment5/figures/fig_delta_vs_abs.png` | OOD test | Semua arm dan model | Selisih MAE terhadap `abs`; negatif berarti lebih baik | Bukan sample acak; menunjukkan `last` lebih baik untuk RF/XGB/xRFM, tetapi tidak untuk Ridge |
| `experiments/experiment5/figures/fig_bias_by_period.png` | OOD test | Arm `med14`, semua model | Bias per periode onset: normal, transition, established, no_onset | **Bukan arm final `last`**; figure ini hanya menggambarkan bias arm `med14` |
| `experiments/experiment5/figures/fig_anchor_tracking.png` | OOD test | Anchor `last`, `med7`, `med14`, `med30` | Rata-rata harian 31 kota: actual vs anchor | Agregat 31 kota, bukan satu kota acak; menunjukkan anchor `last` paling dekat dengan actual |
| `experiments/experiment5/figures/fig_calibration_med14.png` | OOD test | Arm `med14`, semua model | Kalibrasi mean predicted vs mean actual | **Bukan arm final `last`**; hanya untuk ablasi/median anchor |

Catatan penting:

- `e4` terbaik adalah ensemble Avg, tetapi `comparison_mae.png` hanya menampilkan empat model tunggal. Figure tersebut tidak mewakili model terbaik `e4`; angka ensemble ada di tabel.
- `e5` terbaik adalah `last` Avg. Chart prediksinya ada di `experiments/progress_figures/ood/e5/avg.png`; figure kalibrasi atau residual khusus untuk `last` Avg belum ada. `fig_bias_by_period.png` dan `fig_calibration_med14.png` adalah arm `med14`, bukan `last`.
- `fig_anchor_tracking.png` adalah agregat 31 kota. Figure ini menjawab pertanyaan apakah anchor bergerak mengikuti level aktual, bukan pertanyaan performa model per kota.

---

## 6. Diskusi

`e4` menunjukkan bahwa fitur temporal dekat (`pm2_5_h23`, rolling, malam) adalah sinyal utama pada kondisi normal. Namun, model absolut nonlinear tidak dapat memprediksi nilai di atas maximum train. Ketika level OOD naik jauh, model menebak terlalu rendah, sehingga bias positif besar dan calibration slope > 1.

`e5` mengatasi masalah tersebut dengan membawa level lewat anchor dan memprediksi perubahan. Model tidak perlu menebak level absolut; ia hanya belajar arah dan besar perubahan harian. Akibatnya bias turun dari `+7,92` ke `+1,26` dan slope dari `1,89` ke `0,96` pada RF.

Trade-off-nya, `e5` sedikit lebih buruk pada validation (`3,31` vs `3,19`). Ini konsisten dengan desainnya: saat distribusi stabil, level absolut masih mudah diprediksi; saat distribusi bergeser, representasi perubahan lebih aman.

`e5` bukan solusi lengkap. Pada `≥100`, MAE `66,19` hampir sama dengan persistence `66,21`. Pada minggu transisi, MAE `12,31` hanya sedikit lebih baik dari `abs` `12,55`. Untuk early warning, model perlu fitur eksogen seperti hotspot, angin, dan cuaca `t+1`.

---

## 7. Keterbatasan

1. Magnitudo ekstrem `≥100 µg/m³` belum terpecahkan; performa setara persistence.
2. Minggu transisi onset belum terpecahkan; MAE `~12–13`.
3. Hanya satu blok OOD, yaitu musim karhutla Juni–November 2026.
4. Arm `last` dipilih post-hoc setelah hasil OOD diketahui.
5. `e5` hanya memakai Simple Average; Blend dan Stack belum dievaluasi.
6. Hyperparameter `e5` dibekukan dari `e4`; belum di-tune khusus target residual.
7. API rolling test belum dieksekusi.
8. CI bootstrap perlu diverifikasi ulang.
9. Data berasal dari CAMS, bukan sensor fisik; temuan berlaku pada karakteristik dataset ini.
10. Kolom `abs` pada `e5` adalah re-fit di pipeline `e5`, bukan objek `e4` yang identik.

---

## 8. Status dan Rencana

| Komponen | Status |
|---|---|
| Dataset dan EDA | Selesai |
| `e1`–`e4` + tuning + ensemble | Selesai |
| `e5` local-level anchor | Selesai |
| Benchmark OOD `e1`–`e5` | Selesai |
| Laporan `e5` dan perbandingan | Selesai |
| Rolling API test | Belum |
| Verifikasi ulang CI bootstrap | Belum |
| Fitur eksogen untuk onset | Belum |
| Final report polish | Sebagian; bagian API masih TODO |

Rencana berikutnya:

1. Menjalankan rolling 1-day-ahead API test lintas 31 kota.
2. Memverifikasi ulang CI block bootstrap.
3. Menambahkan fitur eksogen untuk onset: hotspot, angin, dan cuaca `t+1`.
4. Mengevaluasi Blend/Stack untuk `e5` bila waktu memungkinkan.
5. Merapikan laporan akhir dan memastikan seluruh angka konsisten dengan artefak.

---

## 9. Artefak

| Artefak | Lokasi |
|---|---|
| Ringkasan lintas eksperimen | `experiments/perbandingan.md` |
| Laporan `e5` | `experiments/experiment5/laporan.md` |
| Notebook `e5` | `experiments/experiment5/experiment5.ipynb` |
| Metrik `e5` | `experiments/experiment5/metrics/e5_metrics.csv` |
| Bootstrap `e5` | `experiments/experiment5/metrics/e5_bootstrap.csv` |
| Prediksi `e5` | `experiments/experiment5/metrics/e5_predictions.csv` |
| Benchmark OOD | `experiments/OOD/ood_benchmark.ipynb` |
| Chart prediksi per model | `experiments/progress_figures/` |
| Metrik chart prediksi | `experiments/progress_figures/metrics.csv` |
| Visualisasi data split dan batas train | `experiments/progress_figures/extrapolation_train_max.png` |
| Statistik data split dan batas train | `experiments/progress_figures/extrapolation_stats.csv` |
| Figure validation `e4` | `experiments/experiment4/figures/` |
| Figure OOD `e5` | `experiments/experiment5/figures/` |

---

## 10. Kesimpulan

1. `e4` Simple Average adalah model terbaik pada validation: MAE `3,19`, margin `-24,6%` vs persistence.
2. Model absolut nonlinear gagal pada OOD karhutla; `e5 last` Average mencapai MAE `8,49`, `+10,5%` vs persistence.
3. Keunggulan `e5` berasal dari transformasi target, bukan dari fitur anchored.
4. Segmen `≥100 µg/m³` dan minggu transisi masih menjadi pekerjaan berikutnya; API test belum dieksekusi.
