# Prototype <-> class maps across objectives (val list, mask_loss, suffix _protomap)

Tables: raw_hard = argmax of the raw teacher prototype similarity (head partition, same construction in every objective); raw_soft = softmax of the raw similarity at a fixed temperature; loss_joint = the joint the loss integrates over (assignment: q; softmap: S_T n_cloud/K); counts = argmax of the balanced target (legacy, not interpretable in softmap mode). I/H = I(class; prototype)/H(class) over labelled classes; purity = sum_k max_c P(c,k); eff.P = exp H(prototype).

## A. Per cell

| cell | group | mode | probe | LDA | eff.rank | raw_hard I/H | raw_hard purity | raw_hard eff.P | raw_soft I/H | raw_soft purity | raw_soft eff.P | loss_joint I/H | loss_joint purity | loss_joint eff.P | counts I/H | counts purity | counts eff.P |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform (Sc12.lr32) | objective | assignment | 0.4823 | 0.4326 | 88.5 | 0.253 | 0.536 | 3017 | 0.209 | 0.517 | 3702 | 0.125 | 0.499 | 3910 | 0.212 | 0.524 | 3214 |
| zipf (assignment) | objective | assignment | 0.4445 | 0.3973 | 67.3 | 0.151 | 0.502 | 26 | 0.147 | 0.500 | 37 | 0.110 | 0.490 | 68 | 0.132 | 0.498 | 28 |
| noghost | objective | assignment | 0.4862 | 0.4333 | 90.7 | 0.455 | 0.780 | 2931 | 0.393 | 0.765 | 3744 | 0.224 | 0.722 | 3924 | 0.390 | 0.755 | 3176 |
| visible | objective | assignment | 0.4865 | 0.4322 | 75.3 | 0.270 | 0.543 | 2672 | 0.197 | 0.518 | 3762 | 0.127 | 0.504 | 3889 | 0.211 | 0.527 | 3038 |
| softmap | objective | softmap | 0.5264 | 0.4758 | 87.4 | 0.100 | 0.489 | 3727 | 0.052 | 0.469 | 4020 | 0.027 | 0.459 | 4096 | 0.053 | 0.471 | 3951 |
| dos | objective | softmap | 0.5629 | 0.5082 | 72.5 | 0.138 | 0.500 | 2529 | 0.048 | 0.469 | 3797 | 0.025 | 0.471 | 4096 | 0.054 | 0.472 | 2673 |
| S C/36 | fit | assignment | 0.4239 | 0.3727 | 84.6 | 0.250 | 0.545 | 2991 | 0.193 | 0.521 | 3895 | 0.126 | 0.503 | 3969 | 0.199 | 0.528 | 3230 |
| M C/36 | fit | assignment | 0.4368 | - | - | 0.248 | 0.543 | 3006 | 0.193 | 0.522 | 3904 | 0.126 | 0.505 | 3978 | 0.200 | 0.529 | 3252 |
| L C/36 | fit | assignment | 0.4598 | - | - | 0.249 | 0.545 | 2981 | 0.196 | 0.523 | 3887 | 0.128 | 0.506 | 3970 | 0.202 | 0.531 | 3219 |
| M C/12 | fit | assignment | 0.4996 | - | - | 0.248 | 0.537 | 3044 | 0.202 | 0.518 | 3772 | 0.123 | 0.500 | 3947 | 0.206 | 0.524 | 3288 |
| L C/12 | fit | assignment | 0.5244 | - | - | 0.248 | 0.536 | 3280 | 0.203 | 0.520 | 3835 | 0.125 | 0.502 | 3981 | 0.205 | 0.523 | 3436 |
| XS C/4 | fit | assignment | 0.5208 | - | - | 0.300 | 0.547 | 3620 | 0.242 | 0.524 | 3993 | 0.151 | 0.501 | 4059 | 0.245 | 0.527 | 3751 |
| S C/4 | fit | assignment | 0.5562 | 0.5085 | 90.8 | 0.297 | 0.546 | 3788 | 0.248 | 0.526 | 4036 | 0.155 | 0.503 | 4073 | 0.250 | 0.530 | 3861 |
| M C/4 | fit | assignment | 0.5678 | 0.5198 | 105.1 | 0.294 | 0.545 | 3792 | 0.248 | 0.525 | 4026 | 0.159 | 0.503 | 4069 | 0.250 | 0.528 | 3877 |
| L C/4 | fit | assignment | 0.5915 | 0.5406 | 155.0 | 0.270 | 0.539 | 3813 | 0.227 | 0.521 | 4046 | 0.151 | 0.502 | 4078 | 0.232 | 0.525 | 3878 |
| S C | fit | assignment | 0.6061 | 0.5461 | 82.3 | 0.308 | 0.548 | 3683 | 0.266 | 0.528 | 4049 | 0.179 | 0.507 | 4077 | 0.272 | 0.535 | 3751 |
| L C (L0, untuned lr) | fit | assignment | 0.6672 | 0.6119 | 173.6 | 0.258 | 0.529 | 3727 | 0.220 | 0.515 | 4050 | 0.157 | 0.499 | 4080 | 0.225 | 0.519 | 3792 |

## B. Correlation with the probe (Pearson r / Spearman rho; n cells)

| quantity | all | objective cells | fit cells |
|---|---|---|---|
| raw_hard I_over_H_class | +0.07 / +0.31 (n=17) | -0.33 / -0.43 (n=6) | +0.49 / +0.57 (n=11) |
| raw_hard purity | -0.13 / -0.05 (n=17) | -0.21 / -0.43 (n=6) | -0.40 / -0.03 (n=11) |
| raw_soft I_over_H_class | +0.07 / +0.43 (n=17) | -0.52 / -0.60 (n=6) | +0.67 / +0.77 (n=11) |
| raw_soft purity | -0.14 / +0.05 (n=17) | -0.28 / -0.43 (n=6) | -0.09 / +0.14 (n=11) |
| loss_joint I_over_H_class | +0.13 / +0.36 (n=17) | -0.63 / -0.49 (n=6) | +0.79 / +0.76 (n=11) |
| loss_joint purity | -0.14 / -0.19 (n=17) | -0.25 / -0.43 (n=6) | -0.30 / -0.27 (n=11) |
| counts I_over_H_class | +0.08 / +0.42 (n=17) | -0.48 / -0.54 (n=6) | +0.66 / +0.75 (n=11) |
| counts purity | -0.14 / -0.19 (n=17) | -0.28 / -0.43 (n=6) | -0.30 / -0.24 (n=11) |
| eff.rank | +0.69 / +0.50 (n=12) | +0.10 / -0.03 (n=6) | +0.64 / +0.43 (n=6) |
| LDA | +1.00 / +0.97 (n=12) | +1.00 / +0.83 (n=6) | +1.00 / +1.00 (n=6) |
| held-out loss | -0.18 / -0.62 (n=17) | +0.03 / +0.09 (n=6) | -0.98 / -0.98 (n=11) |

## C. Class mass of the loss joint relative to the class frequency (the objective's reweighting of the classes)

| cell | proton | michel | delta | led | gamma | pion | muon | ghost |
|---|---|---|---|---|---|---|---|---|
| uniform (Sc12.lr32) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| zipf (assignment) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| noghost | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | nan |
| visible | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| softmap | 1.00 | 1.02 | 1.02 | 1.03 | 1.00 | 1.00 | 1.00 | 1.00 |
| dos | 0.89 | 1.38 | 1.30 | 1.73 | 1.04 | 0.94 | 0.94 | 1.03 |
| S C/4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

## D. Effective prototypes per class, raw_hard table (how many head cells a class spreads over)

| cell | proton | michel | delta | led | gamma | pion | muon | ghost |
|---|---|---|---|---|---|---|---|---|
| uniform (Sc12.lr32) | 1175 | 492 | 749 | 170 | 802 | 1434 | 2546 | 2834 |
| zipf (assignment) | 31 | 46 | 24 | 6 | 51 | 34 | 15 | 22 |
| noghost | 1131 | 468 | 593 | 137 | 709 | 1281 | 2567 | nan |
| visible | 885 | 497 | 654 | 140 | 761 | 1239 | 2129 | 2514 |
| softmap | 2798 | 1732 | 1534 | 281 | 2907 | 3212 | 3261 | 3631 |
| dos | 1317 | 1023 | 1381 | 254 | 1898 | 1795 | 1933 | 2529 |
| S C/36 | 1233 | 578 | 829 | 191 | 958 | 1471 | 2324 | 2846 |
| M C/36 | 1269 | 564 | 855 | 185 | 958 | 1494 | 2341 | 2851 |
| L C/36 | 1243 | 555 | 847 | 203 | 946 | 1498 | 2350 | 2790 |
| M C/12 | 1226 | 546 | 792 | 166 | 889 | 1486 | 2503 | 2866 |
| L C/12 | 1279 | 577 | 843 | 172 | 950 | 1580 | 2737 | 3077 |
| XS C/4 | 664 | 612 | 916 | 194 | 890 | 1230 | 2752 | 3440 |
| S C/4 | 777 | 650 | 986 | 190 | 929 | 1410 | 2866 | 3593 |
| M C/4 | 757 | 629 | 946 | 207 | 956 | 1350 | 2895 | 3601 |
| L C/4 | 929 | 644 | 1052 | 195 | 1156 | 1596 | 2908 | 3632 |
| S C | 476 | 391 | 1030 | 229 | 1072 | 1280 | 2657 | 3529 |
| L C (L0, untuned lr) | 737 | 205 | 1157 | 231 | 1288 | 1729 | 2908 | 3592 |

## E. Prototypes where the class has the plurality of the class-normalised share, raw_hard table

| cell | proton | michel | delta | led | gamma | pion | muon | ghost |
|---|---|---|---|---|---|---|---|---|
| uniform (Sc12.lr32) | 427 | 175 | 243 | 94 | 83 | 423 | 1541 | 673 |
| zipf (assignment) | 34 | 37 | 12 | 7 | 27 | 33 | 12 | 15 |
| noghost | 385 | 141 | 170 | 58 | 69 | 385 | 2345 | 0 |
| visible | 426 | 177 | 218 | 70 | 102 | 463 | 1372 | 732 |
| softmap | 532 | 394 | 396 | 222 | 228 | 474 | 769 | 207 |
| dos | 364 | 467 | 404 | 337 | 354 | 466 | 760 | 239 |
| S C/36 | 391 | 231 | 270 | 113 | 86 | 416 | 1357 | 773 |
| M C/36 | 411 | 209 | 283 | 117 | 96 | 401 | 1340 | 757 |
| L C/36 | 412 | 226 | 281 | 111 | 80 | 408 | 1374 | 703 |
| M C/12 | 417 | 194 | 258 | 90 | 95 | 410 | 1424 | 752 |
| L C/12 | 392 | 221 | 273 | 102 | 96 | 460 | 1412 | 716 |
| XS C/4 | 286 | 173 | 371 | 117 | 153 | 490 | 1339 | 675 |
| S C/4 | 302 | 179 | 384 | 118 | 184 | 485 | 1348 | 667 |
| M C/4 | 329 | 175 | 382 | 130 | 171 | 467 | 1293 | 705 |
| L C/4 | 390 | 215 | 374 | 131 | 160 | 493 | 1224 | 625 |
| S C | 224 | 162 | 340 | 140 | 267 | 486 | 1360 | 601 |
| L C (L0, untuned lr) | 259 | 144 | 272 | 143 | 254 | 662 | 1295 | 535 |

## F. Prototype capacity of the rare classes (raw_hard table): sum over proton+michel+delta+led of the effective prototypes, and of the plurality counts; balance = H(plurality share over classes)/ln(n classes)

| cell | probe | rare eff.P | rare plurality | balance | muon+ghost plurality |
|---|---|---|---|---|---|
| uniform (Sc12.lr32) | 0.4823 | 2586 | 939 | 0.808 | 2214 |
| zipf (assignment) | 0.4445 | 107 | 90 | 0.936 | 27 |
| noghost | 0.4862 | 2330 | 754 | 0.603 | 2345 |
| visible | 0.4865 | 2176 | 891 | 0.823 | 2104 |
| softmap | 0.5264 | 6345 | 1544 | 0.954 | 976 |
| dos | 0.5629 | 3975 | 1572 | 0.974 | 999 |
| S C/36 | 0.4239 | 2831 | 1005 | 0.841 | 2130 |
| M C/36 | 0.4368 | 2874 | 1020 | 0.846 | 2097 |
| L C/36 | 0.4598 | 2848 | 1030 | 0.840 | 2077 |
| M C/12 | 0.4996 | 2729 | 959 | 0.826 | 2176 |
| L C/12 | 0.5244 | 2870 | 988 | 0.838 | 2128 |
| XS C/4 | 0.5208 | 2385 | 947 | 0.856 | 2014 |
| S C/4 | 0.5562 | 2603 | 983 | 0.863 | 2015 |
| M C/4 | 0.5678 | 2538 | 1016 | 0.870 | 1998 |
| L C/4 | 0.5915 | 2820 | 1110 | 0.887 | 1849 |
| S C | 0.6061 | 2127 | 866 | 0.864 | 1961 |
| L C (L0, untuned lr) | 0.6672 | 2331 | 818 | 0.865 | 1830 |

- correlation with probe, rare eff.P: all +0.13 / -0.09 (n=17); objective +0.79 / +0.71 (n=6); fit -0.69 / -0.71 (n=11)
- correlation with probe, rare plurality: all +0.23 / +0.09 (n=17); objective +0.94 / +0.83 (n=6); fit -0.51 / -0.41 (n=11)
- correlation with probe, balance: all +0.24 / +0.50 (n=17); objective +0.36 / +0.60 (n=6); fit +0.69 / +0.73 (n=11)
