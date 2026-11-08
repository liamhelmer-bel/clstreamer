# Measured tables

Generated with `python scripts/report.py`; see [REPORT.md](REPORT.md) for interpretation.

## CPU: identical test splits, four threads, batch 32

| Task | Method | Accuracy | Macro F1 | Records/s | CPU ms/record | CPU % (one core = 100) | Single p50 ms | Single p95 ms | Batch p50 ms | Batch p95 ms | Incremental RSS MiB | Model MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bgl | decoder_full_last | 0.990 | 0.728 | 163.674 | 16.691 | 273.659 | 26.338 | 29.783 | 191.409 | 220.469 | 573.637 | 513.232 |
| bgl | decoder_int8_refit | 0.999 | 0.973 | 2,720.084 | 0.833 | 227.611 | 2.814 | 3.145 | 11.407 | 14.394 | 407.258 | 128.329 |
| bgl | decoder_pooling_refined | 0.999 | 0.973 | 803.124 | 3.296 | 259.997 | 5.679 | 7.336 | 39.718 | 48.879 | 493.773 | 189.048 |
| bgl | minilm_int8_refit | 0.996 | 0.911 | 4,446.847 | 0.541 | 242.220 | 2.239 | 3.144 | 6.840 | 10.471 | 170.105 | 55.911 |
| bgl | minilm_linear | 0.999 | 0.973 | 1,510.743 | 1.755 | 263.753 | 3.166 | 4.015 | 20.788 | 24.977 | 176.320 | 86.681 |
| bgl | minilm_supervised_finetune | 0.999 | 0.973 | 1,354.448 | 1.931 | 263.668 | 3.178 | 4.210 | 22.072 | 31.005 | 141.586 | 86.681 |
| bgl | tfidf_char | 0.986 | 0.497 | 62,208.311 | 0.016 | 100.975 | 0.207 | 0.225 | 0.508 | 0.557 | 6.855 | 0.588 |
| bgl | tfidf_word | 0.992 | 0.784 | 119,431.635 | 0.009 | 101.770 | 0.194 | 0.210 | 0.264 | 0.285 | 2.609 | 0.100 |
| clinc | decoder_int8_refit | 0.794 | 0.798 | 270.718 | 10.801 | 299.331 | 12.572 | 14.687 | 116.615 | 146.625 | 1,090.629 | 209.632 |
| clinc | decoder_pooling_refined | 0.903 | 0.902 | 49.352 | 54.192 | 269.087 | 27.797 | 35.927 | 633.472 | 795.219 | 584.105 | 513.232 |
| clinc | minilm_int8_refit | 0.981 | 0.981 | 2,162.007 | 1.211 | 283.301 | 1.919 | 2.712 | 14.762 | 18.978 | 146.914 | 55.911 |
| clinc | minilm_linear | 0.981 | 0.981 | 589.091 | 4.761 | 295.451 | 3.610 | 5.089 | 52.910 | 65.871 | 149.516 | 86.681 |
| clinc | minilm_supervised_finetune | 0.981 | 0.981 | 554.975 | 4.869 | 289.710 | 3.233 | 3.900 | 57.155 | 67.623 | 139.867 | 86.681 |
| clinc | tfidf_char | 0.958 | 0.958 | 28,385.485 | 0.036 | 100.979 | 0.232 | 0.276 | 1.109 | 1.267 | 6.855 | 0.895 |
| clinc | tfidf_word | 0.947 | 0.947 | 81,737.530 | 0.012 | 100.629 | 0.202 | 0.223 | 0.391 | 0.421 | 2.953 | 0.177 |
| csic | decoder_int8_refit | 0.679 | 0.650 | 27.970 | 95.665 | 268.310 | 31.687 | 43.182 | 1,125.937 | 1,216.010 | 1,218.418 | 209.632 |
| csic | decoder_pooling_refined | 0.735 | 0.722 | 9.684 | 293.544 | 283.757 | 102.264 | 128.856 | 3,322.074 | 3,346.067 | 702.992 | 513.232 |
| csic | minilm_int8_refit | 0.645 | 0.617 | 282.088 | 9.529 | 266.992 | 4.590 | 6.763 | 112.670 | 131.754 | 229.906 | 55.911 |
| csic | minilm_linear | 0.668 | 0.643 | 96.398 | 29.705 | 284.597 | 11.524 | 15.283 | 334.984 | 350.499 | 251.297 | 86.681 |
| csic | minilm_supervised_finetune | 0.750 | 0.733 | 93.509 | 30.100 | 281.987 | 11.208 | 15.037 | 341.375 | 355.449 | 240.977 | 86.681 |
| csic | tfidf_char | 0.792 | 0.790 | 8,587.556 | 0.118 | 100.703 | 0.352 | 0.430 | 3.687 | 4.656 | 15.672 | 1.310 |
| csic | tfidf_word | 0.769 | 0.768 | 42,681.782 | 0.024 | 100.562 | 0.211 | 0.230 | 0.698 | 1.035 | 3.117 | 0.299 |

## Radeon 8060S: same model configurations

| Task | Method | Precision | Accuracy | Macro F1 | Records/s | CPU ms/record | Single p50 ms | Single p95 ms | Batch p50 ms | Batch p95 ms | GPU peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bgl | decoder_pooling_refined | bfloat16 | 0.999 | 0.973 | 3,489.117 | 0.297 | 6.683 | 7.170 | 9.042 | 10.078 | 214.349 |
| bgl | decoder_pooling_refined | float32 | 0.999 | 0.973 | 1,433.174 | 0.720 | 19.091 | 20.369 | 21.861 | 23.528 | 315.068 |
| bgl | minilm_linear | bfloat16 | 0.999 | 0.973 | 5,037.294 | 0.207 | 5.498 | 5.614 | 6.312 | 6.633 | 144.593 |
| bgl | minilm_linear | float32 | 0.999 | 0.973 | 1,854.151 | 0.551 | 15.969 | 16.293 | 17.205 | 17.770 | 186.718 |
| clinc | decoder_pooling_refined | bfloat16 | 0.900 | 0.899 | 979.468 | 1.075 | 30.310 | 30.849 | 32.549 | 34.047 | 356.974 |
| clinc | decoder_pooling_refined | float32 | 0.903 | 0.902 | 296.358 | 3.723 | 89.871 | 92.800 | 105.199 | 127.827 | 622.848 |
| clinc | minilm_linear | bfloat16 | 0.981 | 0.981 | 4,726.058 | 0.216 | 5.568 | 5.757 | 6.716 | 7.027 | 135.021 |
| clinc | minilm_linear | float32 | 0.981 | 0.981 | 1,727.485 | 0.590 | 16.302 | 17.117 | 18.538 | 19.517 | 179.559 |
| csic | decoder_pooling_refined | bfloat16 | 0.732 | 0.718 | 226.849 | 5.074 | 29.796 | 43.068 | 141.020 | 141.956 | 443.627 |
| csic | decoder_pooling_refined | float32 | 0.735 | 0.722 | 41.337 | 34.102 | 88.518 | 91.578 | 773.442 | 789.559 | 710.421 |
| csic | minilm_linear | bfloat16 | 0.671 | 0.647 | 1,352.136 | 0.754 | 6.782 | 8.520 | 23.706 | 26.388 | 218.755 |
| csic | minilm_linear | float32 | 0.671 | 0.647 | 325.652 | 3.116 | 16.333 | 18.024 | 98.172 | 99.974 | 261.793 |

## CPU thread sweep: CLINC

| Method | Threads | Records/s | CPU ms/record | CPU % (one core = 100) |
| --- | --- | --- | --- | --- |
| decoder_pooling_refined | 1 | 21.721 | 46.347 | 100.775 |
| decoder_pooling_refined | 4 | 49.352 | 54.192 | 269.087 |
| decoder_pooling_refined | 8 | 87.059 | 63.029 | 553.764 |
| minilm_linear | 1 | 244.279 | 4.140 | 100.991 |
| minilm_linear | 4 | 589.091 | 4.761 | 295.451 |
| minilm_linear | 8 | 978.224 | 5.513 | 578.968 |

## First run and pooling/precision ablations

| Task | Method | Depth | Pooling | Validation F1 | Test F1 | Test accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| bgl | decoder_full_last | 30 | last | 0.654 | 0.728 | 0.990 |
| bgl | decoder_truncated_last | 30 | last | 0.654 | 0.728 | 0.990 |
| bgl | decoder_lowrank4 | 30 | last | 0.654 | 0.497 | 0.986 |
| bgl | decoder_pooling_refined | 6 | mean | 0.654 | 0.973 | 0.999 |
| bgl | decoder_int8 | 6 | mean | — | 0.664 | 0.989 |
| csic | decoder_full_last | 30 | last | 0.752 | 0.722 | 0.735 |
| csic | decoder_truncated_last | 30 | last | 0.752 | 0.722 | 0.735 |
| csic | decoder_lowrank4 | 30 | last | 0.775 | 0.746 | 0.754 |
| csic | decoder_pooling_refined | 30 | last | 0.752 | 0.722 | 0.735 |
| csic | decoder_int8 | 30 | last | — | 0.523 | 0.637 |
| clinc | decoder_full_last | 30 | last | 0.954 | 0.902 | 0.903 |
| clinc | decoder_truncated_last | 30 | last | 0.954 | 0.902 | 0.903 |
| clinc | decoder_lowrank4 | 30 | last | 0.879 | 0.845 | 0.847 |
| clinc | decoder_pooling_refined | 30 | last | 0.954 | 0.902 | 0.903 |
| clinc | decoder_int8 | 30 | last | — | 0.650 | 0.661 |

## Rare anomaly metrics: BGL

| Method | Precision | Recall | FPR | Average precision | ROC AUC |
| --- | --- | --- | --- | --- | --- |
| decoder_full_last | 1.000 | 0.300 | 0.000 | 0.991 | 1.000 |
| decoder_int8_refit | 1.000 | 0.900 | 0.000 | 0.971 | 0.999 |
| decoder_pooling_refined | 1.000 | 0.900 | 0.000 | 0.919 | 0.994 |
| minilm_int8_refit | 1.000 | 0.700 | 0.000 | 1.000 | 1.000 |
| minilm_linear | 1.000 | 0.900 | 0.000 | 0.983 | 1.000 |
| minilm_supervised_finetune | 1.000 | 0.900 | 0.000 | 0.983 | 1.000 |
| tfidf_char | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| tfidf_word | 1.000 | 0.400 | 0.000 | 1.000 | 1.000 |

## BGL validation-chosen decision thresholds

| Method | Threshold selection | Threshold | Test F1 | Precision | Recall | Test FPR | TP | FP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tfidf_word | default | 0.500 | 0.784 | 1.000 | 0.400 | 0.000 | 4 | 0 |
| tfidf_word | validation_max_macro_f1 | 0.038 | 0.015 | 0.014 | 1.000 | 0.999 | 10 | 711 |
| tfidf_word | validation_fpr_1pct | 0.038 | 0.015 | 0.014 | 1.000 | 0.999 | 10 | 711 |
| tfidf_char | default | 0.500 | 0.497 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| tfidf_char | validation_max_macro_f1 | 0.039 | 0.954 | 0.833 | 1.000 | 0.003 | 10 | 2 |
| tfidf_char | validation_fpr_1pct | 0.039 | 0.954 | 0.833 | 1.000 | 0.003 | 10 | 2 |
| minilm_linear | default | 0.500 | 0.973 | 1.000 | 0.900 | 0.000 | 9 | 0 |
| minilm_linear | validation_max_macro_f1 | 0.017 | 0.949 | 0.900 | 0.900 | 0.001 | 9 | 1 |
| minilm_linear | validation_fpr_1pct | 0.016 | 0.949 | 0.900 | 0.900 | 0.001 | 9 | 1 |
| minilm_int8_refit | default | 0.500 | 0.911 | 1.000 | 0.700 | 0.000 | 7 | 0 |
| minilm_int8_refit | validation_max_macro_f1 | 0.014 | 0.928 | 0.818 | 0.900 | 0.003 | 9 | 2 |
| minilm_int8_refit | validation_fpr_1pct | 0.013 | 0.954 | 0.833 | 1.000 | 0.003 | 10 | 2 |
| decoder_pooling_refined | default | 0.500 | 0.973 | 1.000 | 0.900 | 0.000 | 9 | 0 |
| decoder_pooling_refined | validation_max_macro_f1 | 0.011 | 0.040 | 0.014 | 1.000 | 0.973 | 10 | 693 |
| decoder_pooling_refined | validation_fpr_1pct | 0.010 | 0.019 | 0.014 | 1.000 | 0.994 | 10 | 708 |
| decoder_int8_refit | default | 0.500 | 0.973 | 1.000 | 0.900 | 0.000 | 9 | 0 |
| decoder_int8_refit | validation_max_macro_f1 | 0.024 | 0.209 | 0.018 | 1.000 | 0.764 | 10 | 544 |
| decoder_int8_refit | validation_fpr_1pct | 0.023 | 0.190 | 0.017 | 1.000 | 0.791 | 10 | 563 |

## Supervised MiniLM fine-tuning

| Task | Selected epoch | Validation F1 | Test F1 | Accuracy | Fit wall s | Fit CPU s | Records/s GPU | CPU ms/record |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bgl | 0 | 0.654 | 0.973 | 0.999 | 34.549 | 35.350 | 1,857.223 | 0.545 |
| clinc | 0 | 0.971 | 0.981 | 0.981 | 13.672 | 14.426 | 1,536.122 | 0.659 |
| csic | 8 | 0.739 | 0.733 | 0.750 | 38.344 | 39.327 | 325.781 | 3.121 |

## Confidence cascade

| Task | Validation route target | Actual test routed fraction | Test F1 |
| --- | --- | --- | --- |
| bgl | cascade_10pct | 0.999 | 0.973 |
| bgl | cascade_25pct | 0.999 | 0.973 |
| bgl | cascade_50pct | 0.999 | 0.973 |
| csic | cascade_10pct | 0.128 | 0.785 |
| csic | cascade_25pct | 0.282 | 0.795 |
| csic | cascade_50pct | 0.511 | 0.759 |
| clinc | cascade_10pct | 0.117 | 0.950 |
| clinc | cascade_25pct | 0.206 | 0.947 |
| clinc | cascade_50pct | 0.483 | 0.941 |

## CLINC out-of-scope detection

| Detector | PCA rank | OOD AUROC | ID acceptance | OOS recall |
| --- | --- | --- | --- | --- |
| pca_residual_4 | 4 | 0.768 | 0.972 | 0.233 |
| pca_residual_0.95 | 108 | 0.880 | 0.969 | 0.367 |
| one_minus_max_probability | — | 0.855 | 0.919 | 0.430 |
| tfidf_word_confidence | — | 0.944 | 0.981 | 0.503 |
| tfidf_char_confidence | — | 0.969 | 0.956 | 0.790 |
| minilm_confidence | — | 0.980 | 0.961 | 0.843 |
| minilm_residual_4 | — | 0.945 | 0.967 | 0.630 |
| minilm_residual_0.95 | — | 0.977 | 0.964 | 0.863 |

## HTTP input refinements (exploratory)

| Method | Token limit | URL decode | Validation F1 | Test F1 | Accuracy | Truncated fraction | Records/s | Device |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tfidf_word | 0 | True | 0.707 | 0.708 | 0.709 | 0.000 | 46,062.328 | cpu |
| tfidf_char | 0 | True | 0.756 | 0.743 | 0.745 | 0.000 | 8,831.582 | cpu |
| decoder | 128 | True | 0.735 | 0.728 | 0.741 | 0.379 | 40.816 | cuda |
| decoder | 256 | False | 0.777 | 0.777 | 0.787 | 0.007 | 24.986 | cuda |
| decoder | 256 | True | 0.778 | 0.778 | 0.788 | 0.005 | 28.501 | cuda |
| minilm | 128 | True | 0.598 | 0.601 | 0.629 | 0.365 | 329.641 | cuda |
| minilm | 256 | False | 0.653 | 0.667 | 0.688 | 0.005 | 234.187 | cuda |
| minilm | 256 | True | 0.601 | 0.611 | 0.641 | 0.005 | 265.137 | cuda |
