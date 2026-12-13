# 全局 leaderboard

按协议分榜。配置和配对基线都完成全部训练后，按最终 validation CE 升序排列。

## 08e694cd0517647a · 1,000,013,824 tokens

native · 8 层 × 512 · context 2048 · seed 42

| 配置 | 研究问题 | 最终 CE | ΔCE | 基线 |
|---|---|---:|---:|---|
| native-baseline-zero-s42-1b (7e37ab98) | [residual-mechanisms](residual-mechanisms/REPORT.md) | 3.16445 | 0.00000 | self |

## 09c92a717b71cb92 · 1,000,013,824 tokens

vanilla · 8 层 × 512 · context 2048 · seed 42

| 配置 | 研究问题 | 最终 CE | ΔCE | 基线 |
|---|---|---:|---:|---|
| chord-expiry-bypass-s42-1b (5f90d96a) | [chord-expiry-bypass](chord-expiry-bypass/REPORT.md) | 3.18482 | -0.01478 | 7337b20d |
| chord-static-six-v0-table-project-only-s42-1b (b05451da) | [chord-controls](chord-controls/REPORT.md) | 3.19273 | -0.00688 | 7337b20d |
| vanilla-source-channel-s42-1b (09ffba42) | [source-channel](source-channel/REPORT.md) | 3.19565 | -0.09700 | a2793a7e |
| chord-expiry-s42-1b (2b048087) | [chord-expiry](chord-expiry/REPORT.md) | 3.19817 | -0.00143 | 7337b20d |
| chord-token-dependent-v0-table-s42-1b (7337b20d) | [chord-initial-velocity](chord-initial-velocity/REPORT.md) | 3.19960 | 0.00264 | 2e37a95d |
| chord-ambient-v0-table-learned-mu-s42-1b-retry (d87100b0) | [chord-ambient-ablation](chord-ambient-ablation/REPORT.md) | 3.20028 | 0.00067 | 7337b20d |
| chord-token-dependent-v0-zero-ambient-s42-1b (011078b9) | [chord-velocity-geometry](chord-velocity-geometry/REPORT.md) | 3.20090 | -0.00633 | aa44a2d7 |
| vanilla-attnres-zero-s42-1b (d38f2bd0) | [residual-mechanisms](residual-mechanisms/REPORT.md) | 3.20451 | -0.08814 | a2793a7e |
| chord-token-dependent-v0-zero-parallel-transport-s42-1b (649f80ab) | [chord-velocity-geometry](chord-velocity-geometry/REPORT.md) | 3.20739 | 0.00016 | aa44a2d7 |
| vanilla-frame-write-expiry-s42-1b (d4dd9ef0) | [frame-write-expiry](frame-write-expiry/REPORT.md) | 3.21059 | -0.08207 | a2793a7e |
| vanilla-operator-probe-s42-1b (62aee5c4) | [operator-probe](operator-probe/REPORT.md) | 3.21497 | -0.07768 | a2793a7e |
| chord-ambient-v0-zero-fixed-mu0-s42-1b (96edc553) | [chord-ambient-ablation](chord-ambient-ablation/REPORT.md) | 3.21932 | 0.01842 | 011078b9 |
| vanilla-lexical-mogrifier-s42-1b-gate05 (512b3512) | [lexical-mogrifier](lexical-mogrifier/REPORT.md) | 3.22680 | -0.06585 | a2793a7e |
| vanilla-expiry-horizon-read-s42-1b (1c26e3e8) | [expiry-horizon-read](expiry-horizon-read/REPORT.md) | 3.22845 | -0.06420 | a2793a7e |
| vanilla-expiry-token-duration-s42-1b-gate05 (b56b1e82) | [learned-expiry-duration](learned-expiry-duration/REPORT.md) | 3.22899 | -0.06366 | a2793a7e |
| vanilla-lexical-observation-s42-1b (e8597468) | [lexical-depth-observation](lexical-depth-observation/REPORT.md) | 3.22901 | -0.06364 | a2793a7e |
| vanilla-expiry-layer-duration-s42-1b-gate05 (d1757ccd) | [learned-expiry-duration](learned-expiry-duration/REPORT.md) | 3.23065 | -0.06200 | a2793a7e |
| vanilla-frame-transport-s42-1b (2d390a25) | [frame-transport](frame-transport/REPORT.md) | 3.23343 | -0.05923 | a2793a7e |
| vanilla-depth-changepoint-s42-1b-gate05 (56e18058) | [depth-changepoint](depth-changepoint/REPORT.md) | 3.23613 | -0.05652 | a2793a7e |
| vanilla-writer-expiry-no-ve-s42-1b (1f957f89) | [writer-expiry](writer-expiry/REPORT.md) | 3.23666 | -0.05599 | a2793a7e |
| vanilla-mhc-zero-s42-1b (b4e0525d) | [residual-mechanisms](residual-mechanisms/REPORT.md) | 3.23794 | -0.05472 | a2793a7e |
| vanilla-depth-slope-values-s42-1b (5227dfb4) | [depth-slope-values](depth-slope-values/REPORT.md) | 3.25097 | -0.04168 | a2793a7e |
| vanilla-depth-regression-s42-1b (51e54c84) | [depth-regression](depth-regression/REPORT.md) | 3.25457 | -0.03808 | a2793a7e |
| vanilla-final-latent-k1-lambda01-s42-1b (db3a8811) | [future-latent-final-target](failure.md#idea-future-latent-final-target) | 3.28063 | -0.01202 | a2793a7e |
| vanilla-baseline-zero-s42-1b (a2793a7e) | [residual-mechanisms](residual-mechanisms/REPORT.md) | 3.29265 | 0.00000 | self |
| vanilla-ffn-depth-learned-query-s42-1b (60d0ce3f) | [ffn-depth-learned-query](failure.md#idea-ffn-depth-learned-query) | 3.29619 | 0.00354 | a2793a7e |
| vanilla-union-reference-10m-s42-1b (0155b548) | [procedural-pretraining](failure.md#idea-procedural-pretraining) | 3.31046 | 0.01780 | a2793a7e |

## 7ef4a740d935c6f3 · 1,000,013,824 tokens

vanilla · 8 层 × 512 · context 2048 · seed 42

| 配置 | 研究问题 | 最终 CE | ΔCE | 基线 |
|---|---|---:|---:|---|
| chord-token-ve-d8-w512-s42-1b (f54e66c0) | [chord-value-embeddings](chord-value-embeddings/REPORT.md) | 3.15306 | -0.07748 | ff02097b |
| chord-static-ve-d8-w512-s42-1b (cc012e72) | [chord-value-embeddings](chord-value-embeddings/REPORT.md) | 3.15334 | -0.07720 | ff02097b |
| vanilla-ve-writer-expiry-s42-1b (1b27a757) | [writer-expiry](writer-expiry/REPORT.md) | 3.18099 | -0.04955 | ff02097b |
| vanilla-ve-d8-w512-s42-1b (ff02097b) | [chord-value-embeddings](chord-value-embeddings/REPORT.md) | 3.23054 | 0.00000 | self |
| vanilla-lexical-signature-s42-1b (683a4773) | [lexical-signature-values](failure.md#idea-lexical-signature-values) | 3.24498 | 0.01444 | ff02097b |

## 8bf9cd9a87eb397f · 1,000,013,824 tokens

vanilla · 64 层 × 256 · context 2048 · seed 42

| 配置 | 研究问题 | 最终 CE | ΔCE | 基线 |
|---|---|---:|---:|---|
| chord-static-d64-w256-s42-1b (5b262aec) | [chord-depth-scaling](chord-depth-scaling/REPORT.md) | 3.20656 | -0.05645 | ef145487 |
| chord-token-d64-w256-s42-1b (77fd2ffb) | [chord-depth-scaling](chord-depth-scaling/REPORT.md) | 3.20807 | -0.05493 | ef145487 |
| vanilla-d64-w256-s42-1b (ef145487) | [chord-depth-scaling](chord-depth-scaling/REPORT.md) | 3.26301 | 0.00000 | self |

## e5e20c74f7a4f8e6 · 1,000,013,824 tokens

vanilla · 32 层 × 256 · context 2048 · seed 42

| 配置 | 研究问题 | 最终 CE | ΔCE | 基线 |
|---|---|---:|---:|---|
| chord-static-d32-w256-s42-1b (4c957bcf) | [chord-depth-scaling](chord-depth-scaling/REPORT.md) | 3.27663 | -0.10535 | 3a0a6b89 |
| chord-token-d32-w256-s42-1b (38c821a6) | [chord-depth-scaling](chord-depth-scaling/REPORT.md) | 3.28775 | -0.09422 | 3a0a6b89 |
| vanilla-d32-w256-s42-1b (3a0a6b89) | [chord-depth-scaling](chord-depth-scaling/REPORT.md) | 3.38197 | 0.00000 | self |

## f4be7ab7c4b8b8ec · 1,000,013,824 tokens

vanilla · 128 层 × 256 · context 2048 · seed 42

| 配置 | 研究问题 | 最终 CE | ΔCE | 基线 |
|---|---|---:|---:|---|
| chord-static-d128-w256-s42-1b (f15cafe7) | [chord-depth-scaling](chord-depth-scaling/REPORT.md) | 3.13407 | -0.05831 | 4ec91d5b |
| chord-token-d128-w256-s42-1b (812a8a2b) | [chord-depth-scaling](chord-depth-scaling/REPORT.md) | 3.14727 | -0.04511 | 4ec91d5b |
| vanilla-d128-w256-s42-1b (4ec91d5b) | [chord-depth-scaling](chord-depth-scaling/REPORT.md) | 3.19238 | 0.00000 | self |
