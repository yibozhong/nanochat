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
| chord-token-dependent-v0-table-s42-1b (7337b20d) | [chord-initial-velocity](chord-initial-velocity/REPORT.md) | 3.19960 | 0.00264 | 2e37a95d |
| chord-token-dependent-v0-zero-ambient-s42-1b (011078b9) | [chord-velocity-geometry](chord-velocity-geometry/REPORT.md) | 3.20090 | -0.00633 | aa44a2d7 |
| vanilla-attnres-zero-s42-1b (d38f2bd0) | [residual-mechanisms](residual-mechanisms/REPORT.md) | 3.20451 | -0.08814 | a2793a7e |
| chord-token-dependent-v0-zero-parallel-transport-s42-1b (649f80ab) | [chord-velocity-geometry](chord-velocity-geometry/REPORT.md) | 3.20739 | 0.00016 | aa44a2d7 |
| vanilla-expiry-horizon-read-s42-1b (1c26e3e8) | [expiry-horizon-read](expiry-horizon-read/REPORT.md) | 3.22845 | -0.06420 | a2793a7e |
| vanilla-lexical-observation-s42-1b (e8597468) | [lexical-depth-observation](lexical-depth-observation/REPORT.md) | 3.22901 | -0.06364 | a2793a7e |
| vanilla-frame-transport-s42-1b (2d390a25) | [frame-transport](frame-transport/REPORT.md) | 3.23343 | -0.05923 | a2793a7e |
| vanilla-writer-expiry-no-ve-s42-1b (1f957f89) | [writer-expiry](writer-expiry/REPORT.md) | 3.23666 | -0.05599 | a2793a7e |
| vanilla-mhc-zero-s42-1b (b4e0525d) | [residual-mechanisms](residual-mechanisms/REPORT.md) | 3.23794 | -0.05472 | a2793a7e |
| vanilla-depth-slope-values-s42-1b (5227dfb4) | [depth-slope-values](depth-slope-values/REPORT.md) | 3.25097 | -0.04168 | a2793a7e |
| vanilla-depth-regression-s42-1b (51e54c84) | [depth-regression](depth-regression/REPORT.md) | 3.25457 | -0.03808 | a2793a7e |
| vanilla-baseline-zero-s42-1b (a2793a7e) | [residual-mechanisms](residual-mechanisms/REPORT.md) | 3.29265 | 0.00000 | self |

## 7ef4a740d935c6f3 · 1,000,013,824 tokens

vanilla · 8 层 × 512 · context 2048 · seed 42

| 配置 | 研究问题 | 最终 CE | ΔCE | 基线 |
|---|---|---:|---:|---|
| chord-token-ve-d8-w512-s42-1b (f54e66c0) | [chord-value-embeddings](chord-value-embeddings/REPORT.md) | 3.15306 | -0.07748 | ff02097b |
| chord-static-ve-d8-w512-s42-1b (cc012e72) | [chord-value-embeddings](chord-value-embeddings/REPORT.md) | 3.15334 | -0.07720 | ff02097b |
| vanilla-ve-writer-expiry-s42-1b (1b27a757) | [writer-expiry](writer-expiry/REPORT.md) | 3.18099 | -0.04955 | ff02097b |
| vanilla-ve-d8-w512-s42-1b (ff02097b) | [chord-value-embeddings](chord-value-embeddings/REPORT.md) | 3.23054 | 0.00000 | self |
| vanilla-lexical-signature-s42-1b (683a4773) | [lexical-signature-values](lexical-signature-values/REPORT.md) | 3.24498 | 0.01444 | ff02097b |
