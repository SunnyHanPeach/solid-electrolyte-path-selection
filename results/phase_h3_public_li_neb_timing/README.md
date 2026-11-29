# 公开锂迁移路径的 DFT 计时审计

审计日期为 2026 年 11 月 29 日（北京时间）。本轮从公开 VASP 文件提取作业时长、并行设置和能量轮廓。此前的公开网格倍率只用于估计单步运行时间，这里直接核算已经发生的路径作业。 [历史成本模型](../phase_h3_public_cost/README.md)

两份归档共复算 205 份 OUTCAR，在 23 个归档路径组中核实 19 组对应的并行作业成本和方向化能垒。18 组同时具有两个端点的可计费作业日志。同一迁移路径的多套计算设置各有计时，材料家族数量按实际材料计算。

## SAI-MAT 的 Li₃PO₄ 案例

本地公开归档中的首批 27 份 OUTCAR 对应两条迁移路径的三套计算设置。每套均找到七张内部图像对应的一次 CI-NEB 和两个独立运行的端点作业。27 张图像的最终能量以及 21 张内部图像的时间和每图像核数均与本地随附的 `audit.csv` 一致。原始日志和 INCAR 另外与作者仓库固定版本的 Git 文件哈希核对。 [作者归档](https://github.com/sai-mat-group/migration-barriers-project-public/tree/f74e882287c64e93f6a6bb74c3645d87728d68a0) · [研究论文](https://doi.org/10.1038/s41524-022-00837-0)

| 路径和设置 | 内部图像最长时长（小时） | CI-NEB 核时估计 | 两端点核时 | 已归档阶段核时估计 | A→B 能垒（eV） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 路径 I，GGA | 1.448 | 1,459.81 | 48.36 | 1,508.17 | 0.50947 |
| 路径 II，GGA | 1.599 | 1,611.93 | 48.18 | 1,660.11 | 0.37571 |
| 路径 I，SCAN | 1.539 | 1,551.77 | 122.64 | 1,674.41 | 0.50302 |

以上三次 CI-NEB 的日志均列出全作业 1,008 核、每图像 144 核，启动时间相差至多 1 秒。作业时间取最长图像时长，核时按该时长乘 1,008 核估计。端点时长按各自作业单独计算。该口径覆盖归档可见的阶段。调度器分配、前置优化、失败和续算的完整记录仍缺失。作者另有以 GGA 为基准的相对时间图，其中包含用已收敛 NEB 加单点推算的项目，可用于相对比较。 [论文图 7](https://sai-mat-group.github.io/pdfs/papers/devi-npjcm-2022.pdf#page=10) · [补充材料 S1–S2](https://sai-mat-group.github.io/pdfs/papers/devi-npjcm-2022-si.pdf#page=2)

该固定版本的锂体系目录中共盘点到 384 份 OUTCAR，分属 45 个目录。覆盖 Li₃PO₄、LiCoO₂、LiFePO₄、LiMn₂O₄，包含不同泛函、端点、NEB 图像和部分续算记录。本轮另从固定版本取回 Li₃PO₄ 路径 I（NO_NELECT / SCAN_CI）以及 LiMn₂O₄ 的 GGA、SCAN 三套作业。第一套只有内部图像的成本通过分组核验，另外两套也能计入两端点。 [公开 Git 文件清单](https://api.github.com/repos/sai-mat-group/migration-barriers-project-public/git/trees/f74e882287c64e93f6a6bb74c3645d87728d68a0?recursive=1)

## Materials Cloud 的锂钛氧化物案例

发布的 `neb.tar.gz` 与目录 MD5 一致。13 条分段或独立跃迁均配有内部图像和端点作业，已归档阶段的估计成本为 125.83–983.58 核时。逐图像相对能量和发布的 `neb.dat` 均在 1.1 微电子伏以内一致。两条拼接曲线的原始日志保留其来源，成本归入可核实的实际跃迁作业。 [Materials Cloud 原始文件](https://archive.materialscloud.org/records/1etna-5se79)

13 条路径引用端点作业 26 次，其中只有 16 份不同的原始日志。按路径直接相加为 5,147.95 核时，按日志哈希对同一端点作业只扣一次后为 5,050.03 核时，差 97.92 核时。逐路径表保留两端点的哈希和成本，可重建任意子集的端点复用账本。

## 回测使用范围

本机核验的 nebDFT2k 压缩包有轨迹和索引，清单里没有 OUTCAR、OSZICAR、vasprun 或作业日志。当前尚未把这里的已计时公开路径与项目冻结的 20 条候选逐跳对齐，所以项目候选的成本列仍采用原来的情景估计。以公开实测成本运行的策略回测需要带时间的候选路径和可对齐的训练标签。带标签但缺时间的路径可继续用于估算预算回测。 [LiTraj 原始数据说明](https://github.com/AIRI-Institute/LiTraj#nebdft2k-dataset) · [冻结的项目候选](../phase_h2_design_freeze/README.md)

本项目的 QE-a 和同机短测提供平台对照。VASP 日志估计的 CPU 核时与 QE 的 GPU 占用时间分别保留原单位。

## 复算

`outcar_timings.csv` 保存每份原始日志的成员名、解压后 SHA-256、VASP 核数、启动时间、迭代数、能量及停止标记。`path_timing.csv` 保存路径级覆盖、成本和方向化能垒。`summary.json` 记录输入哈希、覆盖计数和共享端点去重后的总成本。复算时对已有公开 SAI-MAT 本地压缩包使用 `--saimat`，对作者 Git 树和另取回的文件分别使用 `--saimat-tree`、`--saimat-extra`，对发布的 `neb.tar.gz` 使用 `--titanate`。 [提取脚本](../../src/audit_public_li_neb_timing.py)
