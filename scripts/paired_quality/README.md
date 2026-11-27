# 双 Piper 配对质检

入口为 `run.py`。输入为已生成且按源帧对齐的 EgoWhale × Ego2Robot 配对清单，字段沿用 fixed500 的 `paired_manifest.csv`。Ego2Robot 侧需保留 `training_data_Piper_shoulders.npz`、相机文件及手部、动作和平滑中间产物。当前入口支持完整源帧顺序的配对，遇到非恒等帧映射会记录测量失败。

```bash
python scripts/paired_quality/run.py \
  --manifest /path/to/paired_manifest.csv \
  --baseline-code /path/to/frozen/ego2robot \
  --piper-assets /path/to/piper-assets.sha256 \
  --calibration /path/to/calibration.csv \
  --output /path/to/new/quality_run
```

在有 NumPy、SciPy、h5py、MuJoCo 和可用离屏渲染环境的机器运行。默认使用 EGL，可通过 `MUJOCO_GL` 选择现有环境支持的后端。固定提交为 `244a4ee02f02b2e93e94a81f27963597e0815ce6`。启动时校验处理器、导出代码和 Piper 资产的 SHA-256。输出目录须为本次独立目录。原始清单、代码和生成产物只读。

## L1 公开代码口径

将两条管线的实际关节与基座回放到官方双 Piper 模型。用同源 Ego2Robot 产物记录的最终求解目标 `action_pos` 和手部有效性作共同参考。包括少于三帧有效手时官方基座搜索的缺席分支。对缺席臂，两侧共用该源片段记录的备用目标误差，保留官方掩码对这些输入的处理方式。可见像素作诊断；最终判定由固定提交的双臂聚合与稳定性代码产生。无效帧占比达到 60% 时，按公开导出默认规则剔除。

核验表保留 Ego2Robot 原生结果、用其记录信号重算的帧差、用实际轨迹回放后的帧差，以及回放末端与原生注释的偏差。逐帧证据包含实际/判定误差、手部有效性、可见性、覆盖率和跨臂接触数。

## L2 论文近似复现

校准表仅需 `source_episode`、`baseline_trajectory` 和 `baseline_commit`，使用独立于评估样本的 Ego2Robot 双 Piper 数据。采用导出的末端姿态和实际夹爪开口。动作使用相邻帧的相机坐标系相对位移、旋转向量与下一帧开口。按维度用 Q1/Q99 外扩动作范围，突变近似用状态和动作的一至三阶绝对差分并拟合同样形式的上界。只统计连续、L1 有效的窗口。一套校准阈值用于两侧，累计剔除沿用代码的 60% 门槛。省略 `--calibration` 时只评分 L1。

## L3 结果接入

入口生成 `l3_inputs.jsonl`，包含配对视频路径、原始任务描述和 4 FPS 的视频审核设置。提示词口径见论文 A.5。本入口默认两侧待质检。指定 `--l3-results` 时，用 `--l3-model` 显式列出本批批准的模型。结果 CSV 需要 `source_episode`、`model`、`whale` 和 `baseline`，每个 episode 一行，两侧判定为 `pass`、`reject` 或 `pending`。模型选择和 API 执行在本入口之外配置。

输出包括 `paired_qc.csv`、`protocol.json`、`summary.json` 和逐帧 NPZ。公开代码口径的 L1 与论文近似的 L2 累计通过率分别记录。

## 仅有 EgoWhale 成品时

`single.py` 接收一组或多组 `--group NAME OUTPUT_DIR EPISODES_TXT`。使用 `--fixed-run` 指向包含固定 Ego2Robot 源码、资产和参考产物的实验目录，并通过 `--output` 指定独立结果目录。支持本次的 `egodex`、`taco` 和 `vitra` 数据布局。EgoDex 按 episode 和源文件哈希匹配历史原生目标。TACO 和 ViTRA 用源手部关键点、冻结动作处理和位置平滑重建目标，参考点位于依赖机器人求解器的回归初始位姿混合之前。

L2 用排除本次样本后的独立 18 FPS Ego2Robot 双 Piper 样本校准。对其他帧率，平移和旋转差以及高阶时间差分换算成 18 FPS 的时间尺度，夹爪开口状态使用米。该阈值跨数据集使用。输出包括 `episode_qc.csv`、`summary.json`、`protocol.json` 和单条逐帧证据。独立目录内的完成记录可用于续跑。此入口只执行 L1、L2。

## 只复评 Ego2Robot 原生产物

`native_l2.py` 读取 Ego2Robot 训练 NPZ、相机文件和按机器人构型冻结的 L2 阈值。原生产物的 `valid` 作为 L1 掩码。L2 用上面的相机相对运动和连续窗口规则。Piper 使用实际夹爪关节差，其他机器人使用导出的物理开口宽度。输出包含每条结果和逐帧掩码。

```bash
python scripts/paired_quality/native_l2.py \
  --manifest /path/to/native_episodes.csv \
  --thresholds /path/to/thresholds.json \
  --output /path/to/new/quality_run
```

清单必填列为 `dataset`、`episode_id`、`robot`、`frames`、`fps`、`training_npz`。相机文件默认和训练 NPZ 同目录，也可以通过 `camera_dir` 指定。相对路径基于清单目录。阈值文件以机器人名为键，值为 `action_0` 至 `action_3`、`state_1` 至 `state_3` 各信号的 `low` 和 `high` 数组。L3 仍由审核流程独立执行。
