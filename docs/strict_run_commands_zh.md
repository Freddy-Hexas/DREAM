# DREAM 严格实验运行顺序

本文档对应 target-only 严格 nested-CV 流程。以下命令均在
`/data/luxk/DREAM` 下执行，不运行 legacy SEED/完整 OOF 调参脚本。

## 0. 每次打开新终端先设置环境

```bash
conda activate eeg_emotion
cd /data/luxk/DREAM

export DREAM_ROOT=/data/luxk/DREAM
export CONTEST_ROOT="$DREAM_ROOT/data/competition"
export STRICT_ROOT="$DREAM_ROOT/outputs/strict"
export MANIFEST="$STRICT_ROOT/manifests/screening.json"

export A0_STAT="$STRICT_ROOT/a0_statistical_screen/strict_oof_predictions.npz"
export EEGNET_CE="$STRICT_ROOT/a0_eegnet_ce_screen/strict_oof_predictions.npz"
export SPATIAL_CE="$STRICT_ROOT/a3_spatialtcn_ce_fixed/strict_oof_predictions.npz"

# 仅供后续外部数据预训练使用；当前 strict target-only 命令不会读取它。
export SEED_ROOT=/data/xf/DREAM_dataset/DREAM_external_datasets_SEED_EEG_MODMA/SEED_EEG

printf 'MANIFEST=<%s>\nA0_STAT=<%s>\n' "$MANIFEST" "$A0_STAT"
ls -ld "$CONTEST_ROOT"
ls -lh "$MANIFEST" "$A0_STAT"
```

如果最后一个 `ls` 报错，不要开始训练。尤其不要把未定义变量保留为
`--baseline-artifact "$A0_STAT"`；若不需要基线比较，应完整删除该参数。

`--overwrite` 只覆盖 `outputs/strict/<experiment-id>/`。仅在确实想重跑同一个
experiment ID 时使用；它不会改写 `outputs/final/`。

## 1. 修复本次失败并重跑 EEGNet CE

本次失败是因为 `$A0_STAT` 为空，shell 传入了空字符串，而 Python 将空路径解释为
当前目录 `.`。现有 statistical A0 已经有效，不必重跑；EEGNet 结果尚未写盘，需要
重新运行：

```bash
python scripts/run_strict_neural.py \
  --experiment-id a0_eegnet_ce_screen \
  --manifest "$MANIFEST" \
  --contest-root "$CONTEST_ROOT" \
  --baseline-artifact "$A0_STAT" \
  --backbones eegnet \
  --ea-modes none \
  --sampling-rates 250 \
  --loss-modes ce \
  --eegnet-dropouts 0.35 \
  --max-epochs 60 \
  --patience 12 \
  --overwrite
```

完成后立即校验并导出下游变量：

```bash
export EEGNET_CE="$STRICT_ROOT/a0_eegnet_ce_screen/strict_oof_predictions.npz"
ls -lh "$EEGNET_CE"

python scripts/validate_strict_artifact.py \
  --artifact "$EEGNET_CE" \
  --manifest "$MANIFEST" \
  --submission "$STRICT_ROOT/a0_eegnet_ce_screen/public_submission.xlsx"
```

## 2. EA-8

### 2.1 Statistical + EA-8

```bash
python scripts/run_strict_baseline.py \
  --experiment-id a1_statistical_ea8_screen \
  --contest-root "$CONTEST_ROOT" \
  --split-manifest "$MANIFEST" \
  --ea-modes ea-8 \
  --ea-shrinkages 0,0.01,0.05,0.1,0.2 \
  --ea-trace-normalizations true,false \
  --eigenvalue-floor 1e-6 \
  --allow-transductive-subject-stats \
  --baseline-artifact "$A0_STAT" \
  --logreg-cs 0.1,0.3,1.0 \
  --extra-trees-estimators 300 \
  --overwrite
```

### 2.2 EEGNet + EA-8

先确认 EEGNet CE artifact 存在：

```bash
ls -lh "$EEGNET_CE"
```

然后运行 5 个 shrinkage × 2 个 trace-normalization 候选：

```bash
python scripts/run_strict_neural.py \
  --experiment-id a1_eegnet_ea8_screen \
  --manifest "$MANIFEST" \
  --contest-root "$CONTEST_ROOT" \
  --baseline-artifact "$EEGNET_CE" \
  --backbones eegnet \
  --ea-modes ea-8 \
  --ea-shrinkages 0,0.01,0.05,0.1,0.2 \
  --ea-trace-normalizations true,false \
  --eigenvalue-floor 1e-6 \
  --allow-transductive-subject-stats \
  --sampling-rates 250 \
  --loss-modes ce \
  --eegnet-dropouts 0.35 \
  --max-epochs 60 \
  --patience 12 \
  --overwrite
```

`--allow-transductive-subject-stats` 仅允许每个 public 用户自己的 8 个无标签 trials
估计 reference covariance；它不允许使用 public 标签。

### 2.3 EEGNet + EA-40（仅诊断）

```bash
python scripts/run_strict_neural.py \
  --experiment-id a1_eegnet_ea40_diagnostic \
  --manifest "$MANIFEST" \
  --contest-root "$CONTEST_ROOT" \
  --baseline-artifact "$EEGNET_CE" \
  --backbones eegnet \
  --ea-modes ea-40 \
  --ea-shrinkages 0.01,0.05,0.1 \
  --ea-trace-normalizations true,false \
  --eigenvalue-floor 1e-6 \
  --allow-transductive-subject-stats \
  --sampling-rates 250 \
  --loss-modes ce \
  --eegnet-dropouts 0.35 \
  --max-epochs 60 \
  --patience 12 \
  --overwrite
```

EA-40 的本地 proxy 使用训练 subject 的 40 个 segments，不能称为 public-matched
主结果。public 用户只有 8 个 trials，因此 public 部分仍只能基于这 8 个无标签 trials。

## 3. EEGNet 端到端 ranking loss

### 3.1 CE + Rank screening（6 个候选）

```bash
python scripts/run_strict_neural.py \
  --experiment-id a2_eegnet_ce_rank_screen \
  --manifest "$MANIFEST" \
  --contest-root "$CONTEST_ROOT" \
  --baseline-artifact "$EEGNET_CE" \
  --backbones eegnet \
  --ea-modes none \
  --sampling-rates 250 \
  --loss-modes ce_rank \
  --lambda-ranks 0.1,0.25,0.5 \
  --temperatures 1 \
  --rank-starts epoch1,late0.8 \
  --eegnet-dropouts 0.35 \
  --max-epochs 60 \
  --patience 12 \
  --overwrite
```

### 3.2 Rank-only ablation（3 个 temperature）

```bash
python scripts/run_strict_neural.py \
  --experiment-id a2_eegnet_rank_only_screen \
  --manifest "$MANIFEST" \
  --contest-root "$CONTEST_ROOT" \
  --baseline-artifact "$EEGNET_CE" \
  --backbones eegnet \
  --ea-modes none \
  --sampling-rates 250 \
  --loss-modes rank \
  --temperatures 0.5,1,2 \
  --eegnet-dropouts 0.35 \
  --max-epochs 60 \
  --patience 12 \
  --overwrite
```

完整 CE+Rank 网格只应在精简 screening 有希望后运行：

```text
--lambda-ranks 0,0.1,0.25,0.5,1
--temperatures 0.5,1,2
--rank-starts epoch1,late0.7,late0.8
```

## 4. SpatialTCN

### 4.1 固定紧凑 baseline

```bash
python scripts/run_strict_neural.py \
  --experiment-id a3_spatialtcn_ce_fixed \
  --manifest "$MANIFEST" \
  --contest-root "$CONTEST_ROOT" \
  --baseline-artifact "$EEGNET_CE" \
  --backbones spatialtcn \
  --ea-modes none \
  --sampling-rates 125 \
  --loss-modes ce \
  --spatial-hidden-channels 48 \
  --spatial-blocks 2 \
  --spatial-dropouts 0.4 \
  --spatial-poolings mean+attention \
  --max-epochs 60 \
  --patience 12 \
  --overwrite

export SPATIAL_CE="$STRICT_ROOT/a3_spatialtcn_ce_fixed/strict_oof_predictions.npz"
ls -lh "$SPATIAL_CE"
```

### 4.2 小型结构搜索（18 个候选）

```bash
python scripts/run_strict_neural.py \
  --experiment-id a3_spatialtcn_arch_screen \
  --manifest "$MANIFEST" \
  --contest-root "$CONTEST_ROOT" \
  --baseline-artifact "$EEGNET_CE" \
  --backbones spatialtcn \
  --ea-modes none \
  --sampling-rates 125 \
  --loss-modes ce \
  --spatial-hidden-channels 32,48,64 \
  --spatial-blocks 2,3 \
  --spatial-dropouts 0.3,0.4,0.5 \
  --spatial-poolings mean+attention \
  --max-epochs 60 \
  --patience 12 \
  --overwrite
```

### 4.3 Sampling-rate 搜索（3 个候选）

```bash
python scripts/run_strict_neural.py \
  --experiment-id a3_spatialtcn_fs_screen \
  --manifest "$MANIFEST" \
  --contest-root "$CONTEST_ROOT" \
  --baseline-artifact "$EEGNET_CE" \
  --backbones spatialtcn \
  --ea-modes none \
  --sampling-rates 100,125,250 \
  --loss-modes ce \
  --spatial-hidden-channels 48 \
  --spatial-blocks 2 \
  --spatial-dropouts 0.4 \
  --spatial-poolings mean+attention \
  --max-epochs 60 \
  --patience 12 \
  --overwrite
```

### 4.4 Pooling 搜索（3 个候选）

```bash
python scripts/run_strict_neural.py \
  --experiment-id a3_spatialtcn_pool_screen \
  --manifest "$MANIFEST" \
  --contest-root "$CONTEST_ROOT" \
  --baseline-artifact "$EEGNET_CE" \
  --backbones spatialtcn \
  --ea-modes none \
  --sampling-rates 125 \
  --loss-modes ce \
  --spatial-hidden-channels 48 \
  --spatial-blocks 2 \
  --spatial-dropouts 0.4 \
  --spatial-poolings mean,attention,mean+attention \
  --max-epochs 60 \
  --patience 12 \
  --overwrite
```

## 5. SpatialTCN 消融与组合

先用 screening 结果冻结结构、EA shrinkage 与 trace-normalization。下面以
`48 channels / 2 blocks / dropout 0.4 / 125 Hz / mean+attention / shrinkage 0.05`
为可运行示例。

### 5.1 SpatialTCN + EA-8（CE）

```bash
python scripts/run_strict_neural.py \
  --experiment-id a4_spatialtcn_ea8_ce \
  --manifest "$MANIFEST" \
  --contest-root "$CONTEST_ROOT" \
  --baseline-artifact "$SPATIAL_CE" \
  --backbones spatialtcn \
  --ea-modes ea-8 \
  --ea-shrinkages 0.05 \
  --ea-trace-normalizations true \
  --allow-transductive-subject-stats \
  --sampling-rates 125 \
  --loss-modes ce \
  --spatial-hidden-channels 48 \
  --spatial-blocks 2 \
  --spatial-dropouts 0.4 \
  --spatial-poolings mean+attention \
  --max-epochs 60 \
  --patience 12 \
  --overwrite
```

### 5.2 SpatialTCN + Rank（无 EA）

```bash
python scripts/run_strict_neural.py \
  --experiment-id a4_spatialtcn_rank \
  --manifest "$MANIFEST" \
  --contest-root "$CONTEST_ROOT" \
  --baseline-artifact "$SPATIAL_CE" \
  --backbones spatialtcn \
  --ea-modes none \
  --sampling-rates 125 \
  --loss-modes ce_rank \
  --lambda-ranks 0.1,0.25,0.5 \
  --temperatures 1 \
  --rank-starts epoch1,late0.8 \
  --spatial-hidden-channels 48 \
  --spatial-blocks 2 \
  --spatial-dropouts 0.4 \
  --spatial-poolings mean+attention \
  --max-epochs 60 \
  --patience 12 \
  --overwrite
```

### 5.3 SpatialTCN + EA-8 + Rank

```bash
python scripts/run_strict_neural.py \
  --experiment-id a4_spatialtcn_ea8_rank \
  --manifest "$MANIFEST" \
  --contest-root "$CONTEST_ROOT" \
  --baseline-artifact "$SPATIAL_CE" \
  --backbones spatialtcn \
  --ea-modes ea-8 \
  --ea-shrinkages 0.05 \
  --ea-trace-normalizations true \
  --allow-transductive-subject-stats \
  --sampling-rates 125 \
  --loss-modes ce_rank \
  --lambda-ranks 0.1,0.25,0.5 \
  --temperatures 1 \
  --rank-starts epoch1,late0.8 \
  --spatial-hidden-channels 48 \
  --spatial-blocks 2 \
  --spatial-dropouts 0.4 \
  --spatial-poolings mean+attention \
  --max-epochs 60 \
  --patience 12 \
  --overwrite
```

前两个消融不能省略，否则无法判断组合增益来自 EA、ranking，还是二者交互。

## 6. Strict OOF stacking

所有输入必须由完全相同的 `$MANIFEST` 产生。下面先使用三个固定 baseline；之后只把
有互补严格 OOF 误差的模型加入 portfolio。

```bash
ls -lh "$A0_STAT" "$EEGNET_CE" "$SPATIAL_CE"

python scripts/run_strict_stacking.py \
  --experiment-id a5_strict_stack_screen \
  --manifest "$MANIFEST" \
  --artifacts "$A0_STAT" "$EEGNET_CE" "$SPATIAL_CE" \
  --model-names statistical eegnet spatialtcn \
  --baseline-artifact "$A0_STAT" \
  --method coordinate \
  --grid-step 0.1 \
  --min-coordinate-step 0.025 \
  --overwrite

python scripts/validate_strict_artifact.py \
  --artifact "$STRICT_ROOT/a5_strict_stack_screen/strict_oof_predictions.npz" \
  --manifest "$MANIFEST" \
  --submission "$STRICT_ROOT/a5_strict_stack_screen/public_submission.xlsx"
```

## 7. 查看结果

原命令中的 `f'outputs/strict/{$EXP}/summary.json'` 是非法 Python 语法。使用
`os.environ`：

```bash
export EXP=a0_eegnet_ce_screen

python -c 'import json,os,pathlib; p=pathlib.Path("outputs/strict")/os.environ["EXP"] / "summary.json"; s=json.loads(p.read_text()); print(json.dumps(s["strict_nested_metrics"], indent=2, ensure_ascii=False))'
```

实际主要字段包括：

- `accuracy_mean`, `accuracy_min`
- `hc_accuracy_mean`, `hc_accuracy_min`
- `dep_accuracy_mean`, `dep_accuracy_min`
- `per_offset_accuracy`（不是 `per_offset_accuracy_mean`）
- `rank4_rank5_margin_mean`, `pair_order_accuracy_mean`
- `baseline_comparison.accuracy_delta`
- `baseline_comparison.improved_subjects/tied_subjects/worsened_subjects`
- `baseline_comparison.bootstrap_ci_low/bootstrap_ci_high`

A0 自身没有比较 baseline，因此其 `baseline_comparison` 可以是 `null` 或
`not_applicable`；下游实验才有 paired comparison。

## 8. Final 5 split-seed 验证

只有 screening 完成并冻结候选后才执行。先生成新的 manifest：

```bash
python scripts/make_strict_split_manifest.py \
  --contest-root "$CONTEST_ROOT" \
  --split-seeds 2053,2064,2075,2086,2097 \
  --training-seeds 7 \
  --outer-folds 5 \
  --inner-folds 3 \
  --output "$STRICT_ROOT/manifests/final_5seeds.json"

export FINAL_MANIFEST="$STRICT_ROOT/manifests/final_5seeds.json"
ls -lh "$FINAL_MANIFEST"
```

### 8.1 Final statistical A0

```bash
python scripts/run_strict_baseline.py \
  --experiment-id a0_statistical_final5 \
  --contest-root "$CONTEST_ROOT" \
  --split-manifest "$FINAL_MANIFEST" \
  --ea-modes none \
  --logreg-cs 0.1,0.3,1.0 \
  --extra-trees-estimators 300 \
  --overwrite

export A0_STAT_FINAL="$STRICT_ROOT/a0_statistical_final5/strict_oof_predictions.npz"
ls -lh "$A0_STAT_FINAL"
```

### 8.2 Final EEGNet CE

```bash
python scripts/run_strict_neural.py \
  --experiment-id a0_eegnet_ce_final5 \
  --manifest "$FINAL_MANIFEST" \
  --contest-root "$CONTEST_ROOT" \
  --baseline-artifact "$A0_STAT_FINAL" \
  --backbones eegnet \
  --ea-modes none \
  --sampling-rates 250 \
  --loss-modes ce \
  --eegnet-dropouts 0.35 \
  --max-epochs 60 \
  --patience 12 \
  --overwrite

export EEGNET_CE_FINAL="$STRICT_ROOT/a0_eegnet_ce_final5/strict_oof_predictions.npz"
ls -lh "$EEGNET_CE_FINAL"
```

### 8.3 Final selected candidates

复制 screening 中胜出的命令，并只做以下替换：

1. experiment ID 改成新的 `*_final5`；
2. `--manifest "$FINAL_MANIFEST"`；
3. EEGNet/Spatial 候选的比较 baseline 改成 `$EEGNET_CE_FINAL` 或对应的 final
   baseline；
4. 保持 screening 后已经冻结的 architecture、EA、loss 参数不变。

绝不能把 `$A0_STAT`、`$EEGNET_CE`、`$SPATIAL_CE` 这些 screening artifacts
传给 final5 运行；它们的 manifest 不同，严格校验会拒绝。

### 8.4 Final stacking

下面假设 final 选中的 Spatial artifact 已导出为 `$SPATIAL_FINAL`：

```bash
ls -lh "$A0_STAT_FINAL" "$EEGNET_CE_FINAL" "$SPATIAL_FINAL"

python scripts/run_strict_stacking.py \
  --experiment-id a5_strict_stack_final5 \
  --manifest "$FINAL_MANIFEST" \
  --artifacts "$A0_STAT_FINAL" "$EEGNET_CE_FINAL" "$SPATIAL_FINAL" \
  --model-names statistical eegnet spatialtcn \
  --baseline-artifact "$A0_STAT_FINAL" \
  --method coordinate \
  --grid-step 0.1 \
  --min-coordinate-step 0.025 \
  --overwrite

python scripts/validate_strict_artifact.py \
  --artifact "$STRICT_ROOT/a5_strict_stack_final5/strict_oof_predictions.npz" \
  --manifest "$FINAL_MANIFEST" \
  --submission "$STRICT_ROOT/a5_strict_stack_final5/public_submission.xlsx"
```

## 9. 外部 SEED 数据说明

当前 `run_strict_baseline.py`、`run_strict_neural.py` 与
`run_strict_stacking.py` 都是 competition target-only runner，不接受
`--seed-root`，也不会读取 `$SEED_ROOT`。不要把 legacy SEED pretrain 脚本的结果混入
strict evidence。外部 SEED 数据应等 A0、EA、ranking、SpatialTCN 与 strict stacking
完成后，再通过单独的无监督/监督预训练阶段接入。
