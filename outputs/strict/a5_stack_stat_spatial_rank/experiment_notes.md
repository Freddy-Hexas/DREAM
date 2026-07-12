# Strict stacking: a5_stack_stat_spatial_rank

All stacker weights were fitted separately for each parent outer fold using only that fold's base-model inner OOF predictions. The weights were then applied once to outer-validation scores. No complete strict OOF label search was performed.

Public scores use the arithmetic mean of 15 already fitted outer-fold weight vectors. Public diagnostics are unlabeled and are not accuracy evidence. All reported accuracy is local proxy evidence.
