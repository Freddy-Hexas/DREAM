# Strict statistical A0

This experiment is target-only and uses strict nested subject-wise CV. The primary
local proxy result is the mean across five independent single-offset Top-4 tasks;
it is local proxy evidence and is not a hidden-test claim.

Public refit recipe: `{'class_weight': 'balanced', 'ea_eigenvalue_floor': 1e-06, 'ea_mode': 'ea-8', 'ea_shrinkage': 0.2, 'ea_trace_normalize': False, 'max_features': 'sqrt', 'min_samples_leaf': 2, 'model': 'extra_trees', 'n_estimators': 300}`

The public recipe was selected only by nested outer-fold selection frequency. No
complete-OOF labels were used for refit recipe selection. Deterministic label-free
EA/feature matrices were cached by preprocessing configuration; StandardScaler and
the classifier were fitted anew on each allowed inner-train, outer-train, or final
full-refit training set.
