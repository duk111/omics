# Scheme Version Branch Tree

## Current State

- Baseline branch: `baseline/original-algorithm`
- Scheme 1 branch: `exp/orthogonal-time-lag-dml`
- Scheme 1 commit: `f33b454 feat: implement scheme 1 LOENet workflow`
- New implementation branches created from Scheme 1:
  - `方案2`
  - `方案3`
  - `方案4`

## Branch Tree

```text
main
└── baseline/original-algorithm
    └── exp/orthogonal-time-lag-dml  [方案1: LOENet]
        ├── 方案2
        ├── 方案3
        └── 方案4
```

## Workflow

```powershell
# Work on scheme 2
git switch 方案2

# Work on scheme 3
git switch 方案3

# Work on scheme 4
git switch 方案4

# Return to scheme 1
git switch exp/orthogonal-time-lag-dml
```

## Notes

- `方案2`, `方案3`, and `方案4` all start from the committed Scheme 1 LOENet state.
- Generated result folders such as `results_loenet/` and `results_loenet1/` remain untracked and should normally not be committed.
- If a later scheme must start from the original baseline instead of Scheme 1, create it from `baseline/original-algorithm` explicitly.
