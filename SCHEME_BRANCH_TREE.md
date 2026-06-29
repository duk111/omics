# Scheme Version Branch Tree

## Current Situation

- Current branch: `exp/orthogonal-time-lag-dml`
- Current branch role: Scheme 1 / LOENet implementation
- Baseline commit: `79273dc Initial original OmicsPrism algorithm baseline`
- Current LOENet changes are not committed yet.

## Recommended Commit And Branch Plan

1. Commit the current LOENet state on `exp/orthogonal-time-lag-dml`.
   - Suggested commit message:
     - `feat: implement scheme 1 LOENet workflow`
   - Include source code, tests, and scheme documentation.
   - Exclude generated result folders such as `results_loenet/` and `results_loenet1/`.

2. Rename or keep the current branch as the Scheme 1 branch.
   - Current name is acceptable:
     - `exp/orthogonal-time-lag-dml`
   - Clearer optional name:
     - `scheme/01-loenet`

3. Create two new branches from the Scheme 1 committed state.
   - `scheme/02-<short-name>`
   - `scheme/03-<short-name>`

4. Implement each new方案 independently on its own branch.
   - Do not mix Scheme 2 and Scheme 3 changes in the same branch.
   - Keep shared fixes in a separate branch only if both schemes need them.

## Branch Tree

```text
main
└── baseline/original-algorithm
    └── scheme/01-loenet
        ├── scheme/02-new-plan-a
        └── scheme/03-new-plan-b
```

## Concrete Commands Later

```powershell
# 1. Review current changes
git status --short
git diff --stat

# 2. Exclude generated result folders if needed
# Add results_loenet/ and results_loenet1/ to .gitignore before committing,
# or leave them untracked.

# 3. Commit current Scheme 1 implementation
git add pyproject.toml run.py src test LOENet_Scheme1_Algorithm.md SCHEME_BRANCH_TREE.md
git commit -m "feat: implement scheme 1 LOENet workflow"

# 4. Optional: rename current branch to a clearer Scheme 1 name
git branch -m scheme/01-loenet

# 5. Create Scheme 2 and Scheme 3 branches from Scheme 1
git switch -c scheme/02-new-plan-a
git switch scheme/01-loenet
git switch -c scheme/03-new-plan-b
```

## Notes

- `scheme/02-new-plan-a` and `scheme/03-new-plan-b` should be renamed after the two new方案 names are clear.
- If Scheme 2 or Scheme 3 should start from the original baseline instead of LOENet, create them from `baseline/original-algorithm` instead.
- Generated outputs should not be committed unless they are small, intentional examples.
