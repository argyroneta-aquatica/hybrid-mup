# Third-party code

Two optimizers for the optimizer ablation (`tab:sophia_muon`), copied unchanged from their
authors' repositories. Each file is byte-identical to the upstream file at the commit below;
the upstream license is kept next to it.

| File | Upstream | Commit | License |
|---|---|---|---|
| `muon.py` | [KellerJordan/Muon](https://github.com/KellerJordan/Muon), `muon.py` | `64560829f70a216f8263ea8ae0fefeac8b451d36` | MIT, Copyright (c) 2024 Keller Jordan ([`LICENSE.muon`](LICENSE.muon)) |
| `sophia.py` | [Liuhong99/Sophia](https://github.com/Liuhong99/Sophia), `sophia.py` | `2fc52f24d4bc008658111b0237a70953ada22398` | MIT, Copyright (c) 2023 Hong Liu ([`LICENSE.sophia`](LICENSE.sophia)) |

`scripts/comments/optimizers/run.py` imports `SingleDeviceMuonWithAuxAdam` and `SophiaG`.
