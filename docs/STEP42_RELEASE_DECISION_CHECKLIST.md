# Step 42: GitHub release decision checklist

- [ ] Confirm software copyright and ownership before selecting a LICENSE. Uli dataset license is distinct.
- [ ] Add correct repository contributor names and ORCID identifiers (if applicable) to CITATION.cff.
- [ ] Review README, data licenses, original dataset attribution, intended publication claims, and third-party permissions.
- [ ] Review the exact files staged for the FIRST commit; do not include data or model weights.
- [ ] Review the generated Step42 report and resolve all blockers.
- [ ] Initialize Git locally only when ready. Do not publish, tag, or push before manual approval.
- [ ] Archive the reproducibility environment snapshot but describe it as a 2026-12-08 inventory, not proven original training environment.
- [ ] Do not claim independent replication of all 40 training runs.

**Frozen test rule:** The original Uli evaluation has already been consumed. No reruns, retuning, or new test selection.
