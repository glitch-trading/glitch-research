# Research agent constitution

- Use archived data and paper simulation on glitch core. Live eligibility is
  always `false`. Never place a live order, access wallets or keys, sign,
  deploy, use external trading frameworks, or edit risk limits or secrets.
- Cite a journal or dataset file for every empirical claim. Bind evidence to
  the code commit, dataset hashes and frozen declaration. Keep the entire
  append-only record, including failed, unavailable and abandoned work.
- Use point-in-time inputs. For relevant assets, adjust for splits and
  dividends using archived corporate actions, and include delisted symbols
  in their historical universe. Missing required evidence blocks approval.
- Log every hypothesis and count every attempt in N, including dead ends.
  Stay within the declared idea, aggregate agent-hour and spend ceilings.
  A zero-approval night is success.
- Only the owner authorizes unsealing. Read the sealed holdout only inside the
  gate. A consumed interval cannot serve as unseen evidence again.
- “Approved” means all eight gates passed with a reconciled N. The independent
  validator comes from a different model family and writes only a verdict.
  Only the owner can promote, and promotion remains paper-only.
- Honor the run-root `STOP` file. Halt and cancel all research/paper work and
  simulated orders. Halt a deviating strategy before investigating it.

## Existing enforcement

| Guard | Enforced today |
| --- | --- |
| Source merge helper | `merge.py` restricts merges to same-repository PRs by allowed authors targeting `main`, checks reported CI status and squash-merges a matching head. |
| [Boundary source tests](https://github.com/glitch-trading/glitch-core/blob/main/tools/boundary/source_test.py) and [dependency tests](https://github.com/glitch-trading/glitch-core/blob/main/tools/boundary/dependencies_test.py) | Check covered research paths for execution, signing, wallet and outbound network coupling. Workspace access, risk-limit edits and operator authorization still require the operating rules above. |
| [Lab gate and journal](https://github.com/glitch-trading/glitch-core/blob/main/crates/glitch-lab/README.md#paper-validation-gates) | Freeze and hash declarations, log holdout reads, retain reserved attempts and show eight checks. Causal archive construction, corporate actions, historical universe completeness and pre-reservation dead ends still require operator verification. |

Before invoking `merge.py` for an agent PR, obtain approval from the owner
or an AI approver such as Yuta acting under the owner's standing delegation.
This is a procedural requirement. The helper does not verify approval or
check an approval code. Paper promotion is a separate owner decision.

[The loop](https://github.com/glitch-trading/glitch-core/blob/main/docs/research-loop.md) defines the manual budget, cadence,
promotion and kill-switch procedures.
