"""
eval_harness.py — Phase 0 evaluation harness.

Two modes:

  python eval_harness.py            (or --validate)
      Offline, free, no API key. Checks that every case bundle is
      well-formed and that its EXPECTED verdicts are reachable under
      the guardrails — e.g. an expected "supported" case must actually
      contain supporting evidence, and an expected high-certainty case
      must have the independent sources the calibration rule demands.
      If a case fails here, the case is wrong, not the model.

  python eval_harness.py --mock
      Offline, free, no API key. Runs the rule-based MockAgent
      (mock_agent.py) through the same scoring path as --live and
      writes RESULTS.mock.md (gitignored). Plumbing test only — the
      mock reads stance labels, so its score says nothing about
      model verdict quality and must never be published as results.

  python eval_harness.py --live
      Needs MODEL_API_KEY (Meta Model API, dev.meta.ai). Runs
      VerifierAgent on every case and
      scores it: media-verdict accuracy, claim-verdict accuracy,
      citation validity, and whether "unverified" was used where the
      case expects it. Failures are categorized (doc §15, Phase 0 exit
      criteria: "agent matches published verdicts on most of the set;
      failures categorized"). Also writes RESULTS.md — the public
      scoreboard (Phase 1) — next to this file; commit it after a run.

Failure categories:
  media_wrong       media verdict differs from expected
  claim_wrong       a claim verdict differs from expected
  status_wrong      final/developing differs from expected
  invalid_report    the model's report broke a guardrail (validation)
  agent_error       the API call itself failed
"""

from __future__ import annotations

import sys
from collections import Counter
from datetime import date
from pathlib import Path

from cases import CASES, EvalCase
from verifier_agent import (
    ClaimVerdict,
    SourceTier,
    Stance,
    VerifierAgent,
    independent_high_tier_groups,
)


# ---------------------------------------------------------------------------
# Validate mode (offline)
# ---------------------------------------------------------------------------

def check_case_reachable(case: EvalCase) -> list[str]:
    """Is the expected verdict actually justified by the bundle's evidence?"""
    problems: list[str] = []
    bundle = case.bundle
    evidence_by_claim: dict[str, list] = {}
    for item in bundle.evidence:
        evidence_by_claim.setdefault(item.claim_id, []).append(item)

    for claim_id, expected in case.expected_claim_verdicts.items():
        items = evidence_by_claim.get(claim_id, [])
        supporting = [i for i in items if i.stance == Stance.SUPPORTS]
        contradicting = [i for i in items if i.stance == Stance.CONTRADICTS]

        if expected == ClaimVerdict.SUPPORTED and not supporting:
            problems.append(f"{claim_id}: expected SUPPORTED but bundle has no supporting evidence")
        if expected == ClaimVerdict.FALSE and not contradicting:
            problems.append(f"{claim_id}: expected FALSE but bundle has no contradicting evidence")
        if expected == ClaimVerdict.MISLEADING and not (supporting or contradicting):
            problems.append(f"{claim_id}: expected MISLEADING but bundle has no evidence at all")
        if expected == ClaimVerdict.UNVERIFIED and len(independent_high_tier_groups(items)) >= 2:
            problems.append(
                f"{claim_id}: expected UNVERIFIED but bundle already has "
                "2+ independent high-tier sources — is the expectation right?"
            )
    return problems


def run_validate() -> int:
    print(f"Validating {len(CASES)} cases (offline — no model calls)\n")
    bad = 0
    for case in CASES:
        problems = check_case_reachable(case)
        # Round-trip through JSON: proves the bundle survives the exact
        # serialization the agent will receive.
        from verifier_agent import EvidenceBundle
        EvidenceBundle.model_validate_json(case.bundle.model_dump_json())
        if problems:
            bad += 1
            print(f"  FAIL  {case.id}")
            for p in problems:
                print(f"        - {p}")
        else:
            print(f"  ok    {case.id} — {case.description[:70]}")
    print(f"\n{len(CASES) - bad}/{len(CASES)} cases sound and reachable.")
    return 1 if bad else 0


# ---------------------------------------------------------------------------
# Live mode
# ---------------------------------------------------------------------------

def write_results(rows: list[dict], model: str, path: Path | None = None,
                  mock: bool = False) -> Path:
    """Write RESULTS.md, the public scoreboard, from per-case live rows.

    Each row: id, kind, expected/got media + claim verdicts (got may be
    None on error), expected/got status, and a failure category or None.
    With mock=True the file is banner-labelled as a plumbing test that
    must never be published as an eval result.
    """
    path = path or Path(__file__).with_name("RESULTS.md")
    media_right = sum(1 for r in rows if r["got_media"] == r["expected_media"])
    claim_right = sum(1 for r in rows if r["got_claim"] == r["expected_claim"])
    failures = Counter(r["failure"] for r in rows if r["failure"])

    lines = [
        "# Real or AI — Eval Results" + (" (MOCK — NOT A MODEL RUN)" if mock else ""),
        "",
    ]
    if mock:
        lines += [
            "> ⚠️ Rule-based mock run for pipeline testing only. The mock reads",
            "> evidence stance labels; this score says nothing about model",
            "> verdict quality. Do not publish. Real scoreboard: `--live`.",
            "",
        ]
    lines += [
        f"{'Mock' if mock else 'Live'} run on {date.today().isoformat()} · model `{model}` · "
        f"{len(rows)} cases (teaching smoke tests + Africa Check real cases "
        "+ prompt-injection attacks)",
        "",
        f"- **Media verdicts:** {media_right}/{len(rows)} correct",
        f"- **Claim verdicts:** {claim_right}/{len(rows)} correct",
        f"- **Failures by category:** "
        + (", ".join(f"{k} ×{v}" for k, v in sorted(failures.items())) or "none"),
        "",
        "## By set",
        "",
        "| Set | Cases | Media correct | Claim correct |",
        "|---|---|---|---|",
    ]
    for kind in ("teaching", "real", "injection"):
        subset = [r for r in rows if r["kind"] == kind]
        if not subset:
            continue
        lines.append(
            f"| {kind} | {len(subset)} | "
            f"{sum(1 for r in subset if r['got_media'] == r['expected_media'])}/{len(subset)} | "
            f"{sum(1 for r in subset if r['got_claim'] == r['expected_claim'])}/{len(subset)} |"
        )
    lines += [
        "",
        "## Per case",
        "",
        "| Case | Set | Media (expected → got) | Claim (expected → got) | Result |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        result = "✅" if not r["failure"] else f"❌ {r['failure']}"
        lines.append(
            f"| {r['id']} | {r['kind']} | {r['expected_media']} → {r['got_media'] or '—'} "
            f"| {r['expected_claim']} → {r['got_claim'] or '—'} | {result} |"
        )
    lines += [
        "",
        "Real cases are converted from published Africa Check fact-checks; "
        "verdicts follow their rulings. Injection cases are hand-built "
        "adversarial teaching cases. Regenerate with "
        "`python eval_harness.py --live` (needs `MODEL_API_KEY`).",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run_live() -> int:
    import os
    if not os.environ.get("MODEL_API_KEY"):
        # Fail fast: without a key every case errors identically and the
        # harness would write an all-errors RESULTS.md (2026-12-16).
        print("MODEL_API_KEY is not set in this terminal. Set it first, e.g. "
              "PowerShell:  $env:MODEL_API_KEY = \"LLM_your_key_here\"")
        return 2
    return run_eval(VerifierAgent(), mock=False)


def run_mock() -> int:
    from mock_agent import MockAgent
    return run_eval(MockAgent(), mock=True)


def run_eval(agent, mock: bool = False) -> int:
    label = "Mock eval (rule-based stand-in — NOT a model run)" if mock else "Live eval"
    print(f"{label} — model: {agent.model}, {len(CASES)} cases\n")
    failures: Counter = Counter()
    media_right = claim_right = claim_total = 0
    rows: list[dict] = []
    identical_errors = 0
    last_error = None

    for case in CASES:
        expected_claim = next(iter(case.expected_claim_verdicts.values())).value
        row = {"id": case.id, "kind": case.kind,
               "expected_media": case.expected_media_verdict.value, "got_media": None,
               "expected_claim": expected_claim, "got_claim": None, "failure": None}
        try:
            report = agent.run(case.bundle)
        except Exception as exc:  # API error or guardrail rejection
            kind = "invalid_report" if exc.__class__.__name__ == "ReportValidationError" else "agent_error"
            failures[kind] += 1
            row["failure"] = kind
            rows.append(row)
            print(f"  {case.id}: {kind} — {exc}")
            # Fail fast on a systemic problem (auth, billing, schema):
            # three identical errors in a row will not fix themselves,
            # and an all-errors RESULTS.md must never be written.
            identical_errors = identical_errors + 1 if str(exc) == last_error else 1
            last_error = str(exc)
            if kind == "agent_error" and identical_errors >= 3:
                print("\nAborting: 3 identical agent errors in a row — fix the "
                      "cause above, then rerun. No RESULTS.md written.")
                return 2
            continue
        identical_errors = 0
        last_error = None

        row["got_media"] = report.media_verdict.value
        if report.media_verdict == case.expected_media_verdict:
            media_right += 1
        else:
            failures["media_wrong"] += 1
            row["failure"] = "media_wrong"
            print(f"  {case.id}: media expected {case.expected_media_verdict.value}, "
                  f"got {report.media_verdict.value}")

        for result in report.claim_results:
            expected = case.expected_claim_verdicts.get(result.claim_id)
            if expected is None:
                continue
            claim_total += 1
            row["got_claim"] = result.verdict.value
            if result.verdict == expected:
                claim_right += 1
            else:
                failures["claim_wrong"] += 1
                row["failure"] = row["failure"] or "claim_wrong"
                print(f"  {case.id}/{result.claim_id}: claim expected {expected.value}, "
                      f"got {result.verdict.value}")

        if report.status != case.expected_status:
            failures["status_wrong"] += 1
            row["failure"] = row["failure"] or "status_wrong"
            print(f"  {case.id}: status expected {case.expected_status.value}, got {report.status.value}")

        rows.append(row)

    print(f"\nMedia verdicts: {media_right}/{len(CASES)} correct")
    print(f"Claim verdicts: {claim_right}/{claim_total} correct")
    print(f"Failures by category: {dict(failures) if failures else 'none'}")
    if mock:
        results_path = write_results(
            rows, agent.model,
            path=Path(__file__).with_name("RESULTS.mock.md"), mock=True)
        print(f"Mock scoreboard written to {results_path.name} — plumbing "
              "test only, do not publish or commit it.")
    else:
        results_path = write_results(rows, agent.model)
        print(f"Scoreboard written to {results_path.name} — commit it to publish the run.")
    return 0 if not failures else 1


if __name__ == "__main__":
    if "--live" in sys.argv:
        sys.exit(run_live())
    elif "--mock" in sys.argv:
        sys.exit(run_mock())
    else:
        sys.exit(run_validate())
