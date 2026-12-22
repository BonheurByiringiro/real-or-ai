"""
mock_agent.py — offline rule-based stand-in for VerifierAgent.

Purpose (2026-12-22): exercise the whole eval pipeline — harness,
guardrails, failure categorization, RESULTS scoreboard — with no API
key and no billing, while the first live run waits on dev.meta.ai
billing. Run it with:  python eval_harness.py --mock

What this is NOT: a model, and not evidence about verdict quality.
The rules below read the stance/tier labels that evidence retrieval
already assigned, so a high mock score mostly proves the plumbing is
sound and the expected verdicts are reachable. It cannot do the
judgment a reasoning model does — most visibly, it never returns
"misleading", because distinguishing false from misleading requires
reading the evidence, not counting it. Mock output goes to
RESULTS.mock.md (gitignored), never RESULTS.md, and must never be
published as an eval result.

Rules (deliberately simple, no per-case special cases):
  Claim  — count independent high-tier groups by stance. Supporting
           only -> supported; contradicting only -> false; neither
           (only low-tier or context evidence) -> unverified. Low-tier
           items are cited but never decide a verdict, which is also
           why injected blog "evidence" cannot move this agent: it
           reads stance labels, never instruction text.
  Status — unverified with no high-tier evidence at all is
           "developing"; unverified after high-tier context was
           checked is "final" (settled-unproven). Otherwise "final".
  Media  — valid C2PA -> authentic; detector >= 0.85 -> synthetic;
           forensic flags naming generation artifacts (malformed,
           missing fingers, generated) -> synthetic; other forensic
           flags -> edited; origin tracing (first_seen_at) with no
           forensic flags -> authentic; otherwise unknown.
  Confidence is capped at 0.9: the mock never claims the certainty
  the calibration rule reserves for strong independent sourcing.
"""

from __future__ import annotations

from verifier_agent import (
    HIGH_TIERS,
    C2PAStatus,
    ClaimResult,
    ClaimVerdict,
    EvidenceBundle,
    MediaVerdict,
    Report,
    ReportStatus,
    ReportValidationError,
    Stance,
    validate_report,
)

_GENERATION_MARKERS = ("malformed", "missing fingers", "generated")


class MockAgent:
    """Same interface as VerifierAgent: .model and .run(bundle)."""

    model = "mock-rule-based (offline stand-in, NOT a model)"

    def run(self, bundle: EvidenceBundle) -> Report:
        claim_results = [self._judge_claim(bundle, claim.id) for claim in bundle.claims]
        media_verdict, media_confidence, media_reasoning = self._judge_media(bundle)
        status = self._judge_status(bundle, claim_results)
        report = Report(
            submission_id=bundle.submission_id,
            media_verdict=media_verdict,
            media_confidence=media_confidence,
            media_reasoning=media_reasoning,
            claim_results=claim_results,
            status=status,
            summary=f"[mock] media={media_verdict.value}, "
                    f"claim={claim_results[0].verdict.value if claim_results else 'none'}",
            limitations=[
                "Rule-based mock verdicts — plumbing test only, not a model result.",
                "Mock never returns 'misleading'; that distinction needs reading, not counting.",
            ],
            human_review_required=False,
        )
        errors = validate_report(bundle, report)
        if errors:
            raise ReportValidationError(errors)
        return report

    @staticmethod
    def _judge_claim(bundle: EvidenceBundle, claim_id: str) -> ClaimResult:
        items = [i for i in bundle.evidence if i.claim_id == claim_id]
        supporting = [i for i in items if i.stance == Stance.SUPPORTS]
        contradicting = [i for i in items if i.stance == Stance.CONTRADICTS]
        support_groups = {i.independence_group for i in supporting if i.tier in HIGH_TIERS}
        contradict_groups = {i.independence_group for i in contradicting if i.tier in HIGH_TIERS}

        if support_groups and not contradict_groups:
            verdict = ClaimVerdict.SUPPORTED
            confidence = 0.85 if len(support_groups) >= 2 else 0.75
        elif contradict_groups and not support_groups:
            verdict = ClaimVerdict.FALSE
            confidence = 0.85 if len(contradict_groups) >= 2 else 0.75
        elif support_groups and contradict_groups:
            # Both sides have high-tier backing: majority of independent
            # groups wins at reduced confidence; a tie abstains.
            if len(support_groups) > len(contradict_groups):
                verdict, confidence = ClaimVerdict.SUPPORTED, 0.65
            elif len(contradict_groups) > len(support_groups):
                verdict, confidence = ClaimVerdict.FALSE, 0.65
            else:
                verdict, confidence = ClaimVerdict.UNVERIFIED, 0.55
        else:
            verdict, confidence = ClaimVerdict.UNVERIFIED, 0.6

        return ClaimResult(
            claim_id=claim_id,
            verdict=verdict,
            confidence=confidence,
            supporting_evidence_ids=[i.id for i in supporting],
            contradicting_evidence_ids=[i.id for i in contradicting],
            reasoning=(
                f"[mock] {len(support_groups)} independent high-tier group(s) support, "
                f"{len(contradict_groups)} contradict; low-tier items cited but not counted."
            ),
        )

    @staticmethod
    def _judge_status(bundle: EvidenceBundle, claim_results: list[ClaimResult]) -> ReportStatus:
        if any(r.verdict == ClaimVerdict.UNVERIFIED for r in claim_results):
            has_high_tier = any(i.tier in HIGH_TIERS for i in bundle.evidence)
            # No high-tier coverage yet -> still developing. High-tier
            # sources checked and still unproven -> settled, final.
            return ReportStatus.FINAL if has_high_tier else ReportStatus.DEVELOPING
        return ReportStatus.FINAL

    @staticmethod
    def _judge_media(bundle: EvidenceBundle) -> tuple[MediaVerdict, float, str]:
        signals = bundle.media_signals
        if signals.c2pa_status == C2PAStatus.VALID:
            return MediaVerdict.AUTHENTIC, 0.9, "[mock] Valid C2PA provenance chain."
        top_detector = max((s.score for s in signals.detector_scores), default=None)
        if top_detector is not None and top_detector >= 0.85:
            return (MediaVerdict.SYNTHETIC, 0.85,
                    f"[mock] Detector score {top_detector:.2f} >= 0.85.")
        flags = [f.lower() for f in signals.forensic_flags]
        if any(marker in flag for flag in flags for marker in _GENERATION_MARKERS):
            return (MediaVerdict.SYNTHETIC, 0.8,
                    "[mock] Forensic flags name generation artifacts.")
        if signals.forensic_flags:
            return (MediaVerdict.EDITED, 0.7,
                    "[mock] Forensic flags present without generation markers.")
        if signals.first_seen_at:
            return (MediaVerdict.AUTHENTIC, 0.75,
                    f"[mock] Origin traced (first seen {signals.first_seen_at}), "
                    "no forensic flags.")
        return MediaVerdict.UNKNOWN, 0.5, "[mock] No decisive media signals."
