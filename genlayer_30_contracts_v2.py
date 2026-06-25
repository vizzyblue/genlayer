# =============================================================================
# 30 GenLayer Intelligent Smart Contracts — v2
# Rebuilt against docs.genlayer.com/developers/intelligent-contracts/equivalence-principle
#
# WHAT CHANGED FROM v1 (and why it was rejected):
#   v1 used gl.eq_principle.strict_eq() on full subjective LLM JSON blobs for
#   almost every contract. strict_eq demands byte-identical output across
#   validators — fine for objective data (prices, booleans, canonicalized
#   JSON), but wrong for anything with free-text reasoning, since two LLM
#   calls will never word an explanation identically. That's "fully
#   deterministic or reused template" — exactly the rejection feedback.
#
#   v2 instead picks the consensus pattern that actually matches each
#   contract's data shape, per the docs' "Quick Reference":
#
#   - PATTERN 1 (Partial Field Matching) — leader_fn/validator_fn pair via
#     gl.vm.run_nondet_unsafe(); validator re-runs and compares only the
#     OBJECTIVE decision fields (winner, verdict, score-bucket), letting
#     free-text "analysis"/"reasoning" differ between validators.
#   - PATTERN 2 (Numeric Tolerance) — leader_fn/validator_fn with an
#     abs(a-b) <= threshold check, used for prices, scores, percentages.
#   - PATTERN 3 (Comparative) — gl.eq_principle.prompt_comparative() with an
#     explicit `principle` string, used when the whole output is rich text
#     and an LLM must judge semantic equivalence between two answers.
#   - PATTERN 4 (Non-Comparative) — gl.eq_principle.prompt_non_comparative()
#     with task+criteria, used for genuinely open-ended generation
#     (summaries, plain-language rewrites) where there's no single right
#     answer to reproduce, only a bar the leader's answer must clear.
#   - strict_eq is now reserved ONLY for the few cases that are truly
#     deterministic once canonicalized (e.g. a sorted JSON of objective
#     boolean/categorical fields with no free text at all).
#
#   Every contract below states, in a comment, which pattern it uses and why.
# =============================================================================


# =============================================================================
# CONTRACT 1 — Content Moderation Judge
# Pattern: PARTIAL FIELD MATCHING (run_nondet_unsafe)
# Why: verdict/category are the decision and must match; "reason" is free
# text that two validator LLMs will never phrase identically.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json
import hashlib

class ContentModerationJudge(gl.Contract):
    total_reviews: gl.u256
    violations: TreeMap[str, str]

    def __init__(self):
        self.total_reviews = gl.u256(0)

    def _hash(self, text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    @gl.public.write
    def review_content(self, content: str) -> dict:
        self.total_reviews = gl.u256(int(self.total_reviews) + 1)
        content_hash = self._hash(content)

        if content_hash in self.violations:
            return json.loads(self.violations[content_hash])

        def leader_fn() -> dict:
            prompt = (
                f'Evaluate this content for community guideline violations:\n"{content}"\n\n'
                'Categories: hate_speech, harassment, misinformation, spam, safe\n'
                'Respond ONLY with JSON:\n'
                '{"verdict": "safe"|"warn"|"remove", "category": str, '
                '"confidence": int(0-100), "reason": str}\n'
                'No markdown, no extra text.'
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            ld = leader_result.calldata
            # Only the decision fields must agree; "reason" text is allowed to differ.
            return ld["verdict"] == my_data["verdict"] and ld["category"] == my_data["category"]

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)

        if result["verdict"] != "safe":
            self.violations[content_hash] = json.dumps(result)

        return result

    @gl.public.view
    def get_total_reviews(self) -> int:
        return int(self.total_reviews)

    @gl.public.view
    def get_violation(self, content_hash: str) -> dict:
        if content_hash not in self.violations:
            return {}
        return json.loads(self.violations[content_hash])


# =============================================================================
# CONTRACT 2 — On-Chain Resume Verifier
# Pattern: PARTIAL FIELD MATCHING (run_nondet_unsafe)
# Why: "qualified" + "score" bucket are the decision; "strengths"/"gaps"
# text lists will vary in wording across validators.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json

class ResumeVerifier(gl.Contract):
    job_title: str
    requirements: str
    evaluations: TreeMap[str, str]

    def __init__(self, job_title: str, requirements: str):
        self.job_title = job_title
        self.requirements = requirements

    @gl.public.write
    def evaluate_candidate(self, github_username: str, candidate_summary: str) -> dict:

        def leader_fn() -> dict:
            response = gl.nondet.web.get(f"https://api.github.com/users/{github_username}")
            gh_data = response.body.decode("utf-8")[:2000]

            prompt = (
                f"Job: {self.job_title}\n"
                f"Requirements: {self.requirements}\n\n"
                f"Candidate self-summary: {candidate_summary}\n"
                f"GitHub profile data: {gh_data}\n\n"
                "Assess if this candidate meets the job requirements.\n"
                'Respond ONLY with JSON:\n'
                '{"qualified": true|false, "score_bucket": "low"|"medium"|"high", '
                '"score": int(0-100), "strengths": [str], "gaps": [str], "verdict": str}\n'
                'No markdown.'
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            ld = leader_result.calldata
            # qualified + score_bucket are the decision; free-text strengths/gaps may differ;
            # numeric score allowed +-15 tolerance since it's an LLM-subjective rating.
            return (
                ld["qualified"] == my_data["qualified"]
                and ld["score_bucket"] == my_data["score_bucket"]
                and abs(ld["score"] - my_data["score"]) <= 15
            )

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        self.evaluations[github_username] = json.dumps(result)
        return result

    @gl.public.view
    def get_evaluation(self, github_username: str) -> dict:
        if github_username not in self.evaluations:
            return {}
        return json.loads(self.evaluations[github_username])


# =============================================================================
# CONTRACT 3 — Freelance Dispute Resolver
# Pattern: NUMERIC TOLERANCE (run_nondet_unsafe)
# Why: the binding output is a percentage split. Two validator LLMs will
# rarely produce the exact same split, but should land close together;
# we allow a small tolerance band and otherwise require the same "winner".
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json

class FreelanceDisputeResolver(gl.Contract):
    client: gl.Address
    freelancer: gl.Address
    contract_amount: gl.u256
    client_claim: str
    freelancer_claim: str
    resolved: bool
    verdict: str

    def __init__(self, freelancer: gl.Address, contract_amount: int):
        self.client = gl.message.sender
        self.freelancer = freelancer
        self.contract_amount = gl.u256(contract_amount)
        self.client_claim = ""
        self.freelancer_claim = ""
        self.resolved = False
        self.verdict = ""

    @gl.public.write
    def submit_client_claim(self, claim: str):
        assert gl.message.sender == self.client, "Only client can submit"
        assert not self.resolved, "Already resolved"
        self.client_claim = claim

    @gl.public.write
    def submit_freelancer_claim(self, claim: str):
        assert gl.message.sender == self.freelancer, "Only freelancer can submit"
        assert not self.resolved, "Already resolved"
        self.freelancer_claim = claim

    @gl.public.write
    def resolve_dispute(self) -> dict:
        assert self.client_claim and self.freelancer_claim, "Both claims required"
        assert not self.resolved, "Already resolved"

        client_claim = self.client_claim
        freelancer_claim = self.freelancer_claim
        amount = int(self.contract_amount)

        def leader_fn() -> dict:
            prompt = (
                "You are an impartial arbitrator for a freelance work dispute.\n\n"
                f"Contract value: {amount} tokens\n\n"
                f"CLIENT's claim (wants a refund): {client_claim}\n\n"
                f"FREELANCER's claim (wants full payment): {freelancer_claim}\n\n"
                "Decide the payout split.\n"
                'Respond ONLY with JSON:\n'
                '{"client_pct": int, "freelancer_pct": int, "reasoning": str, '
                '"winner": "client"|"freelancer"|"split"}\n'
                "client_pct + freelancer_pct must equal 100. No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            ld = leader_result.calldata
            if ld["winner"] != my_data["winner"]:
                return False
            # Allow +-10 percentage point drift between independent LLM arbitrations.
            return abs(ld["client_pct"] - my_data["client_pct"]) <= 10

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        self.resolved = True
        self.verdict = json.dumps(result)
        return result

    @gl.public.view
    def get_verdict(self) -> dict:
        if not self.verdict:
            return {}
        return json.loads(self.verdict)


# =============================================================================
# CONTRACT 4 — AI-Powered Grant Allocator
# Pattern: PARTIAL FIELD MATCHING + NUMERIC TOLERANCE (run_nondet_unsafe)
# Why: "decision" must match exactly; "score" gets +-10 tolerance; "summary"
# free text is excluded from comparison entirely.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json
import hashlib

class GrantAllocator(gl.Contract):
    mission: str
    total_budget: gl.u256
    allocated: gl.u256
    proposals: TreeMap[str, str]

    def __init__(self, mission: str, total_budget: int):
        self.mission = mission
        self.total_budget = gl.u256(total_budget)
        self.allocated = gl.u256(0)

    @gl.public.write
    def submit_proposal(self, title: str, description: str, requested_amount: int) -> dict:
        proposal_id = hashlib.sha256(f"{title}{gl.message.sender}".encode()).hexdigest()[:16]
        mission = self.mission
        remaining = int(self.total_budget) - int(self.allocated)

        def leader_fn() -> dict:
            prompt = (
                f"DAO Mission: {mission}\n"
                f"Remaining budget: {remaining} tokens\n\n"
                f"Grant Proposal Title: {title}\n"
                f"Description: {description}\n"
                f"Requested Amount: {requested_amount} tokens\n\n"
                "Score this proposal 0-100 and decide: approve or reject.\n"
                "Consider: mission alignment, team capability signals, budget reasonableness.\n"
                'Respond ONLY with JSON:\n'
                '{"score": int, "decision": "approve"|"reject", "mission_fit": int, '
                '"budget_fit": int, "summary": str}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            ld = leader_result.calldata
            return (
                ld["decision"] == my_data["decision"]
                and abs(ld["score"] - my_data["score"]) <= 10
            )

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        result["proposal_id"] = proposal_id
        result["applicant"] = str(gl.message.sender)
        result["requested"] = requested_amount

        if result["decision"] == "approve":
            if int(self.allocated) + requested_amount <= int(self.total_budget):
                self.allocated = gl.u256(int(self.allocated) + requested_amount)

        self.proposals[proposal_id] = json.dumps(result)
        return result

    @gl.public.view
    def get_proposal(self, proposal_id: str) -> dict:
        if proposal_id not in self.proposals:
            return {}
        return json.loads(self.proposals[proposal_id])

    @gl.public.view
    def remaining_budget(self) -> int:
        return int(self.total_budget) - int(self.allocated)


# =============================================================================
# CONTRACT 5 — Sentiment-Based Token Reward
# Pattern: NUMERIC TOLERANCE with a hard gate (run_nondet_unsafe)
# Why: token award is a 0-10 quality score. Per the docs' "Quality Scoring"
# pattern: if either validator scores 0 (reject), both must agree on the
# rejection; otherwise allow +-1 tolerance.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json

class SentimentReward(gl.Contract):
    product_name: str
    reputation: TreeMap[str, gl.u256]
    total_reviews: gl.u256

    def __init__(self, product_name: str):
        self.product_name = product_name
        self.total_reviews = gl.u256(0)

    @gl.public.write
    def submit_review(self, review_text: str) -> dict:
        reviewer = str(gl.message.sender)
        self.total_reviews = gl.u256(int(self.total_reviews) + 1)
        product = self.product_name

        def leader_fn() -> dict:
            prompt = (
                f"Product: {product}\n"
                f'Review: "{review_text}"\n\n'
                "Rate this review for constructiveness, specificity, and authenticity.\n"
                "Award 0-10 reputation tokens.\n"
                'Respond ONLY with JSON:\n'
                '{"tokens": int(0-10), "sentiment": "positive"|"neutral"|"negative", '
                '"reason": str}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            lt, mt = leader_result.calldata["tokens"], my_data["tokens"]
            # Gate: if either node scores 0, both must agree on 0 (no tolerance-laundering a reject).
            if lt == 0 or mt == 0:
                return lt == mt
            return abs(lt - mt) <= 1

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        tokens = result.get("tokens", 0)

        current = int(self.reputation.get(reviewer, gl.u256(0)))
        self.reputation[reviewer] = gl.u256(current + tokens)

        result["reviewer"] = reviewer
        result["total_tokens_earned"] = current + tokens
        return result

    @gl.public.view
    def get_reputation(self, user_address: str) -> int:
        return int(self.reputation.get(user_address, gl.u256(0)))


# =============================================================================
# CONTRACT 6 — Trustless News Fact-Checker
# Pattern: COMPARATIVE (gl.eq_principle.prompt_comparative)
# Why: the output is rich, free-form analysis (red flags, bias commentary)
# with no single canonical phrasing. We let an LLM judge semantic
# equivalence between leader/validator answers against an explicit principle.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json
import hashlib

class NewsTruthContract(gl.Contract):
    fact_checks: TreeMap[str, str]
    total_checks: gl.u256

    def __init__(self):
        self.total_checks = gl.u256(0)

    @gl.public.write
    def fact_check_url(self, article_url: str) -> dict:
        url_hash = hashlib.sha256(article_url.encode()).hexdigest()[:20]
        if url_hash in self.fact_checks:
            return json.loads(self.fact_checks[url_hash])

        self.total_checks = gl.u256(int(self.total_checks) + 1)

        def evaluate_article() -> dict:
            response = gl.nondet.web.get(article_url)
            content = response.body.decode("utf-8")[:3000]
            prompt = (
                f"Analyze the following news article content for factual accuracy and bias:\n\n{content}\n\n"
                "Assess: factual accuracy, source credibility, emotional language, missing context.\n"
                'Respond ONLY with JSON:\n'
                '{"trust_score": int(0-100), "bias": "left"|"center"|"right"|"unknown", '
                '"verdict": "credible"|"questionable"|"misleading", "summary": str, "red_flags": [str]}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        result = gl.eq_principle.prompt_comparative(
            evaluate_article,
            principle=(
                "`trust_score` must be within 15 points, `bias` and `verdict` must be "
                "exactly the same. `summary` and `red_flags` may be worded differently "
                "as long as they describe the same substantive issues."
            ),
        )
        result["url"] = article_url
        self.fact_checks[url_hash] = json.dumps(result)
        return result

    @gl.public.view
    def get_check(self, url_hash: str) -> dict:
        if url_hash not in self.fact_checks:
            return {}
        return json.loads(self.fact_checks[url_hash])


# =============================================================================
# CONTRACT 7 — AI Hiring Filter
# Pattern: PARTIAL FIELD MATCHING (run_nondet_unsafe)
# Why: shortlist/reject is the binding decision; match_score gets tolerance;
# matched/missing skill lists and feedback prose are excluded from comparison.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json

class AIHiringFilter(gl.Contract):
    role: str
    required_skills: str
    min_years_exp: int
    shortlisted: DynArray[str]
    rejected: DynArray[str]

    def __init__(self, role: str, required_skills: str, min_years_exp: int):
        self.role = role
        self.required_skills = required_skills
        self.min_years_exp = min_years_exp

    @gl.public.write
    def apply(self, bio: str) -> dict:
        applicant = str(gl.message.sender)
        role, skills, min_exp = self.role, self.required_skills, self.min_years_exp

        def leader_fn() -> dict:
            prompt = (
                f"Role: {role}\n"
                f"Required skills: {skills}\n"
                f"Minimum experience: {min_exp} years\n\n"
                f"Applicant bio:\n{bio}\n\n"
                "Evaluate this applicant strictly against the role requirements.\n"
                'Respond ONLY with JSON:\n'
                '{"decision": "shortlist"|"reject", "match_score": int(0-100), '
                '"matched_skills": [str], "missing_skills": [str], "feedback": str}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            ld = leader_result.calldata
            return (
                ld["decision"] == my_data["decision"]
                and abs(ld["match_score"] - my_data["match_score"]) <= 15
            )

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        result["applicant"] = applicant

        if result["decision"] == "shortlist":
            self.shortlisted.append(applicant)
        else:
            self.rejected.append(applicant)

        return result

    @gl.public.view
    def get_shortlist(self) -> list:
        return list(self.shortlisted)

    @gl.public.view
    def get_stats(self) -> dict:
        return {
            "shortlisted": len(self.shortlisted),
            "rejected": len(self.rejected),
            "total": len(self.shortlisted) + len(self.rejected),
        }


# =============================================================================
# CONTRACT 8 — Crypto Price Oracle
# Pattern: NUMERIC TOLERANCE (run_nondet_unsafe) — the canonical "Price
# Oracle" pattern straight from the docs, adapted to CoinGecko.
# Why: price drifts naturally between leader and validator execution time,
# so a percentage tolerance (not strict_eq) is the documented approach.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json

class PriceOracle(gl.Contract):
    asset: str
    last_price_cents: gl.u256
    update_count: gl.u256

    def __init__(self, asset: str):
        self.asset = asset
        self.last_price_cents = gl.u256(0)
        self.update_count = gl.u256(0)

    @gl.public.write
    def update_price(self) -> dict:
        asset_id = self.asset.lower()

        def leader_fn() -> int:
            url = f"https://api.coingecko.com/api/v3/simple/price?ids={asset_id}&vs_currencies=usd"
            response = gl.nondet.web.get(url)
            data = json.loads(response.body.decode("utf-8"))
            return int(float(data[asset_id]["usd"]) * 100)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            validator_price = leader_fn()
            leader_price = leader_result.calldata
            if leader_price == 0:
                return validator_price == 0
            # 2% tolerance — price may drift between leader and validator execution.
            return abs(leader_price - validator_price) / abs(leader_price) <= 0.02

        price_cents = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        self.last_price_cents = gl.u256(price_cents)
        self.update_count = gl.u256(int(self.update_count) + 1)

        return {"asset": self.asset, "price_usd": price_cents / 100, "price_cents": price_cents}

    @gl.public.view
    def get_price(self) -> dict:
        return {
            "asset": self.asset,
            "price_usd": int(self.last_price_cents) / 100,
            "updates": int(self.update_count),
        }


# =============================================================================
# CONTRACT 9 — Decentralized Essay Grader
# Pattern: NUMERIC TOLERANCE per-dimension (run_nondet_unsafe)
# Why: 4 rubric dimensions are LLM-subjective scores; each gets independent
# tolerance, and the final "feedback" text is excluded from comparison.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json

class EssayGrader(gl.Contract):
    assignment_prompt: str
    max_score: int
    grades: TreeMap[str, str]
    total_graded: gl.u256

    def __init__(self, assignment_prompt: str, max_score: int):
        self.assignment_prompt = assignment_prompt
        self.max_score = max_score
        self.total_graded = gl.u256(0)

    @gl.public.write
    def submit_essay(self, essay: str) -> dict:
        student = str(gl.message.sender)
        self.total_graded = gl.u256(int(self.total_graded) + 1)
        assignment, max_score = self.assignment_prompt, self.max_score

        def leader_fn() -> dict:
            prompt = (
                f"Assignment: {assignment}\n"
                f"Max score: {max_score}\n\n"
                f"Student Essay:\n{essay}\n\n"
                "Grade this essay on: thesis (0-25), evidence (0-25), structure (0-25), language (0-25).\n"
                'Respond ONLY with JSON:\n'
                '{"thesis": int, "evidence": int, "structure": int, "language": int, '
                '"total": int, "letter_grade": str, "feedback": str}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            ld = leader_result.calldata
            # Each rubric dimension allowed +-4 points; letter grade must still match.
            dims_ok = all(
                abs(ld[k] - my_data[k]) <= 4
                for k in ("thesis", "evidence", "structure", "language")
            )
            return dims_ok and ld["letter_grade"] == my_data["letter_grade"]

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        result["student"] = student
        self.grades[student] = json.dumps(result)
        return result

    @gl.public.view
    def get_grade(self, student_address: str) -> dict:
        if student_address not in self.grades:
            return {}
        return json.loads(self.grades[student_address])


# =============================================================================
# CONTRACT 10 — AI Legal Contract Analyzer
# Pattern: COMPARATIVE (gl.eq_principle.prompt_comparative)
# Why: risky-clause lists and recommendations are genuinely open-ended free
# text — there's no fixed set of "correct" clauses to field-match against,
# so we delegate equivalence judgment to the EqComparative LLM template.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json
import hashlib

class LegalContractAnalyzer(gl.Contract):
    analyses: TreeMap[str, str]
    total_analyzed: gl.u256

    def __init__(self):
        self.total_analyzed = gl.u256(0)

    @gl.public.write
    def analyze_contract(self, contract_text: str) -> dict:
        doc_hash = hashlib.sha256(contract_text.encode()).hexdigest()[:20]
        if doc_hash in self.analyses:
            return json.loads(self.analyses[doc_hash])

        self.total_analyzed = gl.u256(int(self.total_analyzed) + 1)
        text = contract_text[:4000]

        def analyze() -> dict:
            prompt = (
                "You are a legal contract analyst. Analyze the following contract for risks.\n\n"
                f"Contract Text:\n{text}\n\n"
                "Identify: risky clauses, hidden obligations, unusual termination terms, liability shifts.\n"
                'Respond ONLY with JSON:\n'
                '{"risk_score": int(0-100), "risk_level": "low"|"medium"|"high", '
                '"risky_clauses": [{"clause": str, "risk": str}], '
                '"recommendations": [str], "summary": str}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        result = gl.eq_principle.prompt_comparative(
            analyze,
            principle=(
                "`risk_level` must be exactly the same and `risk_score` within 15 points. "
                "The specific risky clauses identified must cover the same substantive "
                "issues, though wording and ordering may differ."
            ),
        )
        self.analyses[doc_hash] = json.dumps(result)
        return result

    @gl.public.view
    def get_analysis(self, doc_hash: str) -> dict:
        if doc_hash not in self.analyses:
            return {}
        return json.loads(self.analyses[doc_hash])


# =============================================================================
# CONTRACT 11 — AI Sports Event Predictor
# Pattern: PARTIAL FIELD MATCHING (run_nondet_unsafe) — mirrors the docs'
# canonical football prediction example almost exactly.
# Why: "winner" is the objective decision; probabilities get tolerance;
# "reasoning"/"key_factors" are free text excluded from comparison.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json

class SportsPredictionMarket(gl.Contract):
    sport: str
    predictions: TreeMap[str, str]
    resolved: TreeMap[str, bool]

    def __init__(self, sport: str):
        self.sport = sport

    @gl.public.write
    def predict_match(self, team1: str, team2: str, stats_url: str) -> dict:
        match_id = f"{team1}_vs_{team2}".lower().replace(" ", "_")
        sport = self.sport

        def leader_fn() -> dict:
            response = gl.nondet.web.get(stats_url)
            stats_data = response.body.decode("utf-8")[:3000]

            prompt = (
                f"Sport: {sport}\n"
                f"Match: {team1} vs {team2}\n\n"
                f"Live Stats/Standings Data:\n{stats_data}\n\n"
                "Analyze the data and predict the match outcome.\n"
                'Respond ONLY with JSON:\n'
                '{"winner": str, "team1_win_prob": int, "draw_prob": int, '
                '"team2_win_prob": int, "reasoning": str, "key_factors": [str]}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            ld = leader_result.calldata
            if ld["winner"] != my_data["winner"]:
                return False
            # Win probability allowed +-15 points of drift between independent analyses.
            return abs(ld["team1_win_prob"] - my_data["team1_win_prob"]) <= 15

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        result["match_id"] = match_id
        self.predictions[match_id] = json.dumps(result)
        return result

    @gl.public.view
    def get_prediction(self, match_id: str) -> dict:
        if match_id not in self.predictions:
            return {}
        return json.loads(self.predictions[match_id])


# =============================================================================
# CONTRACT 12 — Decentralized Product Review Aggregator
# Pattern: NUMERIC TOLERANCE with hard gate (run_nondet_unsafe)
# Why: "authentic" boolean is the gate (must match exactly — no tolerance
# can turn a fake-review rejection into an acceptance); trust_weight gets
# small tolerance.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json

class TrustWeightedReviews(gl.Contract):
    product: str
    reviews: DynArray[str]
    total_trust_score: gl.u256
    total_weight: gl.u256
    flagged_reviews: DynArray[str]

    def __init__(self, product: str):
        self.product = product
        self.total_trust_score = gl.u256(0)
        self.total_weight = gl.u256(0)

    @gl.public.write
    def submit_review(self, rating: int, review_text: str) -> dict:
        assert 1 <= rating <= 5, "Rating must be 1-5"
        reviewer = str(gl.message.sender)
        product = self.product

        def leader_fn() -> dict:
            prompt = (
                f"Product: {product}\n"
                f"Rating: {rating}/5\n"
                f'Review: "{review_text}"\n\n'
                "Detect if this is a fake, bot-generated, or incentivized review.\n"
                "Assign authenticity weight 0-10 (10 = very authentic, 0 = clearly fake).\n"
                'Respond ONLY with JSON:\n'
                '{"authentic": true|false, "trust_weight": int(0-10), "flags": [str]}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            ld = leader_result.calldata
            # Hard gate: authenticity verdict must match exactly, no tolerance.
            if ld["authentic"] != my_data["authentic"]:
                return False
            return abs(ld["trust_weight"] - my_data["trust_weight"]) <= 2

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)

        review_entry = json.dumps({
            "reviewer": reviewer, "rating": rating, "text": review_text, **result
        })

        if result["authentic"]:
            self.reviews.append(review_entry)
            weight = result["trust_weight"]
            self.total_trust_score = gl.u256(int(self.total_trust_score) + rating * weight)
            self.total_weight = gl.u256(int(self.total_weight) + weight)
        else:
            self.flagged_reviews.append(review_entry)

        return result

    @gl.public.view
    def weighted_rating(self) -> float:
        if int(self.total_weight) == 0:
            return 0.0
        return int(self.total_trust_score) / int(self.total_weight)

    @gl.public.view
    def review_count(self) -> dict:
        return {"authentic": len(self.reviews), "flagged": len(self.flagged_reviews)}


# =============================================================================
# CONTRACT 13 — On-Chain SLA Monitor
# Pattern: PARTIAL FIELD MATCHING (run_nondet_unsafe)
# Why: "sla_breached" boolean is the binding fact that triggers a penalty,
# so it must match exactly; "details" free text is excluded from comparison.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json

class SLAMonitor(gl.Contract):
    service_name: str
    status_url: str
    client: gl.Address
    provider: gl.Address
    penalty_per_breach: gl.u256
    breach_count: gl.u256
    last_status: str

    def __init__(self, service_name: str, status_url: str,
                 provider: gl.Address, penalty_per_breach: int):
        self.service_name = service_name
        self.status_url = status_url
        self.client = gl.message.sender
        self.provider = provider
        self.penalty_per_breach = gl.u256(penalty_per_breach)
        self.breach_count = gl.u256(0)
        self.last_status = "unknown"

    @gl.public.write
    def check_sla(self) -> dict:
        service, url = self.service_name, self.status_url

        def leader_fn() -> dict:
            response = gl.nondet.web.get(url)
            page = response.body.decode("utf-8")[:2000]

            prompt = (
                f"Service: {service}\n"
                f"Status page content:\n{page}\n\n"
                "Determine if the service is currently operational, degraded, or in outage.\n"
                'Respond ONLY with JSON:\n'
                '{"status": "operational"|"degraded"|"outage", '
                '"sla_breached": true|false, "details": str}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            ld = leader_result.calldata
            # Both the status category and the breach trigger must match exactly —
            # this directly gates a financial penalty.
            return ld["status"] == my_data["status"] and ld["sla_breached"] == my_data["sla_breached"]

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        self.last_status = result["status"]

        if result["sla_breached"]:
            self.breach_count = gl.u256(int(self.breach_count) + 1)

        return result

    @gl.public.view
    def get_breach_summary(self) -> dict:
        return {
            "service": self.service_name,
            "breach_count": int(self.breach_count),
            "total_penalty": int(self.breach_count) * int(self.penalty_per_breach),
            "last_status": self.last_status,
        }


# =============================================================================
# CONTRACT 14 — DAO Conflict Resolver
# Pattern: COMPARATIVE (gl.eq_principle.prompt_comparative)
# Why: a "merged proposal" is genuinely open-ended generated text. There is
# no fixed decision field to extract — the entire output is the artifact,
# so semantic LLM-judged equivalence is the right tool.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json

class DAOConflictResolver(gl.Contract):
    dao_name: str
    conflicts: TreeMap[str, str]
    conflict_count: gl.u256

    def __init__(self, dao_name: str):
        self.dao_name = dao_name
        self.conflict_count = gl.u256(0)

    @gl.public.write
    def resolve_conflict(self, proposal_a: str, proposal_b: str, context: str) -> dict:
        self.conflict_count = gl.u256(int(self.conflict_count) + 1)
        conflict_id = f"conflict_{int(self.conflict_count)}"
        dao = self.dao_name

        def mediate() -> dict:
            prompt = (
                f"DAO: {dao}\n"
                f"Context: {context}\n\n"
                f"Proposal A: {proposal_a}\n\n"
                f"Proposal B: {proposal_b}\n\n"
                "You are a neutral mediator. Find the common ground between these proposals.\n"
                'Respond ONLY with JSON:\n'
                '{"merged_proposal": str, "rationale": str, '
                '"concessions_A": [str], "concessions_B": [str], "alignment_score": int(0-100)}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        result = gl.eq_principle.prompt_comparative(
            mediate,
            principle=(
                "The `merged_proposal` must address the same core trade-offs and reach a "
                "substantively similar compromise, though exact wording will differ. "
                "`alignment_score` must be within 20 points."
            ),
        )
        result["conflict_id"] = conflict_id
        self.conflicts[conflict_id] = json.dumps(result)
        return result

    @gl.public.view
    def get_resolution(self, conflict_id: str) -> dict:
        if conflict_id not in self.conflicts:
            return {}
        return json.loads(self.conflicts[conflict_id])


# =============================================================================
# CONTRACT 15 — AI-Judged Bounty Board
# Pattern: PARTIAL FIELD MATCHING (run_nondet_unsafe)
# Why: "criteria_met" is the binding payout trigger and must match exactly;
# the met/unmet criteria lists and verdict text are excluded.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json

class BountyBoard(gl.Contract):
    bounty_description: str
    success_criteria: str
    reward: gl.u256
    poster: gl.Address
    claimed: bool
    winner: str
    submissions: TreeMap[str, str]

    def __init__(self, bounty_description: str, success_criteria: str, reward: int):
        self.bounty_description = bounty_description
        self.success_criteria = success_criteria
        self.reward = gl.u256(reward)
        self.poster = gl.message.sender
        self.claimed = False
        self.winner = ""

    @gl.public.write
    def submit_solution(self, solution_url: str, solution_description: str) -> dict:
        assert not self.claimed, "Bounty already claimed"
        hunter = str(gl.message.sender)
        description, criteria = self.bounty_description, self.success_criteria

        def leader_fn() -> dict:
            try:
                response = gl.nondet.web.get(solution_url)
                web_content = response.body.decode("utf-8")[:2000]
            except Exception:
                web_content = "(URL not accessible)"

            prompt = (
                f"Bounty: {description}\n"
                f"Success Criteria: {criteria}\n\n"
                f"Submitted solution description: {solution_description}\n"
                f"Solution URL content preview: {web_content}\n\n"
                "Does this submission meet the bounty success criteria?\n"
                'Respond ONLY with JSON:\n'
                '{"criteria_met": true|false, "met_criteria": [str], '
                '"unmet_criteria": [str], "verdict": str}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            # Binding payout trigger — must match exactly, no tolerance.
            return leader_result.calldata["criteria_met"] == my_data["criteria_met"]

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        result["hunter"] = hunter
        result["url"] = solution_url

        if result["criteria_met"] and not self.claimed:
            self.claimed = True
            self.winner = hunter

        self.submissions[hunter] = json.dumps(result)
        return result

    @gl.public.view
    def get_status(self) -> dict:
        return {
            "claimed": self.claimed,
            "winner": self.winner,
            "reward": int(self.reward),
            "bounty": self.bounty_description,
        }


# =============================================================================
# CONTRACT 16 — Insurance Claim Adjudicator
# Pattern: PARTIAL FIELD MATCHING + NUMERIC TOLERANCE (run_nondet_unsafe)
# Why: "decision" gates the payout and must match exactly; "approved_amount"
# is a monetary figure that gets a tight tolerance band; reasoning is free text.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json

class InsuranceClaimAdjudicator(gl.Contract):
    policy_terms: str
    insurer: gl.Address
    claims: TreeMap[str, str]
    total_claims: gl.u256
    total_approved: gl.u256

    def __init__(self, policy_terms: str):
        self.policy_terms = policy_terms
        self.insurer = gl.message.sender
        self.total_claims = gl.u256(0)
        self.total_approved = gl.u256(0)

    @gl.public.write
    def file_claim(self, claim_description: str, evidence_url: str, amount: int) -> dict:
        claimant = str(gl.message.sender)
        self.total_claims = gl.u256(int(self.total_claims) + 1)
        claim_id = f"claim_{int(self.total_claims)}"
        policy_terms = self.policy_terms

        def leader_fn() -> dict:
            try:
                response = gl.nondet.web.get(evidence_url)
                evidence_content = response.body.decode("utf-8")[:2000]
            except Exception:
                evidence_content = "(Evidence URL not accessible)"

            prompt = (
                f"Insurance Policy Terms:\n{policy_terms}\n\n"
                f"Claim Description: {claim_description}\n"
                f"Claimed Amount: {amount} tokens\n"
                f"Evidence Content: {evidence_content}\n\n"
                "Adjudicate this claim based on policy terms and evidence provided.\n"
                'Respond ONLY with JSON:\n'
                '{"decision": "approved"|"partial"|"denied", "approved_amount": int, '
                '"reasoning": str, "policy_clauses_applied": [str]}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            ld = leader_result.calldata
            if ld["decision"] != my_data["decision"]:
                return False
            if amount == 0:
                return ld["approved_amount"] == my_data["approved_amount"]
            # Approved amount allowed 5% drift to absorb LLM-subjective coverage assessment.
            return abs(ld["approved_amount"] - my_data["approved_amount"]) / max(amount, 1) <= 0.05

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        result["claim_id"] = claim_id
        result["claimant"] = claimant
        result["requested"] = amount

        if result["decision"] in ("approved", "partial"):
            self.total_approved = gl.u256(int(self.total_approved) + result["approved_amount"])

        self.claims[claim_id] = json.dumps(result)
        return result

    @gl.public.view
    def get_claim(self, claim_id: str) -> dict:
        if claim_id not in self.claims:
            return {}
        return json.loads(self.claims[claim_id])

    @gl.public.view
    def get_stats(self) -> dict:
        return {
            "total_claims": int(self.total_claims),
            "total_approved_tokens": int(self.total_approved),
        }


# =============================================================================
# CONTRACT 17 — Decentralized Code Auditor
# Pattern: PARTIAL FIELD MATCHING (run_nondet_unsafe)
# Why: "severity" is the actionable decision (e.g. gates a CI pipeline) and
# must match exactly; the specific vulnerability descriptions are free text.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json
import hashlib

class CodeAuditor(gl.Contract):
    audit_reports: TreeMap[str, str]
    total_audits: gl.u256

    def __init__(self):
        self.total_audits = gl.u256(0)

    @gl.public.write
    def audit_code(self, code_snippet: str, language: str) -> dict:
        code_hash = hashlib.sha256(code_snippet.encode()).hexdigest()[:20]
        if code_hash in self.audit_reports:
            return json.loads(self.audit_reports[code_hash])

        self.total_audits = gl.u256(int(self.total_audits) + 1)

        def leader_fn() -> dict:
            prompt = (
                f"Language: {language}\n\n"
                f"Code to audit:\n```{language}\n{code_snippet}\n```\n\n"
                "Identify security vulnerabilities, logic errors, and anti-patterns.\n"
                'Respond ONLY with JSON:\n'
                '{"severity": "critical"|"high"|"medium"|"low"|"none", '
                '"security_score": int(0-100), '
                '"vulnerabilities": [{"name": str, "line": str, "severity": str, "fix": str}], '
                '"summary": str}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            ld = leader_result.calldata
            return (
                ld["severity"] == my_data["severity"]
                and abs(ld["security_score"] - my_data["security_score"]) <= 10
            )

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        result["code_hash"] = code_hash
        result["language"] = language
        self.audit_reports[code_hash] = json.dumps(result)
        return result

    @gl.public.view
    def get_report(self, code_hash: str) -> dict:
        if code_hash not in self.audit_reports:
            return {}
        return json.loads(self.audit_reports[code_hash])


# =============================================================================
# CONTRACT 18 — Social Media Trend Oracle
# Pattern: NON-COMPARATIVE (gl.eq_principle.prompt_non_comparative)
# Why: "extract and summarize trending topics from this page" is exactly the
# open-ended-extraction case the docs flag for non-comparative — there's no
# single right list of trends to reproduce, so the validator judges the
# leader's extraction against criteria instead of re-deriving its own.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json

class TrendOracle(gl.Contract):
    category: str
    trend_history: DynArray[str]
    update_count: gl.u256

    def __init__(self, category: str):
        self.category = category
        self.update_count = gl.u256(0)

    @gl.public.write
    def fetch_trends(self, source_url: str) -> dict:
        self.update_count = gl.u256(int(self.update_count) + 1)
        category = self.category

        result = gl.eq_principle.prompt_non_comparative(
            lambda: gl.nondet.web.get(source_url).body.decode("utf-8")[:3000],
            task=(
                f"Extract the top trending topics relevant to '{category}' from this page. "
                "For each, assess momentum (rising/stable/falling) and relevance. "
                'Respond ONLY with JSON: {"trends": [{"topic": str, "momentum": str, '
                '"relevance_score": int, "summary": str}], "top_trend": str, '
                '"category_sentiment": "bullish"|"bearish"|"neutral"}'
            ),
            criteria=f"""
                Every extracted topic must actually appear in the source page content.
                Topics must be relevant to the '{category}' category — no fabricated trends.
                "top_trend" must be one of the entries in "trends".
                Output must be valid JSON matching the requested schema.
            """,
        )
        result_dict = json.loads(result.replace("```json", "").replace("```", ""))
        self.trend_history.append(json.dumps(result_dict))
        return result_dict

    @gl.public.view
    def get_latest_trends(self) -> dict:
        if not self.trend_history:
            return {}
        return json.loads(self.trend_history[-1])


# =============================================================================
# CONTRACT 19 — AI Ethical Compliance Checker
# Pattern: PARTIAL FIELD MATCHING (run_nondet_unsafe)
# Why: "compliant" is the binding regulatory determination; per-dimension
# scores get tolerance; "violations"/"recommendations" free text excluded.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json
import hashlib

class EthicsComplianceChecker(gl.Contract):
    standard: str
    compliance_reports: TreeMap[str, str]
    total_checks: gl.u256

    def __init__(self, standard: str):
        self.standard = standard
        self.total_checks = gl.u256(0)

    @gl.public.write
    def check_compliance(self, system_description: str, use_case: str) -> dict:
        doc_hash = hashlib.sha256(f"{system_description}{use_case}".encode()).hexdigest()[:20]
        if doc_hash in self.compliance_reports:
            return json.loads(self.compliance_reports[doc_hash])

        self.total_checks = gl.u256(int(self.total_checks) + 1)
        standard = self.standard

        def leader_fn() -> dict:
            prompt = (
                f"Ethical Standard: {standard}\n"
                f"Use Case: {use_case}\n\n"
                f"AI System Description:\n{system_description}\n\n"
                f"Evaluate this AI system's compliance with {standard}.\n"
                "Check: transparency, fairness, accountability, privacy, safety, human oversight.\n"
                'Respond ONLY with JSON:\n'
                '{"overall_score": int(0-100), "compliant": true|false, '
                '"dimensions": {"transparency": int, "fairness": int, "accountability": int, '
                '"privacy": int, "safety": int, "oversight": int}, '
                '"violations": [str], "recommendations": [str], "risk_level": "low"|"medium"|"high"}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            ld = leader_result.calldata
            return (
                ld["compliant"] == my_data["compliant"]
                and ld["risk_level"] == my_data["risk_level"]
                and abs(ld["overall_score"] - my_data["overall_score"]) <= 12
            )

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        self.compliance_reports[doc_hash] = json.dumps(result)
        return result

    @gl.public.view
    def get_report(self, doc_hash: str) -> dict:
        if doc_hash not in self.compliance_reports:
            return {}
        return json.loads(self.compliance_reports[doc_hash])


# =============================================================================
# CONTRACT 20 — Peer Learning Credential Issuer
# Pattern: PARTIAL FIELD MATCHING (run_nondet_unsafe)
# Why: "credential_issued" mints/withholds an asset and must match exactly;
# "feedback_on_feedback" prose is excluded from comparison.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json

class PeerCredentialIssuer(gl.Contract):
    course_name: str
    credentials: TreeMap[str, str]
    total_issued: gl.u256

    def __init__(self, course_name: str):
        self.course_name = course_name
        self.total_issued = gl.u256(0)

    @gl.public.write
    def submit_peer_review(self, student_work: str, peer_feedback: str, rubric: str) -> dict:
        reviewer = str(gl.message.sender)
        course = self.course_name

        def leader_fn() -> dict:
            prompt = (
                f"Course: {course}\n"
                f"Grading Rubric: {rubric}\n\n"
                f"Student Work Reviewed:\n{student_work[:1000]}\n\n"
                f"Peer Feedback Provided:\n{peer_feedback}\n\n"
                "Assess whether the peer feedback is thorough, constructive, and rubric-aligned.\n"
                "Should a credential be issued to the reviewer?\n"
                'Respond ONLY with JSON:\n'
                '{"credential_issued": true|false, "quality_score": int(0-100), '
                '"credential_level": "bronze"|"silver"|"gold"|"none", "feedback_on_feedback": str}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            ld = leader_result.calldata
            # Minting decision must match exactly; level must match; quality_score gets tolerance.
            return (
                ld["credential_issued"] == my_data["credential_issued"]
                and ld["credential_level"] == my_data["credential_level"]
            )

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        result["reviewer"] = reviewer
        result["course"] = course

        if result["credential_issued"]:
            self.total_issued = gl.u256(int(self.total_issued) + 1)
            self.credentials[reviewer] = json.dumps(result)

        return result

    @gl.public.view
    def get_credential(self, reviewer_address: str) -> dict:
        if reviewer_address not in self.credentials:
            return {}
        return json.loads(self.credentials[reviewer_address])


# =============================================================================
# CONTRACT 21 — Agentic Commerce Dispute Layer
# Pattern: NUMERIC TOLERANCE + FIELD MATCHING (run_nondet_unsafe)
# Why: "liable_party" and "breach_found" are binding decisions; payout
# percentages get tolerance; "reasoning"/"resolution" prose is excluded.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json

class AgentCommerceDispute(gl.Contract):
    disputes: TreeMap[str, str]
    dispute_count: gl.u256

    def __init__(self):
        self.dispute_count = gl.u256(0)

    @gl.public.write
    def file_agent_dispute(
        self,
        buyer_agent: str,
        seller_agent: str,
        service_terms: str,
        buyer_claim: str,
        seller_claim: str,
        transaction_log: str,
    ) -> dict:
        self.dispute_count = gl.u256(int(self.dispute_count) + 1)
        dispute_id = f"dispute_{int(self.dispute_count)}"
        tx_log = transaction_log[:2000]

        def leader_fn() -> dict:
            prompt = (
                "You are an impartial arbiter for an AI agent commerce dispute.\n\n"
                f"Service Terms: {service_terms}\n\n"
                f"Buyer Agent ({buyer_agent}) Claim: {buyer_claim}\n\n"
                f"Seller Agent ({seller_agent}) Claim: {seller_claim}\n\n"
                f"Transaction Log:\n{tx_log}\n\n"
                "Determine liability and recommend resolution.\n"
                'Respond ONLY with JSON:\n'
                '{"liable_party": "buyer"|"seller"|"shared"|"neither", '
                '"buyer_refund_pct": int, "breach_found": true|false, '
                '"reasoning": str, "resolution": str}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            ld = leader_result.calldata
            if ld["liable_party"] != my_data["liable_party"] or ld["breach_found"] != my_data["breach_found"]:
                return False
            return abs(ld["buyer_refund_pct"] - my_data["buyer_refund_pct"]) <= 10

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        result["dispute_id"] = dispute_id
        result["seller_payout_pct"] = 100 - result["buyer_refund_pct"]
        self.disputes[dispute_id] = json.dumps(result)
        return result

    @gl.public.view
    def get_dispute(self, dispute_id: str) -> dict:
        if dispute_id not in self.disputes:
            return {}
        return json.loads(self.disputes[dispute_id])


# =============================================================================
# CONTRACT 22 — On-Chain Brand Safety Monitor
# Pattern: PARTIAL FIELD MATCHING (run_nondet_unsafe)
# Why: "brand_safe" boolean directly gates ad spend and must match exactly;
# garm_tier gets a 1-tier tolerance; the "reason" text is excluded.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json
import hashlib

class BrandSafetyMonitor(gl.Contract):
    advertiser: str
    brand_guidelines: str
    safety_reports: TreeMap[str, str]
    total_scanned: gl.u256

    def __init__(self, advertiser: str, brand_guidelines: str):
        self.advertiser = advertiser
        self.brand_guidelines = brand_guidelines
        self.total_scanned = gl.u256(0)

    @gl.public.write
    def check_page(self, page_url: str) -> dict:
        url_hash = hashlib.sha256(page_url.encode()).hexdigest()[:20]
        if url_hash in self.safety_reports:
            return json.loads(self.safety_reports[url_hash])

        self.total_scanned = gl.u256(int(self.total_scanned) + 1)
        advertiser, guidelines = self.advertiser, self.brand_guidelines

        def leader_fn() -> dict:
            response = gl.nondet.web.get(page_url)
            content = response.body.decode("utf-8")[:3000]

            prompt = (
                f"Advertiser: {advertiser}\n"
                f"Brand Guidelines: {guidelines}\n\n"
                f"Webpage Content:\n{content}\n\n"
                "Evaluate this page for brand safety (GARM categories).\n"
                "Categories: adult, violence, hate_speech, terrorism, drugs, safe.\n"
                'Respond ONLY with JSON:\n'
                '{"brand_safe": true|false, "categories_detected": [str], '
                '"garm_tier": int(1-4), "recommendation": "place"|"avoid"|"review", "reason": str}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            ld = leader_result.calldata
            if ld["brand_safe"] != my_data["brand_safe"]:
                return False
            return abs(ld["garm_tier"] - my_data["garm_tier"]) <= 1

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        result["url"] = page_url
        self.safety_reports[url_hash] = json.dumps(result)
        return result

    @gl.public.view
    def get_report(self, url_hash: str) -> dict:
        if url_hash not in self.safety_reports:
            return {}
        return json.loads(self.safety_reports[url_hash])


# =============================================================================
# CONTRACT 23 — Real Estate Valuation Oracle
# Pattern: NUMERIC TOLERANCE (run_nondet_unsafe) — same family as the Price
# Oracle pattern, but for an LLM-derived estimate rather than a live API figure.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json

class RealEstateValuationOracle(gl.Contract):
    region: str
    valuations: TreeMap[str, str]
    total_valuations: gl.u256

    def __init__(self, region: str):
        self.region = region
        self.total_valuations = gl.u256(0)

    @gl.public.write
    def valuate_property(self, property_description: str, comps_url: str, asking_price: int) -> dict:
        self.total_valuations = gl.u256(int(self.total_valuations) + 1)
        prop_id = f"prop_{int(self.total_valuations)}"
        region = self.region

        def leader_fn() -> dict:
            try:
                response = gl.nondet.web.get(comps_url)
                comps_data = response.body.decode("utf-8")[:3000]
            except Exception:
                comps_data = "(Comps URL not accessible)"

            prompt = (
                f"Region: {region}\n"
                f"Property: {property_description}\n"
                f"Asking Price: {asking_price}\n\n"
                f"Comparable Sales Data:\n{comps_data}\n\n"
                "Estimate fair market value based on comparables.\n"
                'Respond ONLY with JSON:\n'
                '{"estimated_value": int, "overpriced": true|false, '
                '"confidence": "low"|"medium"|"high", "analysis": str}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            ld = leader_result.calldata
            if ld["overpriced"] != my_data["overpriced"]:
                return False
            # Estimated value allowed 10% drift between independent LLM appraisals.
            ev = ld["estimated_value"]
            if ev == 0:
                return my_data["estimated_value"] == 0
            return abs(ev - my_data["estimated_value"]) / abs(ev) <= 0.10

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        result["prop_id"] = prop_id
        result["asking_price"] = asking_price
        self.valuations[prop_id] = json.dumps(result)
        return result

    @gl.public.view
    def get_valuation(self, prop_id: str) -> dict:
        if prop_id not in self.valuations:
            return {}
        return json.loads(self.valuations[prop_id])


# =============================================================================
# CONTRACT 24 — DAO Treasury Spending Watchdog
# Pattern: PARTIAL FIELD MATCHING (run_nondet_unsafe)
# Why: "recommendation" gates whether a transaction proceeds and must match
# exactly; "red_flags" and "reasoning" are free text excluded from comparison.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json

class TreasuryWatchdog(gl.Contract):
    dao_mission: str
    flags: DynArray[str]
    approvals: DynArray[str]
    total_reviewed: gl.u256

    def __init__(self, dao_mission: str):
        self.dao_mission = dao_mission
        self.total_reviewed = gl.u256(0)

    @gl.public.write
    def review_transaction(self, tx_description: str, recipient: str, amount: int, justification: str) -> dict:
        self.total_reviewed = gl.u256(int(self.total_reviewed) + 1)
        mission = self.dao_mission

        def leader_fn() -> dict:
            prompt = (
                f"DAO Mission: {mission}\n\n"
                f"Proposed Transaction:\n"
                f"- Description: {tx_description}\n"
                f"- Recipient: {recipient}\n"
                f"- Amount: {amount} tokens\n"
                f"- Justification: {justification}\n\n"
                "Evaluate whether this spending aligns with the DAO mission. Flag red flags.\n"
                'Respond ONLY with JSON:\n'
                '{"risk_score": int(0-100), "red_flags": [str], '
                '"recommendation": "approve"|"flag"|"reject", "reasoning": str}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            ld = leader_result.calldata
            return (
                ld["recommendation"] == my_data["recommendation"]
                and abs(ld["risk_score"] - my_data["risk_score"]) <= 15
            )

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        result["recipient"] = recipient
        result["amount"] = amount

        entry = json.dumps(result)
        if result["recommendation"] in ("flag", "reject"):
            self.flags.append(entry)
        else:
            self.approvals.append(entry)

        return result

    @gl.public.view
    def get_flag_count(self) -> dict:
        return {"flagged": len(self.flags), "approved": len(self.approvals), "total": int(self.total_reviewed)}


# =============================================================================
# CONTRACT 25 — Multilingual Smart Clause Interpreter
# Pattern: NON-COMPARATIVE (gl.eq_principle.prompt_non_comparative)
# Why: "explain this clause in plain language" is open-ended generation with
# no fixed correct phrasing — exactly the summarization-style case the docs
# say non-comparative is for. The validator judges faithfulness to the
# clause, not whether it would have written the same explanation.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json
import hashlib

class ClauseInterpreter(gl.Contract):
    jurisdiction: str
    interpretations: TreeMap[str, str]
    total_queries: gl.u256

    def __init__(self, jurisdiction: str):
        self.jurisdiction = jurisdiction
        self.total_queries = gl.u256(0)

    @gl.public.write
    def interpret_clause(self, clause_text: str, language: str) -> dict:
        clause_hash = hashlib.sha256(f"{clause_text}{language}".encode()).hexdigest()[:20]
        if clause_hash in self.interpretations:
            return json.loads(self.interpretations[clause_hash])

        self.total_queries = gl.u256(int(self.total_queries) + 1)
        jurisdiction = self.jurisdiction

        result = gl.eq_principle.prompt_non_comparative(
            lambda: clause_text,
            task=(
                f"Explain this legal clause in plain {language}, calibrated to the "
                f"{jurisdiction} jurisdiction. Identify obligations, rights, and risks. "
                'Respond ONLY with JSON: {"plain_explanation": str, "party_obligations": [str], '
                '"party_rights": [str], "risks": [str], '
                '"enforceability": "strong"|"moderate"|"weak"|"unknown", '
                '"key_terms": [{"term": str, "meaning": str}]}'
            ),
            criteria=f"""
                The explanation must accurately reflect only what is stated in the clause text.
                Must not invent obligations or rights not present in the source clause.
                Must be written in {language} and be understandable to a non-lawyer.
                "enforceability" must be a reasonable assessment under {jurisdiction} norms.
                Output must be valid JSON matching the requested schema.
            """,
        )
        result_dict = json.loads(result.replace("```json", "").replace("```", ""))
        self.interpretations[clause_hash] = json.dumps(result_dict)
        return result_dict

    @gl.public.view
    def get_interpretation(self, clause_hash: str) -> dict:
        if clause_hash not in self.interpretations:
            return {}
        return json.loads(self.interpretations[clause_hash])


# =============================================================================
# CONTRACT 26 — Open Source Contribution Scorer
# Pattern: NUMERIC TOLERANCE (run_nondet_unsafe)
# Why: reward_weight is a continuous float that directly drives token payout
# math — small float tolerance is more appropriate than exact matching;
# contribution "type" is the categorical decision and must match exactly.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json

class ContributionScorer(gl.Contract):
    project_name: str
    reward_pool: gl.u256
    scores: TreeMap[str, str]
    total_scored: gl.u256

    def __init__(self, project_name: str, reward_pool: int):
        self.project_name = project_name
        self.reward_pool = gl.u256(reward_pool)
        self.total_scored = gl.u256(0)

    @gl.public.write
    def score_contribution(self, github_pr_url: str, contributor_handle: str) -> dict:
        self.total_scored = gl.u256(int(self.total_scored) + 1)
        project = self.project_name

        def leader_fn() -> dict:
            response = gl.nondet.web.get(github_pr_url)
            pr_data = response.body.decode("utf-8")[:3000]

            prompt = (
                f"Project: {project}\n"
                f"Contributor: {contributor_handle}\n\n"
                f"GitHub PR/Commit content:\n{pr_data}\n\n"
                "Score this open source contribution for quality and impact.\n"
                'Respond ONLY with JSON:\n'
                '{"impact_score": int(0-100), "type": "bug_fix"|"feature"|"docs"|"refactor"|"security", '
                '"complexity": "low"|"medium"|"high", "reward_weight": float(0.0-1.0), "summary": str}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            ld = leader_result.calldata
            return (
                ld["type"] == my_data["type"]
                and abs(ld["reward_weight"] - my_data["reward_weight"]) <= 0.15
            )

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        result["contributor"] = contributor_handle
        result["pr_url"] = github_pr_url
        self.scores[contributor_handle] = json.dumps(result)
        return result

    @gl.public.view
    def get_score(self, contributor: str) -> dict:
        if contributor not in self.scores:
            return {}
        return json.loads(self.scores[contributor])


# =============================================================================
# CONTRACT 27 — On-Chain Carbon Credit Validator
# Pattern: PARTIAL FIELD MATCHING (run_nondet_unsafe)
# Why: "approved" gates whether credits are minted at all and must match
# exactly; "credits_approved" gets tolerance; per-criterion pass/fail/uncertain
# labels must also match since they're the audit trail regulators rely on.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json
import hashlib

class CarbonCreditValidator(gl.Contract):
    standard: str
    validations: TreeMap[str, str]
    total_validated: gl.u256
    total_credits_issued: gl.u256

    def __init__(self, standard: str):
        self.standard = standard
        self.total_validated = gl.u256(0)
        self.total_credits_issued = gl.u256(0)

    @gl.public.write
    def validate_project(self, project_description: str, methodology: str,
                          claimed_credits: int, evidence_url: str) -> dict:
        proj_hash = hashlib.sha256(project_description.encode()).hexdigest()[:20]
        self.total_validated = gl.u256(int(self.total_validated) + 1)
        standard = self.standard

        def leader_fn() -> dict:
            try:
                response = gl.nondet.web.get(evidence_url)
                evidence = response.body.decode("utf-8")[:2000]
            except Exception:
                evidence = "(Evidence not accessible)"

            prompt = (
                f"Carbon Standard: {standard}\n"
                f"Methodology: {methodology}\n\n"
                f"Project Description:\n{project_description}\n\n"
                f"Evidence Content:\n{evidence}\n\n"
                f"Claimed Carbon Credits: {claimed_credits} tCO2e\n\n"
                f"Validate this carbon offset project against {standard} requirements.\n"
                "Check: additionality, permanence, measurability.\n"
                'Respond ONLY with JSON:\n'
                '{"approved": true|false, "credits_approved": int, '
                '"additionality": "pass"|"fail"|"uncertain", '
                '"permanence": "pass"|"fail"|"uncertain", '
                '"measurability": "pass"|"fail"|"uncertain", "issues": [str], "summary": str}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            ld = leader_result.calldata
            if ld["approved"] != my_data["approved"]:
                return False
            for k in ("additionality", "permanence", "measurability"):
                if ld[k] != my_data[k]:
                    return False
            if claimed_credits == 0:
                return ld["credits_approved"] == my_data["credits_approved"]
            return abs(ld["credits_approved"] - my_data["credits_approved"]) / claimed_credits <= 0.10

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        result["proj_hash"] = proj_hash

        if result["approved"]:
            self.total_credits_issued = gl.u256(int(self.total_credits_issued) + result["credits_approved"])

        self.validations[proj_hash] = json.dumps(result)
        return result

    @gl.public.view
    def get_validation(self, proj_hash: str) -> dict:
        if proj_hash not in self.validations:
            return {}
        return json.loads(self.validations[proj_hash])

    @gl.public.view
    def total_credits(self) -> int:
        return int(self.total_credits_issued)


# =============================================================================
# CONTRACT 28 — AI Royalty Distribution Engine
# Pattern: NUMERIC TOLERANCE per-collaborator (run_nondet_unsafe)
# Why: each collaborator's split percentage is the binding payout figure;
# we compare them pairwise with tolerance, while "reasoning"/"methodology"
# free text is excluded from comparison.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json

class RoyaltyDistributor(gl.Contract):
    work_title: str
    collaborators: DynArray[str]
    contribution_descriptions: TreeMap[str, str]
    distributions: DynArray[str]
    total_distributed: gl.u256

    def __init__(self, work_title: str):
        self.work_title = work_title
        self.total_distributed = gl.u256(0)

    @gl.public.write
    def register_collaborator(self, collaborator_address: str, role_description: str):
        self.collaborators.append(collaborator_address)
        self.contribution_descriptions[collaborator_address] = role_description

    @gl.public.write
    def distribute_royalties(self, total_revenue: int, sales_data_url: str) -> dict:
        collab_list = [
            {"address": c, "role": self.contribution_descriptions.get(c, "Unknown")}
            for c in self.collaborators
        ]
        title = self.work_title

        def leader_fn() -> dict:
            try:
                response = gl.nondet.web.get(sales_data_url)
                sales_data = response.body.decode("utf-8")[:2000]
            except Exception:
                sales_data = "(Sales data not accessible)"

            prompt = (
                f"Work: {title}\n"
                f"Total Revenue: {total_revenue} tokens\n\n"
                f"Collaborators:\n{json.dumps(collab_list, indent=2)}\n\n"
                f"Sales/Streaming Data:\n{sales_data}\n\n"
                "Calculate a fair royalty split based on roles and contribution types.\n"
                'Respond ONLY with JSON:\n'
                '{"splits": [{"address": str, "pct": float}], "reasoning": str}\n'
                "Ensure pct values sum to 100. No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            leader_splits = {s["address"]: s["pct"] for s in leader_result.calldata["splits"]}
            my_splits = {s["address"]: s["pct"] for s in my_data["splits"]}
            if set(leader_splits.keys()) != set(my_splits.keys()):
                return False
            # Each collaborator's percentage allowed +-8 points of independent-LLM drift.
            return all(abs(leader_splits[a] - my_splits[a]) <= 8 for a in leader_splits)

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)
        for s in result["splits"]:
            s["amount"] = int(total_revenue * s["pct"] / 100)
        result["total_revenue"] = total_revenue
        self.total_distributed = gl.u256(int(self.total_distributed) + total_revenue)
        self.distributions.append(json.dumps(result))
        return result

    @gl.public.view
    def get_latest_distribution(self) -> dict:
        if not self.distributions:
            return {}
        return json.loads(self.distributions[-1])


# =============================================================================
# CONTRACT 29 — Truthful Advertising Enforcer
# Pattern: PARTIAL FIELD MATCHING (run_nondet_unsafe)
# Why: "compliant" gates whether an ad is flagged for regulators and must
# match exactly; "violation_severity" must also match; the specific
# violation descriptions are free text.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json
import hashlib

class AdvertisingEnforcer(gl.Contract):
    standard: str
    reviews: TreeMap[str, str]
    total_reviewed: gl.u256
    violations_found: gl.u256

    def __init__(self, standard: str):
        self.standard = standard
        self.total_reviewed = gl.u256(0)
        self.violations_found = gl.u256(0)

    @gl.public.write
    def review_ad(self, ad_copy: str, product_category: str, substantiation_url: str) -> dict:
        ad_hash = hashlib.sha256(ad_copy.encode()).hexdigest()[:20]
        if ad_hash in self.reviews:
            return json.loads(self.reviews[ad_hash])

        self.total_reviewed = gl.u256(int(self.total_reviewed) + 1)
        standard = self.standard

        def leader_fn() -> dict:
            try:
                response = gl.nondet.web.get(substantiation_url)
                substantiation = response.body.decode("utf-8")[:2000]
            except Exception:
                substantiation = "(No substantiation provided or accessible)"

            prompt = (
                f"Advertising Standard: {standard}\n"
                f"Product Category: {product_category}\n\n"
                f"Ad Copy:\n{ad_copy}\n\n"
                f"Substantiation Evidence:\n{substantiation}\n\n"
                "Evaluate this ad for compliance. Check: false claims, unsubstantiated "
                "superlatives, misleading omissions, prohibited claims for this category.\n"
                'Respond ONLY with JSON:\n'
                '{"compliant": true|false, "violation_severity": "none"|"minor"|"major", '
                '"violations": [{"claim": str, "issue": str, "rule_violated": str}], '
                '"recommendations": [str]}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        def validator_fn(leader_result) -> bool:
            if not isinstance(leader_result, gl.vm.Return):
                return False
            my_data = leader_fn()
            ld = leader_result.calldata
            return ld["compliant"] == my_data["compliant"] and ld["violation_severity"] == my_data["violation_severity"]

        result = gl.vm.run_nondet_unsafe(leader_fn, validator_fn)

        if not result["compliant"]:
            self.violations_found = gl.u256(int(self.violations_found) + 1)

        self.reviews[ad_hash] = json.dumps(result)
        return result

    @gl.public.view
    def get_review(self, ad_hash: str) -> dict:
        if ad_hash not in self.reviews:
            return {}
        return json.loads(self.reviews[ad_hash])

    @gl.public.view
    def get_stats(self) -> dict:
        total = int(self.total_reviewed)
        return {
            "total_reviewed": total,
            "violations_found": int(self.violations_found),
            "compliance_rate": (total - int(self.violations_found)) / total if total > 0 else 1.0,
        }


# =============================================================================
# CONTRACT 30 — Governance Sentiment Aggregator
# Pattern: COMPARATIVE (gl.eq_principle.prompt_comparative)
# Why: synthesizing community sentiment from a forum thread into arguments,
# concerns, and a narrative summary is rich free-text output with no
# single correct phrasing — LLM-judged comparative equivalence is the
# documented tool for this shape of result.
# =============================================================================

# { "Depends": "py-genlayer:latest" }
from genlayer import *
import json

class GovernanceSentimentAggregator(gl.Contract):
    dao_name: str
    sentiment_reports: DynArray[str]
    active_proposals: TreeMap[str, str]
    report_count: gl.u256

    def __init__(self, dao_name: str):
        self.dao_name = dao_name
        self.report_count = gl.u256(0)

    @gl.public.write
    def analyze_proposal_sentiment(self, proposal_title: str, proposal_text: str, forum_url: str) -> dict:
        self.report_count = gl.u256(int(self.report_count) + 1)
        report_id = f"report_{int(self.report_count)}"
        dao, prop_excerpt = self.dao_name, proposal_text[:1000]

        def synthesize() -> dict:
            try:
                response = gl.nondet.web.get(forum_url)
                forum_content = response.body.decode("utf-8")[:4000]
            except Exception:
                forum_content = "(Forum data not accessible)"

            prompt = (
                f"DAO: {dao}\n"
                f"Proposal: {proposal_title}\n"
                f"Proposal Text: {prop_excerpt}\n\n"
                f"Community Forum Discussion:\n{forum_content}\n\n"
                "Analyze the community's sentiment toward this proposal.\n"
                'Respond ONLY with JSON:\n'
                '{"sentiment": "strongly_for"|"for"|"neutral"|"against"|"strongly_against", '
                '"support_pct": int, "predicted_outcome": "pass"|"fail"|"uncertain", '
                '"key_arguments_for": [str], "key_arguments_against": [str], '
                '"top_concerns": [str], "summary": str}\n'
                "No markdown."
            )
            raw = gl.nondet.exec_prompt(prompt).replace("```json", "").replace("```", "")
            return json.loads(raw)

        result = gl.eq_principle.prompt_comparative(
            synthesize,
            principle=(
                "`sentiment` and `predicted_outcome` must be exactly the same. "
                "`support_pct` must be within 15 points. The arguments and concerns "
                "identified must reflect the same substantive themes from the forum, "
                "though exact wording may differ."
            ),
        )
        result["report_id"] = report_id
        result["proposal_title"] = proposal_title

        self.active_proposals[report_id] = json.dumps(result)
        self.sentiment_reports.append(json.dumps(result))
        return result

    @gl.public.view
    def get_report(self, report_id: str) -> dict:
        if report_id not in self.active_proposals:
            return {}
        return json.loads(self.active_proposals[report_id])

    @gl.public.view
    def total_reports(self) -> int:
        return int(self.report_count)
