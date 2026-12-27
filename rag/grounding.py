from langsmith import traceable
import re


DEFAULT_DISTANCE_THRESHOLD = 1.2


@traceable(name="get_grounded_results")
def get_grounded_results(
    results,
    threshold: float = DEFAULT_DISTANCE_THRESHOLD,
):
    """Keep chunks that are semantically close OR contain the query's keywords.

    ``distance`` is the dense (semantic) distance. ``keyword_match`` is set by
    rag/retriever.py when the chunk contains enough of the query's content
    words, so exact names, dates and identifiers are not dropped just because
    their embedding is far away. Hybrid (RRF) scores are rank-based and are
    never compared with the distance threshold.
    """

    grounded_results = [
        (document, distance)
        for document, distance in results
        if distance <= threshold
        or document.metadata.get("keyword_match", False)
    ]

    return grounded_results


def is_grounded(
    results,
    threshold: float = DEFAULT_DISTANCE_THRESHOLD,
):

    return bool(
        get_grounded_results(
            results,
            threshold
        )
    )
# Deterministic evidence sufficiency checks; relevance grounding remains separate.

_SUFFICIENCY_STOP_WORDS = set('a an and are as at be been being by for from how i in into is it of on or that the their them there these this those to was were what when where which who why with would your you did does do my me we our has have had based about influence influenced'.split())
_TERM_ALIASES = {
    'marriage': 'marry', 'married': 'marry', 'marry': 'marry',
    'labour': 'labor', 'labor': 'labor',
    'industrialisation': 'industrialization', 'industrialization': 'industrialization',
    'contraceptives': 'contraceptive', 'contraceptive': 'contraceptive',
}

def _normalize_requirement_terms(text: str) -> set[str]:
    terms = set()
    for token in re.findall(r'[a-z0-9]+', str(text or '').casefold()):
        if token in _SUFFICIENCY_STOP_WORDS or len(token) < 3:
            continue
        if len(token) > 5 and token.endswith('ies'):
            token = token[:-3] + 'y'
        elif len(token) > 5 and token.endswith('ing'):
            token = token[:-3]
        elif len(token) > 5 and token.endswith('ed'):
            token = token[:-2]
        elif len(token) > 4 and token.endswith('s'):
            token = token[:-1]
        token = _TERM_ALIASES.get(token, token)
        if token and token not in _SUFFICIENCY_STOP_WORDS:
            terms.add(token)
    return terms

@traceable(name='assess_evidence_sufficiency')
def assess_evidence_sufficiency(requirements, results, min_coverage: float = 0.5):
    '''Check lexical coverage for each planned information requirement.
    This is a deterministic heuristic, not a factual entailment judge.
    '''
    if not 0.0 < min_coverage <= 1.0:
        raise ValueError('min_coverage must be greater than 0 and at most 1.')
    valid_requirements = [str(item).strip() for item in (requirements or []) if isinstance(item, str) and item.strip()]
    if not valid_requirements:
        return {'sufficient': True, 'requirements': [], 'missing_requirements': []}
    evidence_terms = set()
    for document, _distance in (results or []):
        evidence_terms.update(_normalize_requirement_terms(getattr(document, 'page_content', '')))
    assessments = []
    missing = []
    for requirement in valid_requirements:
        terms = _normalize_requirement_terms(requirement)
        matched = sorted(terms & evidence_terms)
        coverage = (len(matched) / len(terms)) if terms else (1.0 if evidence_terms else 0.0)
        covered = coverage >= min_coverage
        assessments.append({'requirement': requirement, 'coverage': round(coverage, 3), 'matched_terms': matched, 'covered': covered})
        if not covered:
            missing.append(requirement)
    return {'sufficient': not missing, 'requirements': assessments, 'missing_requirements': missing}
