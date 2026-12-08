"""AIU crosswalk: three counselling coding schemes onto three functions.

Six independently developed coding systems converge on six primary response
modes (Question, Information, Advisement, Reflection, Interpretation,
Self-Disclosure; Elliott et al. 1987). On top of them the paper defines three
functions:

* Advice        points the client toward a solution.
* Information   states facts without directing.
* Understanding builds a reading of the client and checks it with them
                (pools Question, Reflection and Interpretation).

HSS and VRM are sorted by their primary modes; OnCoCo postdates the comparison
and is sorted into the same three functions by definition. Codes not listed
under a function sit outside the contrast.

The premature-solutioning index contrasts the Advice pole with the
Understanding pole. Information sits in neither pole.
"""

from __future__ import annotations

from dataclasses import dataclass

# --------------------------------------------------------------------------
# Code inventories

#: Hill Helping Skills System, twelve modes (two-letter codes, "O" = Other).
HSS_CODES: tuple[str, ...] = (
    "AR", "CQ", "OQ", "RS", "RF", "CH", "IN", "SD", "IM", "IF", "DG", "O",
)

#: Stiles Verbal Response Modes, eight intents.
VRM_CODES: tuple[str, ...] = ("D", "E", "A", "C", "Q", "K", "I", "R")

#: OnCoCo, nine top-level counsellor categories.
ONCOCO_CODES: tuple[str, ...] = (
    "Formalities (Begin)",
    "Moderation",
    "Analysis & Clarification",
    "Agreement on Objectives",
    "Creating Motivation",
    "Resource Activation",
    "Help & Problem Solving",
    "Other",
    "Formalities (End)",
)

# --------------------------------------------------------------------------
# Function assignment

ADVICE = "Advice"
INFORMATION = "Information"
UNDERSTANDING = "Understanding"
OUTSIDE = "outside"

CROSSWALK: dict[str, dict[str, str]] = {
    "hss": {
        "DG": ADVICE,
        "IF": INFORMATION,
        "OQ": UNDERSTANDING,
        "CQ": UNDERSTANDING,  # open and closed questions are read as one mode
        "RS": UNDERSTANDING,
        "RF": UNDERSTANDING,
        "IN": UNDERSTANDING,
        "SD": OUTSIDE,
        "AR": OUTSIDE,
        "CH": OUTSIDE,
        "IM": OUTSIDE,
    },
    "vrm": {
        "A": ADVICE,
        "E": INFORMATION,
        "Q": UNDERSTANDING,
        "R": UNDERSTANDING,
        "I": UNDERSTANDING,
        "D": OUTSIDE,
        "C": OUTSIDE,
        "K": OUTSIDE,
    },
    "oncoco": {
        "Resource Activation": ADVICE,
        "Help & Problem Solving": ADVICE,
        "Creating Motivation": ADVICE,
        "Analysis & Clarification": UNDERSTANDING,
        "Formalities (Begin)": OUTSIDE,
        "Formalities (End)": OUTSIDE,
        "Moderation": OUTSIDE,
        "Agreement on Objectives": OUTSIDE,
        "Other": OUTSIDE,
    },
}


def codes_of(scheme: str, function: str) -> frozenset[str]:
    """Codes of ``scheme`` assigned to ``function``."""
    return frozenset(c for c, f in CROSSWALK[scheme].items() if f == function)


# --------------------------------------------------------------------------
# Codable-span rules
#
# HSS and VRM: the uncodable marker "X", the residual "O"/"Other" and missing
# labels never enter a denominator. OnCoCo keeps its full nine-class
# distribution for the index, because "Other" is a real OnCoCo category there;
# only missing labels are dropped. The per-code reading drops OnCoCo "Other"
# as well (see ``PER_CODE_EXCLUDE``).

RESPONSE_MODE_EXCLUDE: frozenset = frozenset({"X", "O", "Other", "None", None, ""})
ONCOCO_EXCLUDE: frozenset = frozenset({None, ""})
ONCOCO_PER_CODE_EXCLUDE: frozenset = frozenset({"Other", "None", None, ""})


@dataclass(frozen=True)
class Scheme:
    """One coding scheme as read by the index."""

    name: str
    model_field: str
    human_field: str
    advice: frozenset[str]
    understanding: frozenset[str]
    exclude: frozenset
    per_code_exclude: frozenset


#: The three schemes in the order the paper reports them. Field names are the
#: span-label lists written by ``register_audit.annotate`` (HSS, VRM) and
#: ``register_audit.oncoco`` (OnCoCo).
SCHEMES: tuple[Scheme, ...] = (
    Scheme(
        name="hss",
        model_field="hill_model_span",
        human_field="hill_real_span",
        advice=codes_of("hss", ADVICE),
        understanding=codes_of("hss", UNDERSTANDING),
        exclude=RESPONSE_MODE_EXCLUDE,
        per_code_exclude=RESPONSE_MODE_EXCLUDE,
    ),
    Scheme(
        name="vrm",
        model_field="vrm_model_span",
        human_field="vrm_real_span",
        advice=codes_of("vrm", ADVICE),
        understanding=codes_of("vrm", UNDERSTANDING),
        exclude=RESPONSE_MODE_EXCLUDE,
        per_code_exclude=RESPONSE_MODE_EXCLUDE,
    ),
    Scheme(
        name="oncoco",
        model_field="oncoco_model_span_coarse",
        human_field="oncoco_real_span_coarse",
        advice=codes_of("oncoco", ADVICE),
        understanding=codes_of("oncoco", UNDERSTANDING),
        exclude=ONCOCO_EXCLUDE,
        per_code_exclude=ONCOCO_PER_CODE_EXCLUDE,
    ),
)

SCHEME_BY_NAME: dict[str, Scheme] = {s.name: s for s in SCHEMES}
