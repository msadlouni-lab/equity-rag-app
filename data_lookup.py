"""
data_lookup.py
Answers ranking questions ("lowest", "highest", "most improved"...) by sorting
and filtering the dataset itself.

The AI only fills in a LookupRequest (which place, which measure, which order).
Every school name and number in the answer comes directly from the data.
"""

import difflib
import re
import unicodedata
from typing import List, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

EQUITY_RISK_BELOW = 60

MEASURES = {
    "reading": ("Reading %", "Grade 6 reading"),
    "writing": ("Writing %", "Grade 6 writing"),
    "math": ("Math %", "Grade 6 math"),
    "grade3_reading": ("Grade 3 reading %", "Grade 3 reading"),
    "grade3_math": ("Grade 3 math %", "Grade 3 math"),
    "reading_change": ("Reading change (3 years)", "change in Grade 6 reading over three years"),
    "math_change": ("Math change (3 years)", "change in Grade 6 math over three years"),
    "reading_math_gap": ("Reading-math gap", "gap between Grade 6 reading and math"),
    "low_income": ("Low income %", "low-income rate"),
    "no_degree": ("No degree %", "share of parents without a degree"),
}


def _number(value):
    """Turn '85%' into 85.0, and codes such as 'N/R' or 'SP' into missing."""
    return pd.to_numeric(str(value).replace("%", "").strip(), errors="coerce")


def _load():
    raw = pd.read_csv("research_data_clean.csv")
    data = pd.DataFrame({
        "School": raw["School Name"],
        "Board": raw["Board Name"],
        "Language": raw["School Language"].str.lower(),
        "City": raw["City"].fillna("").str.strip().str.title(),
        "Municipality": raw["Municipality"].fillna("").str.strip().str.title(),
        "reading": raw["Grade6Reading"],
        "writing": raw["Grade6Writing_pct"].map(_number),
        "math": raw["Grade6Math_pct"].map(_number),
        "grade3_reading": raw["Grade3Reading_pct"].map(_number),
        "grade3_math": raw["Grade3Math_pct"].map(_number),
        "reading_change": raw["Grade6Reading_3yr_change"].map(_number),
        "math_change": raw["Grade6Math_3yr_change"].map(_number),
        "low_income": raw["LowIncome_pct"],
        "no_degree": raw["NoDegree_pct"],
    })
    data["reading_math_gap"] = data["reading"] - data["math"]
    return data


df = _load()
BOARDS = sorted(df["Board"].unique())
# Catholic boards: CDSB, CSB and CSDC (French Catholic), or "Catholic" in the name
IS_CATHOLIC = df["Board"].str.contains(r"CDSB|CSB|CSDC|cathol", case=False, regex=True)


class LookupRequest(BaseModel):
    """What a question about the Ontario school dataset is asking for."""

    kind: Literal["ranking", "other"] = Field(description=(
        "'ranking' if the question asks for a list, count, average, comparison or order of schools, "
        "boards or municipalities by a measure (for example lowest, highest, low, struggling, at risk, "
        "most improved, largest gap). 'other' for everything else: a question about one named school, "
        "what the research found, reasons, outliers, policy, or a measure that is not in the list."
    ))
    level: Literal["school", "board", "municipality"] = Field(
        "school", description="What is listed: schools (default), boards, or municipalities (cities and towns)."
    )
    measure: Literal[tuple(MEASURES)] = Field("reading", description=(
        "Measure to sort by. Use 'reading' for achievement, scores or equity risk in general. "
        "'reading_change' for improved or declined. 'reading_math_gap' for the reading-math gap."
    ))
    order: Literal["lowest_first", "highest_first"] = Field("lowest_first", description=(
        "lowest_first for lowest, worst, low, weakest, at risk or declined most. "
        "highest_first for highest, best, most, largest or improved most."
    ))
    equity_risk_only: bool = Field(False, description="True only if the question mentions equity risk or schools at risk.")
    high_low_income_only: bool = Field(False, description=(
        "True only if the question also asks for high low-income or high-poverty places "
        "together with another measure, for example high low-income and low achievement."
    ))
    places: List[str] = Field(default_factory=list, description=(
        "Cities, towns or regions named in the question, spelled correctly, for example ['Toronto']. "
        "Empty for all of Ontario."
    ))
    boards: List[str] = Field(default_factory=list, description=(
        "Only school boards named in the question by their own name or initials, for example 'Peel DSB' or 'TDSB'. "
        "Leave empty for 'Catholic schools' or 'public schools': use school_type instead."
    ))
    school_type: Literal["any", "catholic", "public"] = Field(
        "any", description="'catholic' or 'public' only if the question asks for Catholic or public schools or boards."
    )
    language: Literal["any", "french", "english"] = Field("any", description=(
        "'french' or 'english' only if the question asks for French-language or English-language schools. "
        "The language the question is written in does not matter."
    ))
    limit: Optional[int] = Field(None, description="How many results the question asks for, if it gives a number.")


LOOKUP_INSTRUCTIONS = (
    "Read the user's question about Ontario schools and fill in the request. Do not answer the question.\n"
    "Always copy every place in the question into 'places', even if it is not in Ontario.\n"
    "Examples:\n"
    "- 'Best math in Barrie' -> level school, measure math, highest_first, places ['Barrie']\n"
    "- 'Lowest reading in Halton DSB' -> level school, measure reading, lowest_first, boards ['Halton DSB']\n"
    "- 'Schools that declined the most in Guelph' -> level school, measure reading_change, lowest_first, places ['Guelph']\n"
    "- 'Which boards have the best math?' -> level board, measure math, highest_first\n"
    "- 'Weak schools in Paris, France' -> level school, measure reading, lowest_first, places ['Paris, France']\n"
    "- 'Catholic schools in Windsor with low scores' -> level school, school_type catholic, places ['Windsor'], boards []\n"
    "- 'Which towns are poor and have low scores?' -> level municipality, measure reading, lowest_first, high_low_income_only\n"
    "- 'Tell me about Maple Grove Public School' -> other\n"
    "Copy board names exactly from this list. DSB is a public board and CDSB a Catholic one. "
    "'Ottawa CSB' is the Ottawa Catholic School Board: "
    + "; ".join(BOARDS)
)


def _plain(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"\bsaint\b", "st", text)
    text = text.replace("catholic district school board", "cdsb").replace("district school board", "dsb")
    text = re.sub(r"^(the )?(city|town|township|municipality|county|region) of ", "", text)
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


ALL_ONTARIO = {"ontario", "province", "province of ontario", ""}
PLACE_NAMES = set(df["Municipality"].map(_plain)) | set(df["City"].map(_plain))


def _board_rows(name):
    wanted, boards = _plain(name), df["Board"].map(_plain)
    exact = boards == wanted
    return exact if exact.any() else boards.str.startswith(wanted + " ")


def _is_place(name):
    wanted = _plain(name)
    return wanted in ALL_ONTARIO or wanted in PLACE_NAMES


def _fix_spelling(name):
    """Correct a small spelling slip in a place name, for example 'Otawa'."""
    if _is_place(name) or _place_rows(name).any():
        return name
    # Strict on purpose: 'Sudbury' must not become 'Sunbury'
    close = difflib.get_close_matches(_plain(name), sorted(PLACE_NAMES), n=1, cutoff=0.88)
    return close[0].title() if close else name


def _place_rows(name):
    """Rows for a municipality, else a city or community, else a board area."""
    wanted = _plain(name)
    if wanted in ALL_ONTARIO:
        return pd.Series(True, index=df.index)
    if _is_place(name):
        rows = df["Municipality"].map(_plain) == wanted
        return rows if rows.any() else df["City"].map(_plain) == wanted
    area = re.sub(r" (region|county|area)$", "", wanted)
    return df["Board"].map(_plain).str.startswith(area + " ")


def _table(rows, columns):
    """Markdown table; whole numbers are shown without decimals."""
    def cell(value):
        if pd.isna(value):
            return "–"
        if isinstance(value, float):
            return f"{value:.0f}" if value == round(value) else f"{value:.1f}"
        return str(value).replace("|", "/")
    lines = ["| # | " + " | ".join(columns) + " |", "|" + "---|" * (len(columns) + 1)]
    for position, row in enumerate(rows[columns].itertuples(index=False), start=1):
        lines.append(f"| {position} | " + " | ".join(cell(v) for v in row) + " |")
    return "\n".join(lines)


def _check_request(request, question):
    """Correct common misreadings by comparing the request with the question itself."""
    asked, words = question.lower(), set(_plain(question).split())
    fixes = {}
    # A board must really be named: by its first word, or by initials such as TDSB
    initials = any(re.fullmatch(r"[a-z]{1,5}(dsb|csb)", word) for word in words)
    fixes["boards"] = [b for b in request.boards if initials or _plain(b).split()[0] in words]
    # List boards only if the question asks for boards, not for the schools of one board
    if request.level == "board" and len(fixes["boards"]) < 2:
        if not re.search(r"\bboards\b|\b(which|what) (school )?board\b|\bconseils\b|average|mean\b", asked):
            fixes["level"] = "school"
    if "catholic" in words:
        fixes["school_type"] = "catholic"
    # "Highest poverty" alone is a ranking by income, not by reading
    if request.measure == "low_income" and not re.search(r"read|achiev|score|result|perform", asked):
        fixes["high_low_income_only"] = False
    if request.measure.endswith("_change"):
        if re.search(r"drop|declin|fell|fall|worse|decreas|lost|down", asked):
            fixes["order"] = "lowest_first"
        elif re.search(r"improv|gain|increas|grew|risen|rose|up\b", asked):
            fixes["order"] = "highest_first"
    return request.model_copy(update=fixes)


def answer_ranking(request, question):
    """Return a Markdown answer for a ranking request, or None if it is not one."""
    if request.kind != "ranking":
        return None
    request = _check_request(request, question)

    # 1. Keep only the places and boards asked for
    unknown, names, kept, area_names, respelled = [], [], [], [], []
    for wanted, find in ((request.places, _place_rows), (request.boards, _board_rows)):
        keep = pd.Series(False, index=df.index)
        for written in wanted:
            name = _fix_spelling(written) if find is _place_rows else written
            if name != written:
                respelled.append(f"I read '{written}' as {name}")
            rows = find(name)
            if rows.any():
                if find is _place_rows and not _is_place(name):
                    area_names.append(name)
                keep |= rows
                names.append(name)
            else:
                unknown.append(name)
        if keep.any():
            kept.append(keep)
    if unknown and not kept:
        return (
            f"I could not find {' or '.join(unknown)} in my dataset. Please check the spelling. "
            "Some places, such as Greater Sudbury, are not in the study data because their names "
            "could not be matched to the census data."
        )
    rows = df
    if kept:
        # A board and a place together mean that board's schools in that place
        both = kept[0] & kept[-1]
        rows = df[both if both.any() else kept[0] | kept[-1]]
    where = " and ".join(dict.fromkeys(names)) if names else "Ontario"

    kinds = []
    if request.language != "any":
        rows = rows[rows["Language"] == request.language]
        kinds.append(f"{request.language.title()}-language")
    if request.school_type != "any":
        rows = rows[IS_CATHOLIC[rows.index] == (request.school_type == "catholic")]
        kinds.append("Catholic" if request.school_type == "catholic" else "public")

    # 2. Group by board or municipality if asked (simple average of their schools)
    measure, lowest = request.measure, request.order == "lowest_first"
    if request.high_low_income_only and measure == "low_income":
        # "High low-income and low achievement": filter on income, sort by reading
        measure, lowest = "reading", True
    label = MEASURES[measure][1]
    if request.equity_risk_only:
        rows = rows[rows["reading"] < EQUITY_RISK_BELOW]
    if request.level == "school":
        what = "school"
    else:
        what = request.level
        group = "Board" if what == "board" else "Municipality"
        numbers = rows.groupby(group)[list(MEASURES)].mean()
        numbers["Schools"] = rows.groupby(group).size()
        rows = numbers.reset_index()
    notes = list(respelled)
    if request.equity_risk_only:
        notes.append(f"equity risk means Grade 6 reading below {EQUITY_RISK_BELOW}%")
    if request.high_low_income_only:
        middle = df["low_income"].median()
        rows = rows[rows["low_income"] > middle]
        notes.append(f"only {_plural(what)} with a low-income rate above the Ontario median ({middle:.0f}%)")

    # 3. Sort
    rows = rows.dropna(subset=[measure])
    if rows.empty:
        return f"No {_plural(what)} in {where} match this question in my dataset."
    first = "School" if what == "school" else ("Board" if what == "board" else "Municipality")
    rows = rows.sort_values([measure, first], ascending=[lowest, True], kind="stable")
    total, limit = len(rows), max(1, min(request.limit or 10, 25))
    shown = rows.head(limit)

    # 4. Write the answer
    measures = list(dict.fromkeys([measure, "reading", "low_income"]))
    if measure == "reading_math_gap":
        measures = ["reading_math_gap", "reading", "math"]
    shown = shown.rename(columns={m: MEASURES[m][0] for m in measures})
    columns = ["School", "Board", "City"] if what == "school" else [first, "Schools"]
    columns += [MEASURES[m][0] for m in measures]
    kinds_note = f"only {' '.join(kinds)} schools are counted" if kinds else ""
    kinds = "".join(kind + " " for kind in kinds) if what == "school" else ""
    found = f"{total:,} {kinds}{_plural(what) if total != 1 else what}"
    if request.equity_risk_only and what == "school":
        found += f" with Grade 6 reading below {EQUITY_RISK_BELOW}%"
    title = f"📊 **{where}: {found}, sorted by {label} ({'lowest' if lowest else 'highest'} first)**"
    if total > len(shown):
        title += f"\n\nShowing the first {len(shown)}."
    if what != "school":
        notes.append("each figure is the average of the schools listed in the Schools column")
        if kinds_note:
            notes.append(kinds_note)
    if area_names:
        notes.append(f"for {' and '.join(area_names)}, these are the schools of the boards with that name")
    if unknown:
        notes.append(f"I could not find {' or '.join(unknown)} in my dataset")
    notes.append("only schools with a Grade 6 reading result are included")
    notes = "; ".join(notes)
    return f"{title}\n\n{_table(shown, columns)}\n\n*Sorted directly from the dataset. {notes[0].upper() + notes[1:]}.*"


def _plural(what):
    return "municipalities" if what == "municipality" else what + "s"
