"""Classification and field extraction for the supported ID documents.

Supported: Aadhaar, Emirates ID, passports (UAE, Saudi Arabia, USA, India) and driving
licences (UAE, Saudi Arabia, USA, India). Input is the plain text lines read by the OCR model.
Passport fields come from the machine-readable zone (with check-digit validation) when present.
"""

from __future__ import annotations

import re
from datetime import date

TYPE_LABELS = {
    "aadhaar": "Aadhaar card",
    "emirates_id": "Emirates ID",
    "passport": "Passport",
    "driving_license": "Driving licence",
}
COUNTRY_NAMES = {"ARE": "UAE", "SAU": "Saudi Arabia", "USA": "United States", "IND": "India"}

DATE_PATTERN = r"(\d{1,2}\s*[/.\-]\s*\d{1,2}\s*[/.\-]\s*\d{2,4}|\d{4}\s*[/.\-]\s*\d{1,2}\s*[/.\-]\s*\d{1,2}|\d{1,2}\s+(?i:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Za-z]{0,6}\.?\s+\d{2,4})"
DATE_RE = re.compile(DATE_PATTERN)
AADHAAR_RE = re.compile(r"(?<!\d)(\d{4})[\s-]?(\d{4})[\s-]?(\d{4})(?!\d)")
EID_RE = re.compile(r"(?<!\d)784\s*[-]?\s*(\d{4})\s*[-]?\s*(\d{7})\s*[-]?\s*(\d)(?!\d)")
MRZ_RE = re.compile(r"[A-Z0-9<]{30,50}")
NEXT_LABEL_RE = re.compile(r"^\W*(?:DATE|NAISSANCE|LIEU|LUGAR|FECHA|ISSUE|EXPIRY|EXP|PLACE|NATIONALITY|NAME|SEX|GENDER|CLASS|DOB|ISS|ADDRESS|LICEN[CS]E|PASSPORT|TYPE|COUNTRY|SURNAME|GIVEN|AUTHORITY|HGT|WGT|EYES|HAIR)\b", re.I)


def _clean(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip(" :-|\t")


def _norm_date(value: str | None) -> str | None:
    if not value:
        return None
    parts = re.findall(r"\d+", value)
    if len(parts) == 3 and (int(parts[0]) == 0 or int(parts[1]) == 0) and len(parts[0]) < 4:
        return None  # placeholder such as 00/00/0000
    value = re.sub(r"\s*([/.\-])\s*", r"\1", value.strip())
    return re.sub(r"\s+", " ", value)


# ----------------------------------------------------------------------------- labelled values

LABEL_WORDS = (
    r"naissance|nacimiento|lieu|lugar|fecha|date|d[ée]livrance|expedici[óo]n|expiration|caducidad|apellidos|nombres|"
    r"pr[ée]noms|nom|nacionalidad|nationalit[ée]|sexe|sexo|sex|autorit[ée]|autoridad|tipo|type|code|c[óo]digo|of|de|du|la|el|del|"
    r"birth|issue|expiry|place|authority|surname|given|names?|nationality|passport|no|n[úu]mero"
)
LABEL_TAIL_RE = re.compile(r"^(?:\s*[/|:.\-]*\s*(?:%s)\b)+[\s/|:.\-]*" % LABEL_WORDS, re.I)


def labelled(lines: list[str], labels: tuple[str, ...], value_re: str | None = None, stop: re.Pattern[str] | None = None) -> str | None:
    """Find a value after a label on the same line, else on the next line(s)."""
    label_re = re.compile(r"(?:%s)" % "|".join(labels), re.I)
    for index, line in enumerate(lines):
        match = label_re.search(line)
        if not match:
            continue
        rest = _clean(LABEL_TAIL_RE.sub("", line[match.end():]))
        candidates = [rest] if rest else []
        candidates += [_clean(item) for item in lines[index + 1:index + 3]]
        for position, candidate in enumerate(candidates):
            is_next_line = position > 0 or not rest
            if not candidate:
                continue
            if is_next_line and NEXT_LABEL_RE.match(candidate):
                break  # the next label starts here, so this label has no value
            if value_re:
                found = re.search(value_re, candidate, re.I)
                if found:
                    return _clean(found.group(1) if found.groups() else found.group(0))
            else:
                return candidate
    return None


# ----------------------------------------------------------------------------- MRZ

_WEIGHTS = (7, 3, 1)


def _mrz_check(field: str, digit: str) -> bool:
    total = 0
    for position, char in enumerate(field):
        value = int(char) if char.isdigit() else (0 if char == "<" else ord(char) - 55)
        total += value * _WEIGHTS[position % 3]
    return digit.isdigit() and total % 10 == int(digit)


def _mrz_date(value: str, future: bool) -> str | None:
    if not re.fullmatch(r"\d{6}", value):
        return None
    yy, mm, dd = int(value[:2]), value[2:4], value[4:6]
    if not (1 <= int(mm) <= 12 and 1 <= int(dd) <= 31):
        return None  # an OCR misread digit; the labelled date on the card is used instead
    this_year = date.today().year % 100
    century = 2000 if (yy <= this_year + (10 if future else 0)) else 1900
    return f"{dd}/{mm}/{century + yy}"


def _fix_mrz_line(line: str, numeric: tuple[slice, ...] = ()) -> str:
    line = re.sub(r"\s+", "", line.upper()).replace("«", "<").replace("‹", "<")
    chars = list(line)
    for part in numeric:  # OCR often confuses O/0, I/1, S/5, B/8 in digit-only fields
        for i in range(*part.indices(len(chars))):
            chars[i] = {"O": "0", "Q": "0", "I": "1", "L": "1", "S": "5", "B": "8", "Z": "2"}.get(chars[i], chars[i])
    return "".join(chars)


def parse_passport_mrz(lines: list[str]) -> dict[str, str] | None:
    """Parse a TD3 (2 x 44) machine-readable zone."""
    cands = [re.sub(r"\s+", "", line.upper()) for line in lines]
    cands = [c for c in cands if len(c) >= 36 and c.count("<") >= 3 and MRZ_RE.fullmatch(c.replace("«", "<"))]
    first = next((c for c in cands if c.startswith("P") and "<" in c[:6]), None)
    if not first:
        return None
    second = next((c for c in cands[cands.index(first) + 1:] if c != first), None)
    first = first.ljust(44, "<")[:44]
    names = first[5:]
    surname, _, given = names.partition("<<")
    out = {
        "Issuing country": first[2:5].replace("<", ""),
        "Surname": _clean(surname.replace("<", " ")),
        "Given names": _clean(given.replace("<", " ")),
    }
    if second:
        second = _fix_mrz_line(second.ljust(44, "<")[:44], (slice(13, 19), slice(21, 27)))
        number, nationality = second[:9].replace("<", ""), second[10:13].replace("<", "")
        out.update({
            "Passport number": number,
            "Nationality": nationality,
            "Date of birth": _mrz_date(second[13:19], False) or "",
            "Sex": {"M": "Male", "F": "Female"}.get(second[20], ""),
            "Date of expiry": _mrz_date(second[21:27], True) or "",
        })
        checks = {
            "number": _mrz_check(second[:9], second[9]),
            "dob": _mrz_check(second[13:19], second[19]),
            "expiry": _mrz_check(second[21:27], second[27]),
        }
        out["_checks_ok"] = "yes" if all(checks.values()) else "no"
    return {k: v for k, v in out.items() if v}


# ----------------------------------------------------------------------------- classification

def classify(lines: list[str]) -> tuple[str, str | None]:
    """Return (document_type, country_code or None)."""
    text = "\n".join(lines)
    upper = text.upper()
    mrz = parse_passport_mrz(lines)
    if mrz:
        return "passport", mrz.get("Issuing country")
    if re.search(r"\bPASSPORT\b|REPUBLIC OF INDIA|PASSEPORT", upper) and not re.search(r"DRIVING|DRIVER", upper):
        return "passport", _country(upper)
    is_licence = re.search(r"DRIVING\s+LICEN[CS]E|DRIVER'?S?\s+LICEN[CS]E|رخصة", upper + text)
    # "هوية" alone also appears on Saudi licences ("ID number"), so it only counts for a card that is not a licence
    if EID_RE.search(text) or re.search(r"RESIDENT IDENTITY|IDENTITY CARD.*EMIRATES|EMIRATES ID", upper) or (
        not is_licence and re.search(r"هوية", text) and _country(upper) in (None, "ARE")
    ):
        return "emirates_id", "ARE"
    if re.search(r"DRIVING\s+LICEN[CS]E|DRIVER'?S?\s+LICEN[CS]E|رخصة قيادة|رخصة", upper + text) or re.search(
        r"\b(?:DL|DLN|LIC)\b\s*(?:NO|#)?\b", upper
    ) and re.search(r"\b(?:EXP|DOB|CLASS)\b", upper):
        return "driving_license", _country(upper)
    if AADHAAR_RE.search(text) and re.search(r"AADHAAR|AADHAR|आधार|GOVERNMENT OF INDIA|भारत सरकार|\bDOB\b|VID", upper + text):
        return "aadhaar", "IND"
    if AADHAAR_RE.search(text):
        return "aadhaar", "IND"
    # ID-card style US licence without the words "driver licence" (e.g. "ID FOR VOTING PURPOSE")
    country = _country(upper)
    if re.search(r"\bDOB\b", upper) and re.search(r"\bEXP\b|\bISS\b", upper) and country == "USA":
        return "driving_license", "USA"
    # A US state card whose model output dropped the title: state name plus licence-style details.
    # (A passport never reaches here; those were matched above.)
    if country == "USA" and re.search(r"\b(?:%s)\b" % US_STATES, upper):
        hints = sum(bool(re.search(p, upper)) for p in (
            r"\bDOB\b|\bDATE OF BIRTH\b", r"\bEXP|\bISS\b", r"\bCLASS\b|\bEND\b|\bRESTR", r"\bSEX\b|\bHGT\b|\bEYES?\b|\bWGT\b",
            r"\bVETERAN\b|\bORGAN DONOR\b|\bREAL ID\b|\bLIC", r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", r"\b\d{2,6}\s+[A-Z]+\s+(?:ST|STREET|AVE|AVENUE|RD|ROAD|DR|DRIVE|LN|LANE|BLVD|WAY|CT)\b",
            r"\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b",
        ))
        if hints >= 2:
            return "driving_license", "USA"
    return "unknown", None


US_STATES = (
    "ALABAMA|ALASKA|ARIZONA|ARKANSAS|CALIFORNIA|COLORADO|CONNECTICUT|DELAWARE|FLORIDA|GEORGIA|HAWAII|IDAHO|ILLINOIS|"
    "INDIANA|IOWA|KANSAS|KENTUCKY|LOUISIANA|MAINE|MARYLAND|MASSACHUSETTS|MICHIGAN|MINNESOTA|MISSISSIPPI|MISSOURI|"
    "MONTANA|NEBRASKA|NEVADA|NEW HAMPSHIRE|NEW JERSEY|NEW MEXICO|NEW YORK|NORTH CAROLINA|NORTH DAKOTA|OHIO|OKLAHOMA|"
    "OREGON|PENNSYLVANIA|RHODE ISLAND|SOUTH CAROLINA|SOUTH DAKOTA|TENNESSEE|TEXAS|UTAH|VERMONT|VIRGINIA|WASHINGTON|"
    "WEST VIRGINIA|WISCONSIN|WYOMING"
)


def _country(upper: str) -> str | None:
    if re.search(r"UNITED ARAB EMIRATES|\bU\.?A\.?E\b|دولة الإمارات|الإمارات", upper):
        return "ARE"
    if re.search(r"SAUDI|KINGDOM OF SAUDI|المملكة العربية", upper):
        return "SAU"
    if re.search(r"UNITED STATES|\bUSA\b|\bU\.S\.A\b|\b(?:%s)\b" % US_STATES, upper):
        return "USA"
    if re.search(r"INDIA|भारत|UNION OF INDIA|\bIND\b", upper):
        return "IND"
    return None


# ----------------------------------------------------------------------------- consistency checks

def _date_key(value: str) -> tuple[int, int, int]:
    d, m, y = (int(x) for x in re.findall(r"\d+", value)[:3])
    return (y, m, d)


def _tidy(fields: list[dict[str, str]], doc_type: str, country: str | None, text: str) -> None:
    """Cross-check fields against each other and the card's own format rules."""
    by = {f["key"]: f for f in fields}
    pairs = {"passport": ("Date of issue", "Date of expiry"), "driving_license": ("Issue date", "Expiry date")}
    if doc_type in pairs:
        a, b = (by.get(k) for k in pairs[doc_type])
        try:
            if a and b and _date_key(a["value"]) > _date_key(b["value"]) and country != "USA":
                a["value"], b["value"] = b["value"], a["value"]  # issue can never be after expiry
        except (ValueError, IndexError):
            pass
    if doc_type == "passport" and "Date of issue" not in by and "Date of expiry" in by:
        taken = {by[k]["value"] for k in ("Date of birth", "Date of expiry") if k in by}
        spare = [d for d in _all_dates(text) if d not in taken]
        if spare:
            fields.append({"key": "Date of issue", "value": sorted(spare, key=_year)[-1]})
    if doc_type == "driving_license":
        # Card with no readable date labels: oldest = birth, newest = expiry, the one between = issue
        wanted = [k for k in ("Date of birth", "Issue date", "Expiry date") if k not in by]
        distinct = sorted({d for d in _all_dates(text)}, key=_year)
        if wanted and len(distinct) >= 3 and len(wanted) >= 2:
            roles = {"Date of birth": distinct[0], "Issue date": distinct[-2], "Expiry date": distinct[-1]}
            for key in wanted:
                fields.append({"key": key, "value": roles[key]})
    lic = by.get("Licence number")
    if lic and doc_type == "driving_license" and re.search(r"CALIFORNIA", text, re.I):
        # California numbers are one letter plus seven digits; OCR reads the letter I as the digit 1
        digits = re.sub(r"\W", "", lic["value"]).upper()
        if re.fullmatch(r"1\d{7}", digits):
            lic["value"] = "I" + digits[1:]


# ----------------------------------------------------------------------------- extraction

def _add(fields: list[dict[str, str]], key: str, value: str | None) -> None:
    value = _clean(value or "")
    if value:
        fields.append({"key": key, "value": value})


def _name_value(value: str | None) -> str | None:
    if not value:
        return None
    value = re.sub(r"[^A-Za-z\u0600-\u06FF\u0900-\u097F .'\-]", " ", value)
    value = _clean(value)
    return value if len(value) >= 3 else None


def _date_after(lines: list[str], labels: tuple[str, ...]) -> str | None:
    return _norm_date(labelled(lines, labels, DATE_PATTERN))


def _all_dates(text: str) -> list[str]:
    found = [_norm_date(m.group(0)) for m in DATE_RE.finditer(text)]
    return [d for d in found if d]


def _year(value: str) -> int:
    parts = re.findall(r"\d+", value)
    year = max(parts, key=len) if parts else "0"
    return int(year) + (2000 if len(year) == 2 else 0)


def _us_address(lines: list[str]) -> str | None:
    """Street line(s) starting with a house number, through the 'CITY, ST 12345' line."""
    for i, line in enumerate(lines):
        if re.match(r"^\s*(?:8\s+)?\d{2,6}\s+[A-Za-z]", line) and not re.search(r"\bDD\b|DOB|EXP|ISS", line):
            parts = [re.sub(r"^\s*8\s+(?=\d)", "", line).strip()]
            for nxt in lines[i + 1:i + 4]:
                parts.append(nxt.strip())
                if re.search(r"\b[A-Z]{2}\s+\d{5}", nxt):
                    return ", ".join(parts)
    return None


def extract(lines: list[str]) -> dict:
    doc_type, country = classify(lines)
    text = "\n".join(lines)
    fields: list[dict[str, str]] = []

    if doc_type == "aadhaar":
        number = next((m for m in (re.fullmatch(r"\D*(\d{4})\s(\d{4})\s(\d{4})\D*", line) for line in lines) if m), None)
        if not number:
            number = AADHAAR_RE.search(re.sub(r"VID\s*[:#-]?\s*(?:\d[\s-]?){16}", "", text, flags=re.I))
        if number:
            _add(fields, "Aadhaar number", " ".join(number.groups()))
        dob = _date_after(lines, (r"\bDOB\b", r"DATE OF BIRTH", r"जन्म\s*(?:तिथि|तारीख)", r"Year of Birth")) or _norm_date((DATE_RE.search(text) or [None])[0] if DATE_RE.search(text) else None)
        _add(fields, "Date of birth", dob)
        sex = re.search(r"\b(MALE|FEMALE|TRANSGENDER)\b", text, re.I)
        _add(fields, "Gender", sex.group(1).title() if sex else None)
        name = labelled(lines, (r"^\s*NAME\b",), None)
        if not name:  # Aadhaar prints the name as a standalone line above the DOB line
            for i, line in enumerate(lines):
                if re.search(r"\bDOB\b|जन्म|Date of Birth|Year of Birth", line, re.I) and i:
                    prev = next((p for p in reversed(lines[:i]) if re.search(r"[A-Za-z]{3}", p) and not re.search(r"GOVERNMENT|INDIA|AADHAAR|SAMPLE|भारत", p, re.I)), None)
                    name = prev
                    break
        _add(fields, "Name", _name_value(name))
        vid = re.search(r"VID\s*[:#-]?\s*((?:\d[\s-]?){15}\d)", text, re.I)
        _add(fields, "VID", re.sub(r"\D", "", vid.group(1)) if vid else None)

    elif doc_type == "emirates_id":
        eid = EID_RE.search(text)
        if eid:
            _add(fields, "ID number", f"784-{eid.group(1)}-{eid.group(2)}-{eid.group(3)}")
        _add(fields, "Name", _name_value(labelled(lines, (r"\bNAME\b",), r"([A-Za-z][A-Za-z .'\-]{2,})")))
        _add(fields, "Nationality", _name_value(labelled(lines, (r"NATIONALITY",), r"([A-Za-z][A-Za-z ]{2,})")))
        _add(fields, "Date of birth", _date_after(lines, (r"DATE OF BIRTH", r"\bDOB\b")))
        sex = labelled(lines, (r"\bSEX\b", r"\bGENDER\b"), r"\b(M|F|MALE|FEMALE)\b")
        _add(fields, "Sex", {"M": "Male", "F": "Female"}.get((sex or "").upper(), sex))
        _add(fields, "Issuing date", _date_after(lines, (r"ISSUING DATE", r"ISSUE DATE", r"DATE OF ISSUE")))
        _add(fields, "Expiry date", _date_after(lines, (r"EXPIRY DATE", r"DATE OF EXPIRY", r"VALID UNTIL")))

    elif doc_type == "passport":
        mrz = parse_passport_mrz(lines) or {}
        verified = mrz.pop("_checks_ok", None)
        _add(fields, "Country", COUNTRY_NAMES.get(mrz.get("Issuing country", country or ""), mrz.get("Issuing country") or COUNTRY_NAMES.get(country or "")))
        number = mrz.get("Passport number") or labelled(lines, (r"PASSPORT\s*(?:NO|NUMBER|N)\b\.?",), r"\b([A-Z]\d{7,8})\b")
        if not number:
            found = re.search(r"(?<![A-Z0-9])([A-Z]\d{7,8})(?![A-Z0-9])", text)
            if not found and country == "USA":  # US passport books use nine digits
                found = re.search(r"(?<![A-Z0-9/])(\d{9})(?![A-Z0-9])", text)
            number = found.group(1) if found else None
        _add(fields, "Passport number", number)
        _add(fields, "Surname", mrz.get("Surname") or _name_value(labelled(lines, (r"SURNAME",), r"([A-Za-z][A-Za-z .'\-]{1,})")))
        given = mrz.get("Given names") or _name_value(labelled(lines, (r"GIVEN\s+NAMES?", r"FIRST\s+NAME"), r"([A-Za-z][A-Za-z .'\-]{1,})"))
        _add(fields, "Given names", given)
        if not mrz.get("Surname") and not labelled(lines, (r"SURNAME",), r"([A-Za-z]{2,})"):
            _add(fields, "Name", _name_value(labelled(lines, (r"^\s*NAMES?\b",), r"([A-Za-z][A-Za-z .'\-]{3,})")))
        nat = mrz.get("Nationality")
        _add(fields, "Nationality", COUNTRY_NAMES.get(nat, nat) if nat else _name_value(labelled(lines, (r"NATIONALIT[YÉE]",), r"([A-Za-z][A-Za-z ]{3,})")))
        _add(fields, "Date of birth", mrz.get("Date of birth") or _date_after(lines, (r"DATE OF BIRTH", r"\bDOB\b")))
        sex = mrz.get("Sex") or labelled(lines, (r"\bSEX\b",), r"\b(M|F)\b")
        if not sex:  # the model often lists the value as a lone "M"/"F" line
            lone = next((line.strip() for line in lines if re.fullmatch(r"[MF]", line.strip())), None)
            sex = {"M": "Male", "F": "Female"}.get(lone or "")
        _add(fields, "Sex", {"M": "Male", "F": "Female"}.get(sex, sex) if sex else None)
        _add(fields, "Place of birth", _name_value(labelled(lines, (r"PLACE OF BIRTH",), r"([A-Za-z][A-Za-z ,.\-]{2,})")))
        _add(fields, "Place of issue", _name_value(labelled(lines, (r"PLACE OF ISSUE",), r"([A-Za-z][A-Za-z ,.\-]{2,})")))
        _add(fields, "Date of issue", _date_after(lines, (r"DATE OF ISSUE", r"ISSUE DATE")))
        expiry = mrz.get("Date of expiry") or _date_after(lines, (r"DATE OF EXPIRY", r"EXPIRY DATE"))
        _add(fields, "Date of expiry", expiry)
        if not mrz:  # labels and values are often listed separately; order the dates by year
            dates = sorted(set(_all_dates(text)), key=_year)
            have = {f["key"] for f in fields}
            if "Date of birth" not in have and dates:
                _add(fields, "Date of birth", dates[0])
            if "Date of issue" not in have and len(dates) >= 3:
                _add(fields, "Date of issue", dates[1])
            if not expiry and len(dates) >= 2:
                _add(fields, "Date of expiry", dates[-1])
        if verified:
            _add(fields, "MRZ check digits", "Valid" if verified == "yes" else "Do not match; verify against the document")

    elif doc_type == "driving_license":
        _add(fields, "Country", COUNTRY_NAMES.get(country or ""))
        lic = labelled(lines, (r"LICEN[CS]E\s*(?:NO|NUMBER|#)\b\.?", r"\bDLN\b", r"\bDL\b\s*(?:NO|#)?\.?", r"\bLIC\.?\s*NO\b", r"^\s*(?:\d[a-z]?\s+)?NO\b\.?"),
                       r"\b([A-Z]?\d[A-Z0-9 \-/]{4,19}\d)\b")
        if not lic:
            found = re.search(r"\b([A-Z]{2}[- ]?\d{2}[- ]?(?:19|20)\d{2}[- ]?\d{6,8})\b", text)  # Indian DL format
            lic = found.group(1) if found else None
        if not lic and country == "USA":  # unlabeled number such as "S99988801"
            found = next((l.strip() for l in lines if re.fullmatch(r"[A-Z]{1,2}\d{7,9}", l.strip())), None)
            lic = found
        if not lic and country == "SAU":
            found = re.search(r"(?<!\d)(\d{10})(?!\d)", text)
            lic = found.group(1) if found else None
        if lic and " " in lic.strip():
            first = lic.split()[0]
            if len(first) >= 7 and re.search(r"\d", first):  # "D08954796 9 END NONE" -> "D08954796"
                lic = first
        _add(fields, "Licence number", lic)
        if country == "SAU":
            id_no = labelled(lines, (r"\bID\s*NO\b\.?",), r"\b(\d{10})\b")
            _add(fields, "ID number", id_no)
        name = labelled(lines, (r"\bNAME\b",), r"([A-Za-z][A-Za-z .'\-]{2,})")
        ln, fn = labelled(lines, (r"^\s*LN\s*",), r"([A-Za-z][A-Za-z .'\-]+)"), labelled(lines, (r"^\s*FN\s*",), r"([A-Za-z][A-Za-z .'\-]+)")
        if ln or fn:
            name = f"{fn or ''} {ln or ''}"
        if not name:  # US licences number the fields: "1 SAMPLE" (last name) and "2 ANDREW JASON" (first name)
            last = next((m.group(1) for m in (re.match(r"^\s*1\s+([A-Z][A-Za-z .'\-]+)$", l) for l in lines) if m), None)
            first = next((m.group(1) for m in (re.match(r"^\s*2\s+([A-Z][A-Za-z .'\-]+)$", l) for l in lines) if m), None)
            if first or last:
                name = f"{first or ''} {last or ''}"
        if not name and country == "SAU":  # Latin-script name line on Saudi licences
            skip = re.compile(r"KINGDOM|MINISTRY|DRIVING|LICEN|VEHICLE|CATEGOR|SAUDI|ARABIA|DATE|EXPIRY|ISSUE|NATIONALITY", re.I)
            name = next((l for l in lines if re.fullmatch(r"[A-Z][A-Z .'\-]{4,}", l.strip()) and len(l.split()) >= 2 and not skip.search(l)), None)
        _add(fields, "Name", _name_value(name))
        _add(fields, "Nationality", _name_value(labelled(lines, (r"NATIONALITY", r"\bNAL\b"), r"([A-Za-z][A-Za-z ]{2,})")))
        _add(fields, "Date of birth", _date_after(lines, (r"DATE OF BIRTH", r"\bDOB\b", r"\bD\.O\.B\b")))
        issue = _date_after(lines, (r"ISSUE DATE", r"DATE OF (?:FIRST )?ISSUE", r"\bISS\b"))
        if not issue and re.search(r"\bISS\b|ISSUE", text, re.I):
            used = {_date_after(lines, (r"DATE OF BIRTH", r"\bDOB\b")), _date_after(lines, (r"EXPIRY DATE", r"DATE OF EXPIRY", r"\bEXP\b"))}
            spare = [d for d in _all_dates(text) if d not in used and re.sub(r"\D", "", d) != re.sub(r"\D", "", next(iter(used - {None}), ""))]
            issue = spare[-1] if spare else None
        _add(fields, "Issue date", issue)
        _add(fields, "Expiry date", _date_after(lines, (r"EXPIRY DATE", r"DATE OF EXPIRY", r"\bEXP\b", r"VALID(?:ITY)?(?:\s*\(NT\))?")))
        _add(fields, "Class", labelled(lines, (r"\bCLASS\b", r"\bCAT\b", r"VEHICLE CATEGOR(?:Y|IES)"), r"\b([A-Z0-9]{1,3}(?:\s*,\s*[A-Z0-9]{1,3})*)\b") if country != "SAU" else labelled(lines, (r"\bCAT\b",), r"([A-Za-z ]{3,})"))
        sex = labelled(lines, (r"\bSEX\b",), r"\b(M|F|MALE|FEMALE)\b")
        _add(fields, "Sex", {"M": "Male", "F": "Female"}.get((sex or "").upper(), sex))
        place = _name_value(labelled(lines, (r"PLACE OF ISSUE",), r"([A-Za-z][A-Za-z ]{2,})"))
        if place and re.search(r"LICENS|AUTHORITY|UNITED|EMIRATES|ARAH", place, re.I):
            place = None  # that was the next label or the card's title, not a place
        if not place and country == "ARE":  # the label is often missed; fall back to a bare emirate line
            emirate = re.search(r"^(Dubai|Abu Dhabi|Sharjah|Ajman|Fujairah|Ras Al Khaimah|Umm Al Quwain)\b", text, re.I | re.M)
            place = emirate.group(1) if emirate else None
        _add(fields, "Place of issue", place)
        _add(fields, "Address", _us_address(lines) if country == "USA" else labelled(lines, (r"\bADDRESS\b",), None))

    _tidy(fields, doc_type, country, text)
    label = TYPE_LABELS.get(doc_type, "Unknown document")
    if country and doc_type in {"passport", "driving_license"}:
        label = f"{COUNTRY_NAMES.get(country, country)} {label.lower()}"
    return {
        "document_type": doc_type,
        "document_types": [doc_type] if doc_type != "unknown" else [],
        "document_label": label,
        "type_scores": {doc_type: 1} if doc_type != "unknown" else {},
        "fields": fields,
    }


# ----------------------------------------------------------------------------- merging two readings

def extract_merged(*sources: list[str]) -> dict:
    """Extract from every reading on its own and from all of them together, then combine.

    The first source (Granite-Docling, cleaner text) wins on conflicts; later sources only fill gaps.
    """
    sources = [s for s in sources if s]
    combined = [line for s in sources for line in s]
    candidates = [extract(s) for s in sources] + [extract(combined)]
    # Document type: the one most readings agree on, ignoring "unknown"; the combined reading breaks ties.
    votes: dict[str, int] = {}
    for result in candidates:
        if result["document_type"] != "unknown":
            votes[result["document_type"]] = votes.get(result["document_type"], 0) + 1
    if not votes:
        return candidates[-1]
    best_type = max(votes, key=lambda t: (votes[t], any(r["document_type"] == t and r is candidates[-1] for r in candidates)))
    same = [r for r in candidates if r["document_type"] == best_type]
    base = dict(max(same, key=lambda r: len(r["fields"])))
    keys = {f["key"] for f in base["fields"]}
    fields = list(base["fields"])
    for result in same:
        for field in result["fields"]:
            if field["key"] not in keys:
                keys.add(field["key"])
                fields.append(field)
    base["fields"] = fields
    return base
