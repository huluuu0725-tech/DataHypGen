"""Detect standalone bibliography records, not methods with inline citations."""
import re

_AUTHOR_YEAR = re.compile(
    r"^(?:\[\d+\]\s*)?(?:"
    r"[\w'’.\-À-ž ]{1,45},\s*(?:[A-ZÀ-Þ]\.|\w+,\s*[A-Z]\.)"
    r"|[\w'’.\-À-ž ]{1,42},?\s+(?:et al\.?|(?:&|and)\s+[A-ZÀ-Þ][\w'’.\- ]{0,28})"
    r"|[A-Z]{2,12}(?: [A-Z][\w-]+){0,5}\.?(?=\s*\()"
    r"|[A-ZÀ-Þ][\w'’\-À-ž]{1,26}(?=\s*\()"
    r")"
    r"[^()\n]{0,220}?\((?:19|20)\d{2}[a-z+]?\)\s*(?:[.,:—–-]|\s+[A-Z])")
_LEAD = re.compile(r"^(?:use|select|compute|define|access|evaluate|assess|perform|model|follow|compare|calculate|implement|extract|identify|estimate|fit|mitigate|apply|stratify|correct|derive|reproduce|test|validate|construct|build|measure|check|match|obtain|map|download|for|based|using|we|it|the|this|analyze|generate|derive|collect|process|retrieve|quantify|run|train)\b", re.I)


def is_reference(step):
    if isinstance(step,dict):
        if any(step.get(key) for key in ('operation', 'inputs', 'outputs',
                                         'required_operation', 'operation_constraints')):
            return False
        text = str(step.get('description') or step.get('step') or '')
        name = str(step.get('step_name') or '').strip()
        if name and not text.strip().startswith(name) and _LEAD.match(name):
            return False
    elif isinstance(step,str):
        text = step
    else:
        return False
    text = text.strip().strip('*').replace('**','')
    if _LEAD.match(text) or re.search(r'\bwe (?:will|use|compute|apply|select|estimate|calculate|extract)\b', text, re.I):
        return False
    return bool(re.match(r'^[A-Z][a-z]+(?: [A-Z][a-z]+){1,4}(?: \d+:\d+)? \((?:19|20)\d\d\)\. [*"]',text)
                or _AUTHOR_YEAR.search(text) or re.match(
        r"^[A-Z][\w-]+,\s*[A-Z]\.[^\n()]{0,145},\s*(?:19|20)\d\d\.\s", text) or re.search(
        r"^[A-ZÀ-Þ][\w'’\-]{1,30}(?:, [A-Z]\.)? et al\.,? (?:19|20)\d{2}[a-z]?\.\s",text))
