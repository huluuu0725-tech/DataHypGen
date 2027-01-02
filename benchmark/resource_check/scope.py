"""Conservative recognition of wholly noncomputational research-plan material."""
import re


def _text(step):
    return str(step.get('description') or step.get('step') or step.get('operation') or step.get('step_name') or '').strip()


# Only a complete descriptive statement qualifies. Retain a mixed
# statement when another clause or title gives an actionable instruction.
_STATEMENT_PATTERNS = {
    'physical_causal_explanation': (
        r'^\s*\*\*Physical\s+basis:\*\*\s+[^\n]{20,600}\s*$',
    ),
    'descriptive_terrain_confounding': (
        r'^\s*\*\*[\w -]+terrain:\*\*\s+Less\s+frequently\s+[^\n]{5,300}\bmay\s+be\s+confounded\s+by\b[^\n]{5,300}\s*$',
    ),
    'documented_event_case_label': (
        r'^\s*[^\n—]{2,60}\s+—\s+[^\n,]{3,95}\([^\n)]*\d{4}\),\s+documented\s+[^\n]{3,140}\b(?:extent|timeline)\s*\.?\s*$',
    ),
    'already_prepared_input_description': (
        r'^\s*\*\*Input:\*\*\s+[^\n.]{10,180}\blayer\s*\([^\n)]*\),\s+clipped\s+to\s+[^\n.]{5,100}\.\s+The\s+\w+\s+quality\s+layer\s+is\s+noted\s+but\s+not\s+used\s+in\s+the\s+baseline\s*\.?\s*$',
    ),
    'unavailable_reference_with_priorwork_tail': (
        r'^\s*No\s+reference\s+(?:disturbance|flood)\s+map\s+exists\s+for\s+[^\n.]{3,100},\s+making\s+validation\s+impossible\.\s*(?:---\s*)?##\s+Closest\s+Prior\s+Work\s+Comparison\b[\s\S]*$',
    ),
    'bibliographic_topic_entry': (
        r'^\s*[\w -]{2,40}\s+vs\.\s+[\w -]{2,40}\s+trade.off\s+analysis\s+in\s+[\w -]{3,60}\s*\.?\s*$',
    ),
    'report_existing_trend_statistics': (
        r'^\s*Report\s+trend\s+direction,\s+magnitude\s*\(per\s+decade\),\s+and\s+p.value\.\s*(?:#{1,6}[^\n]*\n\s*For\s+each\s+[^\n:]{5,180}:\s*)?$',
    ),
    'stated_competing_explanation': (
        r'^\s*CH\d+:\s+Discovered\s+patterns\s+reflect\s+[^\n.]{5,180}\s+rather\s+than\s+[^\n.]{3,90}\s*\.?\s*$',
    ),
    'literature_method_positioning': (
        r'^\s*\*[^*\n]{3,80}\*\s*\([^\n)]{3,140}\):\s+Our\s+[^\n]{5,350}\brather\s+than\b[^\n]{5,180}\s*\.?\s*$',
    ),
    'literature_novelty_positioning': (
        r'^\s*\*[^*\n]{3,80}\*\s*\([^\n)]{3,140}\):\s+The\s+[^\n]{5,450}\bliterature\s+notes\b[^\n]{0,40}\n\s*Closest\s+prior\s+work\b[\s\S]*##\s*\d*\.?\s*References\s*$',
    ),
    'ground_truth_limitation_statement': (
        r'^\s*\*\*No\s+gauge\s+validation:\*\*\s+Without\s+ground\s+station\s+data\s+[^\n]{10,300}\bshould\s+be\s+noted\s+as\s+a\s+limitation,\s+not\s+a\s+strength\s*\.?\s*$',
    ),
    'restated_bias_research_question': (
        r'^\s*How\s+do\s+systematic\s+biases\s+between\s+[^?\n]{5,100}\s+vary\s+across\s+land.cover\s+types\s+and\s+seasons\s+in\s+[^?\n]{5,90}\?\s*$',
    ),
    'priorwork_failure_description': (
        r'^\s*Ignore\s+the\s+partitioning\s+between\s+[^\n;]{5,160},\s+conflating\s+[^\n;]{5,160};\s+or\s*$',
    ),
    'stated_generalization_claim': (
        r'^\s*The\s+method\s+generalizes\s+across\s+[^\n.]{5,100}\.\s*\*\*Unsupported\s+claims\s*\([^\n)]*\):\*\*\s*$',
    ),
    'associative_inference_scope': (
        r'^\s*Causal\s+inference\s+about\s+[^\n()]{3,120}\(the\s+method\s+is\s+associative,\s+not\s+causal\)\s*\.?\s*$',
    ),
    'unsupported_effect_size_claim': (
        r'^\s*Quantification\s+of\s+effect\s+sizes\s*\(the\s+method\s+identifies\s+patterns,\s+not\s+magnitudes\)\s*\.?\s*$',
    ),
    'existing_score_direction_explanation': (
        r'^\s*Higher\s+scores\s+indicate\s+patterns\s+[^\n.]{5,100}\.\s*(?:#{1,6}[^\n]*\n\s*For\s+each\s+[^\n:]{5,100}:\s*)?$',
    ),
    'explicitly_rejected_candidate': (
        r'^\s*\*\*`[^`\n]{3,80}`\*\*:\s+[^\n]{5,300}\s+→\s+Rejected:\s+[^\n]{5,350}\s*$',
    ),
    'empty_dataset_requirement_label': (
        r'^\s*[a-z]+(?:_[a-z]+)*_data_requirement\s*$',
    ),
    'provenance_preservation_constraint': (
        r'^\s*\*\*Provenance\s+Preservation:\*\*\s+All\s+operations\s+reference\s+native\s+asset\s+identifiers\s+and\s+maintain\s+lineage\s+through\s+[^\n.]{5,100}\s*\.?\s*$',
    ),
}
_STATEMENTS = {
    key: tuple(re.compile(p, re.I) for p in expressions)
    for key, expressions in _STATEMENT_PATTERNS.items()
}
_ACTION = re.compile(
    r'\b(?:calculate|compute|apply|run|fit|train|estimate|extract|test(?! regions?\b)|download|derive|'
    r'measure|assess|predict|reproject|export|compare|validate|simulate|evaluate|'
    r'perform|aggregate|resample|transform|correlate|filter|classify|rank|select|'
    r'interpolate|normalize|optimise|optimize|generate|determine|execute|merge|'
    r'convert|construct|sample|smoothing|detrend|clip|load|read|join|match|quantify|rasterize|mask|sum|multiply|divide|model|build|create|use(?! simple gap.filling))\b'
    r'|计算|拟合|比较|筛选|提取|统计|检验|下载|训练|生成', re.I)


# Some headings are actionable in a method, but descriptive in a list
# of previous studies, competing explanations or unsupported conclusions.
_SECTION = {
    'already_prepared_input_description': r'\b(?:baseline|comparator|method)\b',
    'bibliographic_topic_entry': r'\b(?:references|literature|bibliography)\b',
    'literature_method_positioning': r'\b(?:literature|related work)\b',
    'literature_novelty_positioning': r'\b(?:literature|related work)\b',
    'restated_bias_research_question': r'\bquestions?\b',
}
_PRECEDING = {
    'documented_event_case_label': r'\bstudy\s+regions?\b',
    'stated_competing_explanation': r'\bcompeting\s+hypotheses\b',
    'priorwork_failure_description': r'current\s+[^\n]{0,100}\bstudies\s+either\s*:\s*(?:\d+[.)]\s*)?$',
    'associative_inference_scope': r'\bunsupported\s+claims\b',
    'unsupported_effect_size_claim': r'\bunsupported\s+claims\b',
}


def _in_section(key, raw, proposal):
    if key not in _SECTION and key not in _PRECEDING:
        return True
    for field in ('approach_description', 'application_description', 'rationale'):
        doc = proposal.get(field)
        if not isinstance(doc, str) or doc.count(raw) != 1:
            continue
        prefix = doc.partition(raw)[0]
        if key in _SECTION:
            headings = re.findall(r'^#{1,6}\s+([^\n]+)', prefix, re.M)
            if headings and re.search(_SECTION[key], headings[-1], re.I):
                return True
        elif re.search(_PRECEDING[key], prefix[-450:], re.I):
            return True
    return False


def _description_only(key, step, raw, earlier, proposal):
    if key == 'empty_dataset_requirement_label':
        return not any(step.get(f) for f in ('description', 'step', 'inputs', 'outputs'))
    if not _in_section(key, raw, proposal):
        return False
    if key in ('report_existing_trend_statistics', 'existing_score_direction_explanation',
               'restated_bias_research_question'):
        from .plan_evidence import _ancestors
        prior = [_text(earlier[j]) for j in _ancestors(earlier, step) if isinstance(earlier[j], dict)]
        if key == 'report_existing_trend_statistics':
            return (any(re.search(r"Sen.s\s+slope", t, re.I) and re.search(r'per\s+decade', t, re.I)
                        for t in prior)
                    and any(re.search(r'Mann.Kendall', t, re.I) and re.search(r'significance', t, re.I)
                            for t in prior))
        if key == 'existing_score_direction_explanation':
            return any(re.search(r'novelty\s+score\s*=\s*1\s*[−-]\s*mean', t, re.I) for t in prior)
        return all(re.search(p, ' '.join(prior), re.I)
                   for p in (r'\bbias\b', r'\bseason(?:al)?\b', r'\b(?:land.cover|per.class)\b'))
    return True


def _classify_statement(step, earlier, proposal):
    raw = _text(step)
    title = str(step.get('step_name') or '').strip()
    if title and not raw.startswith(title) and _ACTION.search(title):
        return ''
    for key, patterns in _STATEMENTS.items():
        if not all(p.fullmatch(raw) for p in patterns):
            continue
        if key == 'explicitly_rejected_candidate':
            if _ACTION.search(re.split('rejected:', raw, maxsplit=1, flags=re.I)[-1]):
                continue
        elif _ACTION.search(raw):
            continue
        if _description_only(key, step, raw, earlier, proposal or {}):
            return key
    return ''


def classify(step: dict, *, earlier=(), proposal=None) -> str:
    # An explicit required operation wins over incidental editorial/narrative prose.
    for obj in (step.get('operation_constraints'), step):
        if isinstance(obj, dict) and obj.get('required_operation'):
            return ''
    # An independent operation field is an additional task, never merely a
    # fallback description. Conservatively retain it for operation verification.
    if step.get('operation'):
        return ''
    raw = _text(step)
    if not raw:
        return ''
    t = re.sub(r'[*`]', '', raw).strip()
    title = str(step.get('step_name', ''))
    full = title + '\n' + t
    # Conflicting instructions in a second field or a numerical decision
    # prevent a narrative exclusion even when the text begins like a citation.
    if step.get('step') and step.get('description') and step['step'] != step['description']:
        return ''
    statement = _classify_statement(step, earlier, proposal)
    if statement:
        return statement
    full = re.sub(r'<!--[^<>\n]*(?:-->|(?=\n|$))', '', full)
    if re.search(r'[<>≤≥]|\b(?:if|when|reject|accept|passes|fails)\b.{0,60}\d', full, re.I):
        return ''
    if re.search(r'\b(?:run|perform|execute|evaluate|calculate|compute|train|apply|fit|'
                 r'download|retrieve|estimate|validate|test(?! regions?\b)|reproject|read|classify|'
                 r'filter|extract|sample|merge|rank|export|derive|simulate|predict|'
                 r'measure|optimize|compare|resample|transform|select pixels)\b'
                 r'|计算|拟合|回归|比较|筛选|提取|统计|检验|下载|训练|生成', full, re.I):
        return ''
    # Do not discard a step which also requests a transformation, statistical
    # decision, numerical comparison or validation. Headers alone are insufficient.
    active = r'\b(?:comput(?:e|ing)|calculat(?:e|ing)|fit(?:ting)?|regress(?:ion)?|correlat(?:e|ion)|resampl(?:e|ing)|reproject|rasteriz(?:e|ation)|aggregat(?:e|ion)|interpolat(?:e|ion)|normaliz(?:e|ation)|calibrat(?:e|ion)|train(?:ing)?|predict(?:ing)?|derive|convolve|decompos(?:e|ition)|optimiz(?:e|ation)|classify|cluster(?:ing)?|downscal(?:e|ing)|upscal(?:e|ing)|match(?:ing)?|extract|filter(?:ing)?|mask(?:ing)?|segment(?:ation)?|test\s+(?:via|whether|for)|apply\s+(?:the|a|an)|compare\s+(?:the|results|against)|validate\s+against)\b'
    # References describe methods; they do not request their execution.
    reference = (
        re.match(r'^[A-Z][\wÀ-ÿ-]+(?:,(?:\s+[A-Z]\.){1,4})?\s+et al\.', t)
        or re.match(r'^[A-Z][\wÀ-ÿ-]+\s*&\s*[A-Z][\wÀ-ÿ-]+\s*\(\d{4}', t)
        or re.match(r'^[A-Z][\wÀ-ÿ-]+\s*\(\d{4}(?:/\d{4})?\)\.', t)
        or re.match(r'^[^\n:]{2,90}\.\s*["“*]?(?:[^\n]{0,100}\b(?:Documentation|Handbook|catalog page|Product Description|Protocols)\b)', t, re.I)
        or re.match(r'^[A-Z][A-Z/-]{2,25}\.\s*["“]', t)
        or re.match(r'^[A-Z][\w -]{1,65}\s+(?:Reports|Documentation)\.\s*["“]', t)
    )
    if reference and not re.search(r'\b(?:compute|calculate|apply|run|fit|evaluate|compare|derive)\b', t, re.I):
        return 'bibliographic_reference'
    if re.search(r'\b(?:subtract|multiply|divide|sum|mean|median|percentile|quantile|variance|standard deviation|k.means|PCA|random forest|buffer|intersect|dissolve|zonal statistics|thresholding)\b', full, re.I):
        return ''
    if re.search(r'\b(?:convert\w*|quantif\w*|project(?:ed|ing)?|construct\w*|averag\w*|detrend\w*|deseasonal\w*|smooth\w*|LOESS|aggregat\w*|compar(?:e|es|ed|ing|ison)|detect\w*|exceed\w*|stratif\w*|disagreement|NaN|NoData|clip\w*|load(?:ed|ing)?|align\w*|create|generat\w*|process(?:es|ed|ing)?|matched|maximum|standardized|grid cells|analysis units|adaptive)\b', full, re.I):
        return ''
    if re.search(active, full, re.I):
        return ''
    if re.match(r'^(?:Region|Temporal range|Input|Comparator dataset\s*\w*)\s*:', t, re.I):
        return 'declared_scope_or_input'
    if re.match(r'^Record\b', t, re.I) and re.search(r'\b(?:final variable subset|slope coefficient|measured results)\b', t, re.I):
        return 'record_existing_results'
    # Numerically evaluated predicates and success/failure tests stay in scope.
    if re.search(r'[<>≤≥≈]|\bp\s*[=<>]|\b(?:percent|percentage|coefficient|silhouette|F1|RMSE|ARD weights|bandwidth|convergence behavior)\b', t, re.I):
        return ''
    if re.match(r'^#{1,6}\s+[^\n]+$', t):
        return 'document_heading'
    # Selection coupled to an online/data product or an unknown boundary is an
    # operation. Keep these even if the declared sample design is fixed.
    if re.search(r'\b(?:select|choose|identify)\b', t, re.I) and re.search(
        r'\b(?:selected using|using (?:google earth engine|gee|[\w/.-]+ fire perimeter data)|'
        r'using .{0,100}terrain roughness indices|'
        r'availability of both|boundaries obtained from|stable ground targets)\b',
        t, re.I
    ):
        return ''
    if re.search(r'\b(?:temporal windows? .{0,110}based on .{0,25}onset dates|'
                 r'(?:reproducible|derive|construct) analysis geometry .{0,100}urban and peri.urban extent)\b',
                 t.replace('\n', ' '), re.I):
        return ''
    # Selection/definition is excluded only when prescribing study scope; data-
    # driven boundaries, labels, partitions and adaptive choices are not covered.
    if re.search(r'\b(?:subdivide|pixel.level|labels|based on preliminary|empirical relevance|precipitation distribution|spatial hierarchy|spatial units)\b', t, re.I):
        return ''
    if not step.get('description') and step.get('inputs'):
        return ''
    if re.match(r'^(?:[^.!?\n]{1,75}:\s*)?(?:define|select|choose|identify)\b[^.\n]{0,100}\b(?:study (?:area|region)|analysis region|test region|(?:diverse|focal|major tropical|hydro.climatic) regions|representative (?:sites|catchments|fires)|stable ground targets|contrasting agricultural|global cities|groundwater.stressed basins|major .*aquifer|historic fire events|fixed .*regions|mountain regimes)\b', t, re.I):
        return 'preset_study_scope'
    if re.search(r'\b(?:region definition|region declaration|study area selection|define analysis region|study area\s*&\s*geometry|study region and time window|analysis region and time windows)\b', full, re.I) and re.search(r'\b(?:define|select|recommended|establish)\b', t, re.I):
        return 'preset_study_scope'
    if re.search(r'\b(?:sub.period definition|planting calendar priors|index selection)\s*:', t, re.I) and re.search(r'\b(?:define|select)\b', t, re.I):
        return 'preset_analysis_specification'
    if re.match(r'^Define a reference set\b', t, re.I) and re.search(r'\bliterature\b', t, re.I):
        return 'literature_reference_definition'
    if re.fullmatch(r'(?:Baseline|Extended)\s*:\s*[^.!?\n]+', t, re.I) or re.fullmatch(r'[\w-]+-only baseline\s*\([^\n]+\)', t, re.I):
        return 'configuration_label'
    if re.match(r'^(?:Stable|High|Low)[- ](?:low|high|stable)\s*\([^\n]+\)', t, re.I):
        return 'configuration_label'
    # Narrative constraints are excluded only when no execution/comparison was
    # requested above. We deliberately leave open research questions untouched.
    if re.match(r'^(?:It (?:directly|requires|leverages|produces|extends)|It is feasible|It produces transferable value)\b', t, re.I):
        return 'research_rationale'
    if re.match(r'^(?:[^:\n]{1,70}\s*:\s*)?(?:No reference (?:flood|disturbance) map exists|The local .*directory does not contain|The reference point stability assumption holds|The .*asset cannot be accessed|Sufficient reference data may not exist)\b', t, re.I):
        return 'availability_or_assumption_statement'
    if re.match(r'^(?:[^:\n]{1,65}\s*:\s*)?(?:.*?\bshould be acknowledged as separate limitations|all claims framed as associations)', t, re.I):
        return 'interpretive_caveat'
    if re.match(r'^(?:Climate data accuracy|QDM structural limitation|Runoff proxy uncertainty|Baseline uncertainty|Single composite observation framework|Ground.truth availability|HREA feature schema|Causal confounding|Biome transferability|Reference data availability|In.situ data availability)\s*:', t, re.I):
        return 'interpretive_caveat'
    if re.match(r'^(?:Stability hypothesis|Convergence hypothesis)\s*:', t, re.I):
        return 'stated_hypothesis'
    if re.search(r'\bare interpreted through\s+(?:physical|theoretical|mechanistic)\s+priors\b', t, re.I):
        return 'physical_explanation'
    if re.match(r'^[^:\n]{2,65}\s*:', t) and re.search(r'\b(?:water|air|moisture|winds|valleys|backscatter)\b', t, re.I) and re.search(r'\b(?:accumulates|carry|channel|rises|cools|enhance|warms|dries|lift|confounded by)\b', t, re.I):
        return 'physical_explanation'
    if re.search(r'\bThese studies (?:motivate|establish|support)\b', t, re.I):
        return 'literature_motivation'
    if re.match(r'^Provenance Preservation\s*:', t, re.I) and re.search(r'\bmaintain lineage\b', t, re.I):
        return 'provenance_requirement'
    return ''
