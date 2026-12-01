"""Validate missing-jurisdiction prompts against user-supplied context only."""
import re

US_STATES = ("Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|"
             "Florida|Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|"
             "Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|"
             "Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|New York|North Carolina|"
             "North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode Island|South Carolina|"
             "South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|West Virginia|"
             "Wisconsin|Wyoming|District of Columbia")
US = re.compile(r"\b(?:(?i:United States(?: of America)?)|U\.?S\.?(?:A\.?)?)\b")
PERSONAL = re.compile(r"\b(?:I|my|me|mine|personally|we|our)\b", re.I)
STATE_RULE = re.compile(r"\bstate(?:[- ]specific)?\b.*\b(?:leave|benefit|law|program)\b|"
                        r"\bwhich\b.*\bfamily\s+leave\s+(?:benefit|program)", re.I)
LOCAL_RULE = re.compile(r"\blocal\s+(?:leave\s+)?law\b", re.I)
CHOOSE_LEAVE = re.compile(r"\bwhich\s+(?:leave|policy)\b|\bwhat\s+(?:kind|type)\s+of\s+leave\b", re.I)
ABSENCE = re.compile(r"\b(?:leave|absence|off)\b", re.I)
NAMED_REASON = re.compile(r"\b(?:sick|illness|medical|surgery|parental|bonding|birth|adopt\w*|"
                          r"caregiv\w*|bereavement|death|jury|military|vacation|volunteer|holiday)\b", re.I)
ELIGIBILITY = re.compile(r"\b(?:eligible|eligibility|qualify|qualified|entitled|covered)\b|\bapply\s+to\s+me\b", re.I)
SELF_ASSESSMENT = re.compile(r"\b(?:am I|are we|do I|do we|can I|can we|will I|will we|my|me|personally)\b", re.I)
GENERAL_PROCEDURE = re.compile(r"\bhow\s+(?:do|can|should)\s+I\s+(?:file|submit|request|record|enter|apply)\b", re.I)


def supplied_location(state, routing):
    messages = [state.get("question", ""), state.get("previous_question", "")]
    text = " ".join(messages)
    subdivision = ""
    for message in messages:
        direct = re.fullmatch(r"\s*(" + US_STATES + r")\s*[.!]?", message, re.I)
        stated = list(re.finditer(r"\b(?:work(?:ing)?|employed|based)\s+(?:remotely\s+)?"
                                 r"(?:in|from)\s+(?:the\s+)?(" + US_STATES + r")\b", message, re.I))
        stated = [match for match in stated if not re.search(r"(?:not|don't|no longer)\s*$", message[max(0, match.start()-15):match.start()], re.I)]
        if direct:
            subdivision = direct[1]
            break
        if len(stated) == 1:
            subdivision = stated[0][1]
            break
    reported = getattr(routing, "work_subdivision", "").strip()
    # A structured value must actually occur in the supplied messages. Do not
    # treat a list of possible states as the employee's known work location.
    if not subdivision and reported and reported.casefold() in text.casefold():
        alternatives = re.search(r"\b(?:either|whether)\b.*\bor\b", text, re.I)
        if not alternatives:
            subdivision = reported
    country = getattr(routing, "work_country", "").strip()
    if country and country.casefold() not in text.casefold() and not (US.fullmatch(country) and US.search(text)):
        country = ""
    if subdivision and re.fullmatch(US_STATES, subdivision, re.I):
        country = "United States"
    if not country and re.search(r"\b(?:work(?:ing)?|employed|based)\s+(?:remotely\s+)?(?:in|from)\s+(?:the\s+)?(?:United States|U\.?S\.?(?:A\.?)?)\b", text, re.I):
        country = "United States"
    return country, subdivision


def enforce_context(state, routing):
    if routing.status not in ("retrieve", "clarify"):
        return routing, {}
    country, subdivision = supplied_location(state, routing)
    text = " ".join([state.get("previous_question", ""), state["question"]])
    personal = bool(PERSONAL.search(text))
    assessment = bool(SELF_ASSESSMENT.search(text))
    choose = personal and bool(CHOOSE_LEAVE.search(text) and ABSENCE.search(text))
    state_rule = personal and bool(STATE_RULE.search(text))
    local_rule = personal and bool(LOCAL_RULE.search(text))
    level = getattr(routing, "jurisdiction_level", "none")
    if state_rule or local_rule or choose:
        level = "subdivision"
    missing = list(dict.fromkeys(routing.missing_details))
    stated_reason = bool(re.search(
        r"\b(?:have|having|need|undergo|undergoing|recover\w*)\b.{0,35}\b(?:surgery|operation|medical treatment)\b|"
        r"\b(?:surgery|operation)\b.{0,20}\b(?:scheduled|recovery)\b|"
        r"\bmy\s+(?:parent|mother|father|spouse|partner|child|sibling|family member)\b.{0,60}"
        r"\b(?:medical care|serious health condition|illness|sick|injur\w*)\b|"
        r"\b(?:I am|I'm)\s+(?:sick|ill|pregnant)\b", text, re.I))
    if stated_reason and "leave_reason" in missing:
        missing.remove("leave_reason")
    named_policy = bool(re.search(r"\b(?:CFRA|FMLA|NYPFL)\b", text, re.I))
    procedure = bool(GENERAL_PROCEDURE.search(text)) and not ELIGIBILITY.search(text)
    general_named_policy = named_policy and (procedure or not assessment) and not (choose or state_rule or local_rule)
    general_location_comparison = (not assessment and not (choose or state_rule or local_rule)
        and bool(re.search(r"\b(?:handbook|policy|policies)\b",text,re.I))
        and bool(re.search(r"\b(?:versus|vs\.?|compared with)\b",text,re.I)))
    if general_named_policy or general_location_comparison:
        # The policy's name supplies the scope of a general handbook lookup;
        # its jurisdiction does not make the employee's location a prerequisite.
        missing = []
        level = "none"
    named_eligibility = assessment and ELIGIBILITY.search(text) and re.search(r"\b(?:CFRA|FMLA)\b", text, re.I)
    residence_known = bool(re.search(r"\bI\s+(?:live|reside|live and work|work and live)\s+in\s+\w+|\bmy\s+residence\s+is\s+\w+", text, re.I))
    service_known = bool(re.search(r"\b(?:employed|employment|service|at GitLab|with GitLab)\b.{0,40}\b(?:\d+(?:[.,]\d+)?|one|two|three)\s+(?:months?|years?)\b", text, re.I))
    hours_known = bool(re.search(r"\b\d[\d,]*\s+(?:actual\s+)?hours?\b", text, re.I)
                       and re.search(r"\b(?:past|last|previous|preceding)\s+(?:12|twelve)\s+months?\b", text, re.I))
    if named_eligibility:
        if not (service_known and hours_known) and "service" not in missing:
            missing.append("service")
        elif service_known and hours_known and "service" in missing:
            missing.remove("service")
        if re.search(r"\bCFRA\b", text, re.I) and not residence_known and "residence" not in missing:
            missing.append("residence")
        elif residence_known and "residence" in missing:
            missing.remove("residence")
    if choose and not NAMED_REASON.search(text) and "leave_reason" not in missing:
        missing.append("leave_reason")
    if (level == "subdivision" and not subdivision) or (level == "country" and not country):
        if "jurisdiction" not in missing:
            missing.append("jurisdiction")
    elif subdivision and "jurisdiction" in missing:
        missing.remove("jurisdiction")
    status = "clarify" if missing else ("retrieve" if routing.status == "clarify" and (routing.missing_details or general_named_policy or general_location_comparison) else routing.status)
    return routing.model_copy(update={"status": status, "missing_details": missing}), {
        "work_country": country, "work_subdivision": subdivision, "jurisdiction_level": level,
        "service_known": service_known, "hours_known": hours_known,
    }
