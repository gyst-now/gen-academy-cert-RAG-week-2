"""Bounded, user-supplied context for a pending clarification (no server session)."""
import re
from typing import Literal
from pydantic import BaseModel, Field

MissingField = Literal['leave_reason','jurisdiction','residence','service']


class ClarificationContext(BaseModel):
    leave_reason: str = Field(default='',max_length=1200)
    reason_declined: bool = False
    work_jurisdiction: str = Field(default='',max_length=200)
    missing_details: list[MissingField] = Field(default_factory=list,max_length=4)


PRIVACY_NOTICE = ("You don't need to share a reason here. Without it, I can show general leave "
                  "information, but I can't determine which policy or entitlement applies to you.")
DECLINE = re.compile(r"\b(?:don't|do not|won't|will not|would rather not|prefer not|rather not|"
                     r"decline to|not comfortable)\b.{0,60}\b(?:give|share|disclos\w*|tell|explain|provide)\b|"
                     r"\b(?:reason|details?)\b.{0,20}\b(?:private|confidential|personal)\b",re.I)
UNCERTAIN = re.compile(r"^(?:yes|no|ok(?:ay)?|not sure|I don't know|I do not know|why|what do you mean)[.!?]*$",re.I)
QUESTION = re.compile(r"^(?:what|why|where|when|who|how|could you|can you|do I|am I)\b",re.I)
DURATION_WORDS = set(('i we my our need needs want wants would like am taking take to be away '
                      'for a an the leave absence off work it is will about roughly days day weeks '
                      'week months month hours hour one two three four five six seven eight nine '
                      'ten eleven twelve fourteen twenty thirty').split())
US_STATES = set(('Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|'
    'Florida|Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|'
    'Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|New Hampshire|'
    'New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|'
    'Rhode Island|South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|'
    'West Virginia|Wisconsin|Wyoming|District of Columbia').casefold().split('|'))


def reconcile(state, routing):
    """A supplied/declined reason cannot become missing again on later turns."""
    previous=ClarificationContext.model_validate(state.get('clarification_context') or {})
    if routing.status not in ('retrieve','clarify'):
        return routing,previous
    text=' '.join(filter(None,[state.get('previous_question'),state['question']]))
    current=state['question'].strip()
    reason=previous.leave_reason
    declined=previous.reason_declined or routing.reason_declined or bool(DECLINE.search(text))
    jurisdiction=previous.work_jurisdiction
    # Extracted values must be actual user words, not model-inferred medical or location facts.
    if routing.work_jurisdiction and routing.work_jurisdiction.casefold() in text.casefold():
        jurisdiction=routing.work_jurisdiction
    if routing.leave_reason and routing.leave_reason.casefold() in text.casefold():
        reason=routing.leave_reason
    # A reply to a reason-only prompt is itself the reason. Do not depend on a
    # keyword whitelist (family obligations and other free-text answers count).
    location_only=(current.rstrip('.!').casefold() in US_STATES
        or bool(jurisdiction and current.rstrip('.!').casefold()==jurisdiction.rstrip('.!').casefold()))
    legacy_reason_reply=(not state.get('clarification_context') and state.get('previous_question')
                         and routing.missing_details==['leave_reason'])
    words=re.findall(r'[a-z]+',current.lower())
    duration_only=bool(re.search(r'\b(?:days?|weeks?|months?|hours?)\b',current,re.I)
                       and all(word in DURATION_WORDS for word in words))
    if ((previous.missing_details==['leave_reason'] or legacy_reason_reply) and not declined and not reason
            and not location_only and not UNCERTAIN.fullmatch(current)
            and not duration_only and not QUESTION.search(current) and not current.endswith('?')):
        reason=current
    missing=list(dict.fromkeys(routing.missing_details))
    if reason or declined:
        missing=[field for field in missing if field!='leave_reason']
    # A known country may still require a state/province. Let the router ask
    # for that additional precision rather than treating any location as complete.
    status='clarify' if missing else ('retrieve' if routing.status=='clarify' else routing.status)
    context=ClarificationContext(leave_reason='' if declined else reason,reason_declined=declined,
                                 work_jurisdiction=jurisdiction,missing_details=missing)
    return routing.model_copy(update={'status':status,'missing_details':missing}),context
