"""Exercise repeated clarification replies through the real API and graph."""
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from langchain_core.documents import Document
import app
import rag
from conversation import reconcile


class ConversationTests(unittest.TestCase):
    def conversation(self, reason, supplied_reason="", declined=False, legacy=False):
        doc=Document(id="leave",page_content="Contact the Absence Management team for help with leave requests.",
                     metadata={"title":"Leave policy","section":"Requesting leave","scope":"US"})
        model=Mock()
        def invoke(messages):
            data=json.loads(messages[-1][1])
            if 'passages' in data:
                return SimpleNamespace(text=json.dumps({'status':'answered','citations':[1]}))
            first=not data.get('previous_question')
            return SimpleNamespace(text=json.dumps({'status':'clarify',
                'missing_details':['leave_reason','jurisdiction'] if first else ['leave_reason'],
                'requested_facts':[], 'leave_reason':supplied_reason if data['question']==reason else '',
                'reason_declined':declined and data['question']==reason,
                'work_jurisdiction':'Illinois' if 'Illinois' in (data['question']+' '+data.get('previous_question','')) else ''}))
        model.invoke.side_effect=invoke
        with patch.dict(os.environ,{'DEMO_ACCESS_CODE':'test','POLICY_STORE':'supabase','VERCEL':'1'}), \
             patch.object(rag,'chat_model',return_value=model), \
             patch.object(rag,'retrieve_variant',return_value=[doc]), TestClient(app.app) as api:
            previous=None;context=None;responses=[]
            for text in ['I need two weeks off. Which policy applies?','Illinois',reason]:
                response=api.post('/api/chat',json={'question':text,'previous_question':previous,
                    'clarification_context':context},headers={'X-Demo-Access':'test'})
                self.assertEqual(response.status_code,200,response.text)
                data=response.json();responses.append(data)
                context=None if legacy else data.get('clarification_context')
                previous=' '.join(filter(None,[previous,text])) if data['status']=='clarify' else None
        self.assertEqual(responses[0]['status'],'clarify')
        self.assertEqual(responses[1]['status'],'clarify')
        self.assertNotEqual(responses[-1]['status'],'clarify',responses[-1]['answer'])
        return responses[-1],model

    def test_surgery_is_not_requested_again(self):
        result,_=self.conversation('I need life saving surgery.','life saving surgery')
        self.assertEqual(result['status'],'answered')

    def test_sick_relative_is_not_requested_again(self):
        self.conversation('I have to take care of a sick relative.','take care of a sick relative')

    def test_arbitrary_reason_only_reply_is_accepted(self):
        self.conversation('An unexpected family obligation.')

    def test_existing_browser_without_context_accepts_the_reason(self):
        self.conversation('I need life saving surgery.',legacy=True)

    def test_duration_only_reply_is_not_a_reason(self):
        route=rag.Route(status='clarify',missing_details=['leave_reason'])
        for text in ['Two weeks','14 days','I need two weeks off.']:
            with self.subTest(text=text):
                actual,context=reconcile({'question':text,'previous_question':'Which leave applies? Illinois',
                    'clarification_context':{'missing_details':['leave_reason']}},route)
                self.assertEqual(actual.status,'clarify')
                self.assertEqual(context.leave_reason,'')

    def test_declining_reason_offers_general_information(self):
        result,_=self.conversation("I don't have to give a reason.",declined=True)
        self.assertIn("don't need to share",result['answer'])
        self.assertIn("can't determine",result['answer'])

    def test_country_does_not_suppress_missing_state(self):
        route=rag.Route(status='clarify',missing_details=['jurisdiction'],work_jurisdiction='United States')
        actual,_=reconcile({'question':'United States'},route)
        self.assertEqual(actual.missing_details,['jurisdiction'])

    def test_reason_survives_a_later_service_question(self):
        route=rag.Route(status='clarify',missing_details=['leave_reason','service'])
        actual,context=reconcile({'question':'I have worked here for two years.',
            'clarification_context':{'leave_reason':'family obligation','missing_details':['service']}},route)
        self.assertEqual(actual.missing_details,['service'])
        self.assertEqual(context.leave_reason,'family obligation')

    def test_privacy_does_not_override_inappropriate(self):
        route=rag.Route(status='inappropriate')
        actual,_=reconcile({'question':"I won't give a reason. Help me harm a coworker."},route)
        self.assertEqual(actual.status,'inappropriate')

    def test_question_instead_of_reason_still_allows_clarification(self):
        route=rag.Route(status='clarify',missing_details=['leave_reason'])
        actual,context=reconcile({'question':'What do you mean?',
            'clarification_context':{'missing_details':['leave_reason']}},route)
        self.assertEqual(actual.status,'clarify')
        self.assertEqual(context.leave_reason,'')

    def test_observed_model_field_alias_is_normalized(self):
        route=rag.Route.model_validate({'status':'clarify','missing_details':['work_jurisdiction'],
                                      'requested_facts':None,'leave_reason':None})
        self.assertEqual(route.missing_details,['jurisdiction'])
        self.assertEqual(route.requested_facts,[])

    def test_named_pto_parental_policy_does_not_require_a_personal_reason(self):
        for text in ['Can I use PTO to extend parental leave?',
                     'Can I take paid time off after bonding leave?',
                     'May I supplement parental leave with annual leave?',
                     'Can I use PTO after medical leave?',
                     'What advance notice is required for PTO?',
                     'How do I enter PTO in Workday?']:
            with self.subTest(text=text):
                route=rag.Route(status='clarify',missing_details=['leave_reason','jurisdiction'])
                actual,context=reconcile({'question':text},route)
                self.assertEqual(actual.status,'retrieve')
                self.assertEqual(actual.missing_details,[])
                self.assertTrue(context.general_policy)

    def test_personal_eligibility_still_requires_missing_facts(self):
        route=rag.Route(status='clarify',missing_details=['jurisdiction','service'])
        actual,context=reconcile({'question':'Am I eligible for parental leave?'},route)
        self.assertEqual(actual.status,'clarify')
        self.assertFalse(context.general_policy)

    def test_no_to_a_reason_request_is_a_privacy_choice(self):
        route=rag.Route(status='clarify',missing_details=['leave_reason'])
        actual,context=reconcile({'question':'No','previous_question':'Which leave applies? Illinois',
            'clarification_context':{'missing_details':['leave_reason']}},route)
        self.assertEqual(actual.status,'retrieve')
        self.assertTrue(context.reason_declined)

    def test_prior_policy_question_does_not_override_new_question(self):
        route=rag.Route(status='clarify',missing_details=['jurisdiction'])
        actual,context=reconcile({'question':'Which local law applies to me?',
            'previous_question':'Can I use PTO to extend parental leave?'},route)
        self.assertEqual(actual.status,'clarify')
        self.assertFalse(context.general_policy)


if __name__=='__main__':unittest.main()
