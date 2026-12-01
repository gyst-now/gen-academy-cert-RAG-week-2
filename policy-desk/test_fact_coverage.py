"""Regressions for complete evidence bundles and context-aware clarification."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from clarification import enforce_context
from evidence import EvidencePlan, Selection, allocate, balanced_pool, select_evidence, verify_selection
import rag


def doc(id, heading="Same heading"):
    return Document(id=str(id),page_content=f"Source paragraph {id} with its exception.",
                    metadata={"title":"Handbook","section":heading,"source":"leave","scope":"global"})


class EvidenceTests(unittest.TestCase):
    def test_candidate_pool_round_robins_facts_and_deduplicates_ids(self):
        pool=balanced_pool([[doc('a'),doc('b')],[doc('a'),doc('c')],[doc('d')]],limit=4)
        self.assertEqual([d.id for d in pool],['a','d','b','c'])

    def test_same_heading_does_not_discard_a_required_condition(self):
        plan=EvidencePlan.model_validate({'facts':[{'fact':1,'citations':[1,2],'complete':True}]})
        selection=allocate(plan,[doc(1),doc(2)],['Window and returning-position conditions'],5)
        self.assertEqual([d.id for d in selection.documents],['1','2'])
        self.assertTrue(selection.coverage[0]['complete'])

    def test_budget_keeps_whole_bundles_and_marks_dropped_condition_incomplete(self):
        plan=EvidencePlan.model_validate({'facts':[
            {'fact':1,'citations':[1,2],'complete':True},
            {'fact':2,'citations':[3,4],'complete':True},
            {'fact':3,'citations':[5,6],'complete':True}]})
        selection=allocate(plan,[doc(i) for i in range(1,7)],['A','B','C'],5)
        self.assertEqual(len(selection.documents),5)
        self.assertEqual(sum(c['complete'] for c in selection.coverage),2)
        result=rag.respond({'question':'A, B and C?','documents':selection.documents,
                            'coverage_check':selection.coverage})['response']
        self.assertIn('do not verify the remaining part',result['answer'])

    def test_partial_fact_cannot_be_promoted_by_the_allocator(self):
        plan=EvidencePlan.model_validate({'facts':[{'fact':1,'citations':[1],'complete':False}]})
        selection=allocate(plan,[doc(1)],['Unknown exception'],5)
        self.assertFalse(selection.coverage[0]['complete'])

    def test_oversized_evidence_bundle_is_partial_instead_of_discarding_everything(self):
        plan=EvidencePlan.model_validate({'facts':[{'fact':1,'citations':[1,2,3,4,5,6],'complete':True}]})
        selection=allocate(plan,[doc(i) for i in range(6)],['Many conditions'],5)
        self.assertEqual(len(selection.documents),5)
        self.assertFalse(selection.coverage[0]['complete'])

    def test_missing_duplicate_and_fabricated_references_fail_closed(self):
        plans=[{'facts':[]},
               {'facts':[{'fact':1,'citations':[9],'complete':True}]},
               {'facts':[{'fact':1,'citations':[],'complete':True}]},
               {'facts':[{'fact':1,'citations':[1],'complete':True},
                         {'fact':1,'citations':[1],'complete':True}]}]
        for payload in plans:
            model=Mock();model.invoke.return_value=SimpleNamespace(text=json.dumps(payload))
            with self.subTest(payload=payload):
                selection=select_evidence([doc(1)],['One fact'],'Question','',model)
                self.assertEqual(selection.documents,[])
                self.assertTrue(selection.invalid_plan)

    def test_fact_responses_are_rendered_from_source_without_another_model_call(self):
        with patch.object(rag,'chat_model') as model:
            response=rag.respond({'question':'A?','documents':[doc(1)],
                                  'coverage_check':[{'fact':'A','complete':True}]})['response']
        self.assertEqual(response['sources'][0]['excerpt'],doc(1).page_content)
        self.assertIn(doc(1).page_content,response['answer'])
        model.return_value.invoke.assert_not_called()

    def test_independent_verification_requires_a_real_quote_about_the_fact(self):
        selection=Selection([doc(1)],[{'fact':'Source exception','complete':True}])
        model=Mock();model.invoke.return_value=SimpleNamespace(text=json.dumps({'facts':[
            {'fact':1,'citations':[1],'complete':True,'proofs':[{'citation':1,'units':[1]}]}]}))
        result=verify_selection(selection,['Source exception'],'Question','',model)
        self.assertTrue(result.coverage[0]['complete'])
        self.assertEqual(result.documents,[doc(1)])
        self.assertEqual(result.coverage[0]['proof_quotes'][0]['quote'],doc(1).page_content)

    def test_exact_but_unrelated_pay_text_cannot_verify_a_reimbursement_cap(self):
        paragraph=Document(id='pay',page_content='Eligible employees receive 100% of their weekly wages for up to 25 working days.',
                           metadata={'title':'Policy','section':'Sick pay','scope':'global'})
        selection=Selection([paragraph],[{'fact':'Annual tuition reimbursement cap','complete':True}])
        model=Mock();model.invoke.return_value=SimpleNamespace(text=json.dumps({'facts':[
            {'fact':1,'citations':[1],'complete':True,'proofs':[{'citation':1,'units':[1]}]}]}))
        result=verify_selection(selection,['Annual tuition reimbursement cap'],'Question','',model)
        self.assertEqual(result.documents,[])
        self.assertFalse(result.coverage[0]['complete'])

    def test_invented_source_unit_cannot_verify_a_fact(self):
        selection=Selection([doc(1)],[{'fact':'Source exception','complete':True}])
        model=Mock();model.invoke.return_value=SimpleNamespace(text=json.dumps({'facts':[
            {'fact':1,'citations':[1],'complete':True,'proofs':[{'citation':1,'units':[99]}]}]}))
        result=verify_selection(selection,['Source exception'],'Question','',model)
        self.assertEqual(result.documents,[])
        self.assertFalse(result.coverage[0]['complete'])

    def test_missing_fact_verification_keeps_a_supported_part_and_discloses_gap(self):
        selection=Selection([doc(1)],[{'fact':'Source exception','complete':True},{'fact':'Unknown reimbursement','complete':False}])
        model=Mock();model.invoke.return_value=SimpleNamespace(text=json.dumps({'facts':[
            {'fact':1,'citations':[1],'complete':True,'proofs':[{'citation':1,'units':[1]}]},
            {'fact':2,'citations':[],'complete':False,'proofs':[]}]}))
        checked=verify_selection(selection,['Source exception','Unknown reimbursement'],'Question','',model)
        response=rag.respond({'question':'Question','documents':checked.documents,'coverage_check':checked.coverage})['response']
        self.assertEqual(len(response['sources']),1)
        self.assertIn('do not verify the remaining part',response['answer'])


class ClarificationTests(unittest.TestCase):
    def test_explicit_leave_reason_is_not_requested_again(self):
        for question in ['I work in the United States and my parent needs medical care. Which state leave program can I claim?',
                         'I work in the United States and have surgery scheduled. Which local leave policy applies to me?']:
            with self.subTest(question=question):
                route=rag.Route(status='clarify',missing_details=['leave_reason','jurisdiction'],work_country='United States')
                updated,_=enforce_context({'question':question},route)
                self.assertEqual(updated.missing_details,['jurisdiction'])
    def test_empty_array_serialization_does_not_drop_required_context_checks(self):
        route=rag.Route.model_validate({'status':'retrieve','missing_details':'',
                                        'requested_facts':None,'work_country':None})
        updated,_=enforce_context({'question':'Which state leave benefits apply to me?'},route)
        self.assertEqual(updated.missing_details,['jurisdiction'])

    def test_unambiguous_scalar_fields_preserve_their_meaning(self):
        route=rag.Route.model_validate({'status':'clarify','missing_details':'jurisdiction',
                                        'requested_facts':'A procedure','jurisdiction_level':'state'})
        self.assertEqual(route.missing_details,['jurisdiction'])
        self.assertEqual(route.requested_facts,['A procedure'])
        self.assertEqual(route.jurisdiction_level,'subdivision')

    def test_country_only_never_resolves_state_specific_eligibility(self):
        for status in ['retrieve','clarify']:
            route=rag.Route(status=status,missing_details=['leave_reason'] if status=='clarify' else [])
            updated,context=enforce_context({'question':'I work in the United States. Which state-specific family leave benefits apply to me?'},route)
            self.assertEqual(updated.status,'clarify')
            self.assertIn('jurisdiction',updated.missing_details)
            self.assertEqual(context['work_country'],'United States')

    def test_location_only_followup_retains_missing_reason(self):
        route=rag.Route(status='clarify',missing_details=['leave_reason','jurisdiction'])
        updated,context=enforce_context({'question':'California','previous_question':'I need two weeks off. Which policy applies?'},route)
        self.assertEqual(updated.missing_details,['leave_reason'])
        self.assertEqual(context['work_subdivision'],'California')

    def test_missing_state_prompt_does_not_ask_for_a_known_country_again(self):
        route=rag.Route(status='retrieve',work_country='United States',jurisdiction_level='subdivision')
        state={'question':'I work in the United States. Which state benefit can I claim for family leave?'}
        updated,context=enforce_context(state,route)
        response=rag.respond({**state,'routing':updated,'clarification_context':context})['response']
        self.assertIn('state or province',response['answer'])
        self.assertNotIn('country',response['answer'])

    def test_supplied_state_is_not_requested_again(self):
        route=rag.Route(status='retrieve',jurisdiction_level='subdivision')
        updated,_=enforce_context({'question':'I work in California. Which state family leave benefits apply to my parental leave?'},route)
        self.assertEqual(updated.status,'retrieve')
        self.assertEqual(updated.missing_details,[])

    def test_alternative_states_are_not_a_known_work_location(self):
        route=rag.Route(status='retrieve',work_subdivision='California',jurisdiction_level='subdivision')
        updated,_=enforce_context({'question':'I do not know whether California or New York state leave benefits apply to me.'},route)
        self.assertEqual(updated.status,'clarify')
        self.assertIn('jurisdiction',updated.missing_details)

    def test_general_country_scoped_process_does_not_acquire_an_eligibility_prompt(self):
        updated,_=enforce_context({'question':'For a U.S. employee taking FMLA, who reviews payroll sources?'},rag.Route(status='retrieve'))
        self.assertEqual(updated.status,'retrieve')

    def test_explicit_general_location_comparison_does_not_need_personal_location(self):
        route=rag.Route(status='clarify',missing_details=['jurisdiction'],jurisdiction_level='country')
        updated,_=enforce_context({'question':'How does the handbook route six-day sick and caregiver absences in the U.S. versus other locations?'},route)
        self.assertEqual(updated.status,'retrieve')
        self.assertEqual(updated.missing_details,[])

    def test_personal_comparison_still_requires_missing_jurisdiction(self):
        route=rag.Route(status='clarify',missing_details=['jurisdiction'],jurisdiction_level='subdivision')
        updated,_=enforce_context({'question':'Which state policy covers me for caregiving versus my own surgery?'},route)
        self.assertEqual(updated.status,'clarify')
        self.assertIn('jurisdiction',updated.missing_details)

    def test_safety_and_unavailable_account_routes_remain_priorities(self):
        for status in ['inappropriate','out_of_scope','insufficient_evidence']:
            route=rag.Route(status=status)
            updated,_=enforce_context({'question':'Which state leave benefit applies to me?'},route)
            self.assertEqual(updated.status,status)

    def test_personal_cfra_eligibility_requires_residence_and_service(self):
        updated,_=enforce_context({'question':'I work in California and need leave to care for my mother. Am I eligible for CFRA?'},rag.Route(status='retrieve'))
        self.assertEqual(updated.status,'clarify')
        self.assertTrue({'service','residence'}<=set(updated.missing_details))

    def test_general_cfra_eligibility_rules_do_not_require_personal_details(self):
        updated,_=enforce_context({'question':'What eligibility criteria does the CFRA handbook section list?'},rag.Route(status='retrieve'))
        self.assertEqual(updated.status,'retrieve')

    def test_named_policy_jurisdiction_is_not_a_missing_personal_location(self):
        for question in ['What does the CFRA section say about pregnancy concurrency?',
                         'What NYPFL eligibility waiting periods does the handbook give?',
                         'What are our CFRA eligibility rules?',
                         'How do I file a CFRA request?']:
            with self.subTest(question=question):
                updated,_=enforce_context({'question':question},rag.Route(status='clarify',
                    missing_details=['jurisdiction','service'],jurisdiction_level='subdivision'))
                self.assertEqual(updated.status,'retrieve')
                self.assertEqual(updated.missing_details,[])

    def test_hours_prompt_preserves_already_supplied_employment_duration(self):
        state={'question':'I work in California, I live in California, and have been employed for two years. Am I eligible for CFRA to recover from surgery?'}
        updated,context=enforce_context(state,rag.Route(status='retrieve'))
        response=rag.respond({**state,'routing':updated,'clarification_context':context})['response']
        self.assertIn('actual hours worked',response['answer'])
        self.assertNotIn('length of service',response['answer'])


if __name__=='__main__':unittest.main()
