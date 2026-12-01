"""Regressions for decomposition fallback and the fixed evidence budget."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.documents import Document
import rag


def doc(id, section='Shared heading'):
    return Document(id=id,page_content=id,metadata={'source':'leave','section':section})


class SplittingTests(unittest.TestCase):
    def test_unsplit_hybrid_is_identical_to_baseline(self):
        baseline=[doc('a'),doc('b')]
        with patch.object(rag,'subqueries',return_value=[]), patch.object(rag,'retrieve',return_value=baseline) as search:
            self.assertEqual(rag.retrieve_variant('one lookup','hybrid_split'),baseline)
            search.assert_called_once_with('one lookup',mode='hybrid',rerank=False)

    def test_split_reserves_each_clause_without_exceeding_five_passages(self):
        full=[doc('a', 'Original')]+[doc(str(i),str(i)) for i in range(8)]
        with patch.object(rag,'subqueries',return_value=['clause one','clause two']), patch.object(rag,'retrieve',side_effect=[full,[doc('b')],[doc('c')]]) as search:
            result=rag.retrieve_variant('compound question','hybrid_split')
        self.assertEqual([d.id for d in result[:3]],['a','b','c'])
        self.assertEqual(len(result),5)
        self.assertEqual(len({d.id for d in result}),5)
        self.assertTrue(all(call.kwargs['mode']=='hybrid' for call in search.call_args_list))

    def test_duplicate_clause_hits_do_not_consume_extra_slots(self):
        full=[doc(str(i),str(i)) for i in range(8)]
        with patch.object(rag,'subqueries',return_value=['one','two']), patch.object(rag,'retrieve',side_effect=[full,[full[0]],[full[0]]]):
            result=rag.retrieve_variant('compound','hybrid_split')
        self.assertEqual(len(result),5)
        self.assertEqual(len({d.id for d in result}),5)

    def test_malformed_decompositions_fall_back(self):
        for text in ('not json','{}','["one"]','["same","SAME"]','["", "two"]'):
            model=Mock()
            model.invoke.return_value=SimpleNamespace(text=text)
            with self.subTest(text=text), patch.object(rag,'chat_model',return_value=model):
                self.assertEqual(rag.subqueries('How do I record PTO and what notice is needed?'),[])

    def test_single_lookup_avoids_decomposition_model_call(self):
        with patch.object(rag,'chat_model') as model:
            self.assertEqual(rag.subqueries('Where is my PTO entry?'),[])
            model.return_value.invoke.assert_not_called()


if __name__=='__main__': unittest.main()
