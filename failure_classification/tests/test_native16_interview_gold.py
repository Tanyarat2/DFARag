"""Gold formats, reviewer voting and saved native interview publication."""
import json
from pathlib import Path
import tempfile
import unittest

from Question_generation.B2.annotation_gold import gold_vote_summary
from Question_generation.B2.evaluate_saved_context import _gold_for_entry
from Question_generation.B2.interview_server import case_page


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'result/question_generation/native16_live_pilot_6'


class AnnotationGoldTests(unittest.TestCase):
    def test_list_and_wrapped_records_share_majority_without_double_votes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / 'Raptor_N'
            folder.mkdir()
            entry = {'source_method':'Raptor_N', 'conversation_id':'one', 'original_turn':3}
            row = {'id':'one','turn':3,'failure_types':['E14','E14']}
            (folder/'annotations_Raptor_N_KH.json').write_text(json.dumps({
                'run':'Raptor_N','annotator':'KH','annotations':{'one#3':row}}))
            (folder/'annotations_Raptor_N_PS.json').write_text(json.dumps([
                dict(row,annotator='PS',failure_types=['E14','E10']),
                dict(row,annotator='PS',failure_types=['E14','E10'])]))
            (folder/'annotations_Raptor_N_WN.json').write_text(json.dumps([
                dict(row,annotator='WN',failure_types=['E10']),
                {'id':'other','turn':3,'failure_types':['E4']},
                {'id':'one','turn':2,'failure_types':['E4']}]))
            summary = gold_vote_summary(root,entry)
            self.assertEqual(summary['reviewers'],['KH','PS','WN'])
            self.assertEqual(summary['votes'],{'E14':2,'E10':2})
            self.assertEqual(summary['labels'],{'E14','E10'})
            self.assertEqual(_gold_for_entry(root,entry),summary['labels'])

    def test_two_votes_are_not_a_strict_majority_of_four(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); folder=root/'Vector_N'; folder.mkdir()
            entry={'source_method':'Vector_N','conversation_id':'one','original_turn':1}
            for name,codes in (('A',['E12']),('B',['E12']),('C',['E13']),('D',['E13'])):
                (folder/f'annotations_Vector_N_{name}.json').write_text(json.dumps([
                    {'id':'one','turn':1,'annotator':name,'failure_types':codes}]))
            self.assertEqual(gold_vote_summary(root,entry)['labels'],set())

    def test_annotation_edits_invalidate_the_file_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); folder=root/'Vector_N'; folder.mkdir()
            entry={'source_method':'Vector_N','conversation_id':'one','original_turn':1}
            for name in ('PS','WN'):
                (folder/f'annotations_Vector_N_{name}.json').write_text(json.dumps([
                    {'id':'one','turn':1,'annotator':name,'failure_types':['E12']}]))
            self.assertEqual(gold_vote_summary(root,entry)['labels'],{'E12'})
            path=folder/'annotations_Vector_N_WN.json'
            path.write_text(json.dumps([{'id':'one','turn':1,'annotator':'WN','failure_types':['E13','E14']}]))
            self.assertEqual(gold_vote_summary(root,entry)['labels'],set())

    def test_mismatched_native_annotation_run_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); folder=root/'Vector_N'; folder.mkdir()
            (folder/'annotations_Vector_N_PS.json').write_text(json.dumps({
                'run':'Vector','annotations':{}}))
            with self.assertRaises(ValueError):
                gold_vote_summary(root,{'source_method':'Vector_N','conversation_id':'one','original_turn':1})


class PublishedNativeInterviewTests(unittest.TestCase):
    def test_all_published_cases_have_gold_b0_b2_and_unchanged_followups(self):
        selection=json.loads((RUN/'selection.json').read_text())['selection']
        inputs=json.loads((RUN/'inputs.json').read_text())
        self.assertEqual(len(selection),16)
        count=0
        for number,(entry,case) in enumerate(zip(selection,inputs),1):
            with self.subTest(case=entry['query_id']):
                gold=gold_vote_summary(ROOT/'Annotate_result',entry)
                self.assertEqual(len(gold['reviewers']),3)
                self.assertTrue(gold['labels'])
                folder=RUN/'cases'/f'case_{number:03d}'
                record,=json.loads((folder/'diagnostic_results.json').read_text())
                self.assertEqual(record['query_id'],case['query_id'])
                self.assertEqual(record['rag_answer'],case['original_rag_answer'])
                count+=len(record['turns'])
                for condition,name in (('b0','classification_result_b0.json'),('b2','classification_result.json')):
                    saved=json.loads((folder/name).read_text())
                    self.assertEqual(saved['condition'],condition)
                    self.assertEqual(saved['case_id'],entry['query_id'])
                    self.assertEqual(saved['model'],'openai/gpt-6-luna')
                    self.assertNotIn('audit',saved)
                page=case_page(RUN,number)
                comparison=page.split('<section id="classification">',1)[1].split('</section>',1)[0]
                self.assertIn('Gold / B0 / B2 comparison',comparison)
                self.assertIn('mini-code gold',comparison)
                self.assertNotIn('Gold pending',comparison)
                self.assertIn('<h3>B0</h3>',comparison)
                self.assertIn('<h3>B2</h3>',comparison)
                self.assertIn('fresh retrieval',page)
                self.assertNotIn('Input updated: reclassify',page)
                self.assertNotIn('MESEC B0',page)
                if entry.get('gold_note'):
                    self.assertIn('Variant alignment unverified',comparison)
        self.assertEqual(count,35)


if __name__ == '__main__':
    unittest.main()
