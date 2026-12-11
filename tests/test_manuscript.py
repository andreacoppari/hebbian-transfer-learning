import re
import unittest
from pathlib import Path

class ManuscriptReferences(unittest.TestCase):
    def test_citations_match_unique_bibliography(self):
        doc=(Path(__file__).resolve().parents[1]/'paper/cifar.md').read_text()
        text,refs=doc.split('## References',1)
        references=[int(n) for n in re.findall(r'(?m)^(\d+)\. ',refs)]
        citations={int(n) for group in re.findall(r'\[(\d+(?:,\s*\d+)*)\]',text) for n in re.findall(r'\d+',group)}
        self.assertEqual(len(references),len(set(references)))
        self.assertEqual(citations,set(references))

if __name__ == '__main__': unittest.main()
