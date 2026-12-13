import unittest

import pandas as pd

from fetch import extract_sections, parse_html_to_text, select_best_report


class ReportTests(unittest.TestCase):
    def test_annual_report_priority(self):
        reports = pd.DataFrame({
            "report_nm": ["[첨부정정]사업보고서 (2025.12)", "분기보고서 (2025.09)", "사업보고서 (2025.12)"],
            "rcept_no": ["1", "2", "3"],
        })
        self.assertEqual(select_best_report(reports, "2025"), ("3", "사업보고서 (2025.12)", "11011"))
        self.assertEqual(select_best_report(reports, "2024"), (None, None, None))

    def test_table_and_section(self):
        html = """<section-1><title>사업의 내용</title>
        <table><tr><th>구분</th><th>매출액</th></tr>
        <tr><td>국내</td><td>1,234</td></tr></table></section-1>"""
        sections = extract_sections(parse_html_to_text(html), ["사업의 내용"])
        self.assertIn("매출액: 1,234", sections["사업의 내용"])

    def test_no_header(self):
        self.assertEqual(extract_sections("본문", ["사업"]), {"전체": "본문"})
