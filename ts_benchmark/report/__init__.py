# -*- coding: utf-8 -*-
from ts_benchmark.report import report_csv


def report(report_config: dict) -> None:
    report_csv.report(report_config)
