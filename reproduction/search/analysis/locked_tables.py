"""Typeset the paired comparisons from the checked aggregate exports."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLES = HERE.parent / 'tables'


def index(name, fields):
    with (HERE / 'locked' / (name + '.csv')).open() as source:
        records = list(csv.DictReader(source))
    by_key = {tuple(row[f] for f in fields): row for row in records}
    assert len(by_key) == len(records)
    return by_key


def delta(value):
    return f"${int(value):+d}$" if int(value) else '0'


def table_text(rows):
    return ''.join(r + '\n' if isinstance(r, str) else ' & '.join(r) + r' \\' + '\n'
                for r in rows)


def coverage_rows():
    hits = index('locked', ('name', 'ref', 'A', 'B', 'group'))
    rows = []
    for ref, label in [('Raw', 'Original'), ('Empty', 'Empty'), ('G', 'PopContrast-G'), ('A', 'PopContrast-A')]:
        def pick(start, end, group='tail'):
            return hits['original_3', ref, start, end, group]
        first, second = [pick('full', width) for width in ('20', '50')]
        change = pick('20', '50')
        head, total = [pick('20', '50', group) for group in ('head', 'all')]
        assert first['before'] == second['before']
        assert (first['after'], second['after']) == (change['before'], change['after'])
        assert int(change['net']) + int(head['net']) == int(total['net'])
        rows.append([label, first['before'],
                     *[row[k] for row in (first, second) for k in ('only_before', 'only_after', 'after')],
                     change['only_after'], change['only_before'], delta(change['net']),
                     delta(head['net']), delta(total['net'])])
    return rows


def pair_table():
    hits = index('isd_pairs', ('name', 'group', 'A', 'B'))
    rows = []
    for dataset, name in [('beauty', 'Beauty'), ('sports', 'Sports'), ('toys', 'Toys'),
                          ('original_3', 'Total'), ('beauty_11', 'Seed 11'), ('beauty_12', 'Seed 12')]:
        if name in ('Total', 'Seed 11'):
            rows.append(r'\midrule')
        result = hits[dataset, 'tail', 'Empty', 'G']
        rows.append([name, result['both'], result['only_after'], result['only_before'],
                     delta(result['net']), *[delta(hits[dataset, 'head', 'None', ref]['net'])
                                          for ref in ('G', 'Empty')]])
    (TABLES / 'paired.tex').write_text(table_text(rows))


if __name__ == '__main__':
    (TABLES / 'coverage.tex').write_text(table_text(coverage_rows()))
    pair_table()
