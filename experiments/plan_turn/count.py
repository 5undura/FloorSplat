"""Counts of simulate.py lines (stdin or files): per kind right / wrong and warned / wrong without a warning / right but warned."""
import sys,json,fileinput; from collections import defaultdict
D=defaultdict(list)
for l in fileinput.input(): r=json.loads(l); D[r['kind']].append(r); D['all'].append(r)
for k,R in sorted(D.items()): print(f"{k:9} n={len(R):3} right={sum(r['ok'] for r in R):3} (warned {sum(r['ok'] and r['flag'] for r in R)}) wrong warned={sum(not r['ok'] and r['flag'] for r in R)} WRONG SILENT={sum(not r['ok'] and not r['flag'] for r in R)} sec={sum(r['sec'] for r in R)/len(R):.1f}")
