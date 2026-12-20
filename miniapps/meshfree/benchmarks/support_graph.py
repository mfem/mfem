"""Time host CSR materialization on prebuilt indices; optionally compare two builds."""

import argparse
import csv
import io
import itertools
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys


def run(binary, options, verify=False, memory=False):
    command = (['memusage', '--no-timer'] if memory else []) + [str(binary.resolve())] + options
    if verify:
        command.append('--verify')
    env = dict(os.environ, LC_ALL='C', MFEM_DEVICE='cpu', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    process = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if process.returncode:
        raise ValueError('{}: {}'.format(' '.join(command), process.stderr.strip()))
    row, = csv.DictReader(io.StringIO(process.stdout))
    signature = tuple(int(row[key]) for key in ('sources', 'rows', 'entries', 'hash'))
    peak = None
    if memory:
        match = re.search(r'heap peak: (\d+)', process.stderr)
        if not match:
            raise ValueError('No glibc memusage peak in: ' + process.stderr)
        peak = int(match.group(1))
    return signature, float(row['build_us']), peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('worker', type=Path, help='meshfree-graph-bench executable')
    parser.add_argument('--baseline', type=Path, help='same worker built with the previous graph implementation')
    parser.add_argument('--dimensions', type=int, nargs='+', choices=(2, 3), default=(2, 3))
    parser.add_argument('--size-level', type=int, choices=(-1, 0, 1), default=0)
    parser.add_argument('--queries', type=int, default=128)
    methods = ('brute', 'kd', 'grid', 'morton')
    kinds = ('nearest', 'ball', 'box', 'dense-ball', 'dense-box')
    parser.add_argument('--methods', nargs='+', choices=methods, default=methods)
    parser.add_argument('--kinds', nargs='+', choices=kinds, default=kinds)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--memory', action='store_true', help='measure peak heap in a separate glibc memusage run')
    args = parser.parse_args()
    if not 1 <= args.queries <= 4096 or args.repeats <= 0:
        parser.error('expected 1-4096 rows and positive repeats')
    builds = [('baseline', args.baseline)] if args.baseline else []
    builds.append(('current', args.worker))
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('dim kind method build sources rows entries csr_hash csr_bytes repeats median_us peak_heap_bytes'.split())
    for dim, kind, method in itertools.product(args.dimensions, args.kinds, args.methods):
        options = ['-d', str(dim), '-s', str(args.size_level), '-q', str(args.queries), '-k', kind, '-m', method]
        samples = {name: [] for name, _ in builds}
        expected = run(builds[0][1], options, verify=True)[0]

        def measure(binary, **kwargs):
            signature, elapsed, peak = run(binary, options, **kwargs)
            if signature != expected:
                raise ValueError('CSR differs for {}: {}'.format(binary, ' '.join(options)))
            return elapsed, peak

        for _, binary in builds[1:]:
            measure(binary, verify=True)
        for repeat in range(args.repeats):
            for name, binary in (builds if repeat % 2 == 0 else reversed(builds)):
                samples[name].append(measure(binary)[0])
        for name, binary in builds:
            peak = measure(binary, memory=True)[1] if args.memory else 'NA'
            sources, rows, entries, digest = expected
            writer.writerow([dim, kind, method, name, sources, rows, entries, digest, 4*(rows+1+entries),
                             args.repeats, round(median(samples[name]), 3), peak])
        sys.stdout.flush()


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as error:
        sys.exit(str(error))
