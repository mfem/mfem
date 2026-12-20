"""Compare isolated, single-threaded host PointSpace::Evaluate trajectories."""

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


METHODS = ('brute', 'kd', 'grid', 'morton')
CLOUDS = ('regular', 'jittered', 'clustered', 'sparse')


def trajectory(command, env, calls, profile=False):
    if profile:
        command = ['memusage', '--no-timer'] + command
    process = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             universal_newlines=True)
    if process.returncode:
        raise ValueError('{}: {}'.format(' '.join(command), process.stderr.strip()))
    rows = list(csv.DictReader(io.StringIO(process.stdout)))
    if [int(row['call']) for row in rows] != list(range(1, calls + 1)):
        raise ValueError('Incomplete trajectory: ' + ' '.join(command))
    peak = None
    if profile:
        match = re.search(r'heap peak: (\d+)', process.stderr)
        if not match:
            raise ValueError('No glibc memusage heap peak: ' + process.stderr.strip())
        peak = int(match.group(1))
    return rows, peak


def verify(rows, reference, queries, label):
    for row, oracle in zip(rows, reference):
        if row['status'] == oracle['status'] == 'rejected' and row['result'] == oracle['result']:
            continue
        if row['status'] == oracle['status'] == 'ok':
            actual, expected = (list(map(float, sample['result'].split())) for sample in (row, oracle))
            if (len(actual) == len(expected) == 4 * queries and
                    all(abs(left - right) < 1e-9 for left, right in zip(actual, expected))):
                continue
        raise ValueError('{}: output or rejection differs at call {}'.format(label, row['call']))


def prefix_times(rows):
    return list(itertools.accumulate(float(row['build_us']) + float(row['space_us']) +
                                     float(row['evaluate_us']) for row in rows))


def sustained_crossover(times, baseline_times):
    missed = [count for count, (candidate, baseline) in enumerate(zip(times, baseline_times), 1)
              if candidate >= baseline]
    last_miss = max(missed, default=0)
    return last_miss + 1 if last_miss < len(times) else 'not_observed'


def compare(args, dim, cloud, level, queries, writer):
    base = [str(args.executable.resolve()), '--dimension', str(dim), '--cloud', cloud,
            '--size-level', str(level), '--calls', str(args.calls), '--queries', str(queries), '--method']
    env = dict(os.environ, LC_ALL='C', MFEM_DEVICE='cpu', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', BLIS_NUM_THREADS='1')
    configs = [(method, None) for method in METHODS] + [('prefix_grid', depth) for depth in args.morton_depths]

    def command(config):
        method, depth = config
        return base + [method] + ([] if depth is None else ['--morton-depth', str(depth)])

    samples = {config: [] for config in configs}
    peaks = dict.fromkeys(configs, 'NA')
    reference = None
    for repeat in range(args.repeats):
        offset = repeat % len(configs)
        for config in configs[offset:] + configs[:offset]:
            cmd = command(config)
            rows, _ = trajectory(cmd, env, args.calls)
            if reference is None:
                reference = [row.copy() for row in rows]
            verify(rows, reference, queries, ' '.join(cmd))
            for row in rows:
                del row['result']
            samples[config].append(rows)
    if args.memory:
        for config in configs:
            cmd = command(config)
            rows, peaks[config] = trajectory(cmd, env, args.calls, profile=True)
            verify(rows, reference, queries, 'memusage: ' + ' '.join(cmd))

    prefixes = {config: list(map(median, zip(*(prefix_times(rows) for rows in trials))))
                for config, trials in samples.items()}
    for config, trials in samples.items():
        method, depth = config
        first = trials[0][0]
        rejected = sum(row['status'] == 'rejected' for row in trials[0])
        warm_times = [float(row['evaluate_us']) for rows in trials for row in rows[1:]]

        def crossover(baseline):
            return 'rejected' if rejected else sustained_crossover(prefixes[config], prefixes[baseline, None])

        summary = [dim, cloud, first['sources'], queries, args.calls, args.repeats, method,
                   round(median(float(rows[0]['build_us']) for rows in trials), 3),
                   round(median(float(rows[0]['space_us']) for rows in trials), 3),
                   round(prefixes[config][0], 3), round(median(warm_times), 3) if warm_times else 'NA',
                   round(prefixes[config][-1], 3), 'baseline' if method == 'brute' else crossover('brute'),
                   rejected, first['index_bytes'], peaks[config],
                   max(sum(int(row[key]) for row in rows[1:] for key in
                           ('search_builds', 'key_builds', 'spatial_orders', 'duplicate_sorts')) for rows in trials),
                   ' '.join('{:.3f}'.format(time) for time in prefixes[config])]
        if args.morton_depths:
            summary.extend([depth if depth is not None else 'NA', first['order_bytes'],
                            crossover('grid') if depth is not None else 'NA',
                            crossover('morton') if depth is not None else 'NA'])
        writer.writerow(summary)
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path, help='path to meshfree-evaluate-bench')
    parser.add_argument('--dimensions', type=int, nargs='+', choices=(2, 3), default=(2, 3))
    parser.add_argument('--clouds', nargs='+', choices=CLOUDS, default=CLOUDS)
    parser.add_argument('--size-levels', type=int, nargs='+', choices=(-1, 0, 1), default=(0,))
    parser.add_argument('--queries', type=int, nargs='+', default=(1, 8))
    parser.add_argument('--calls', type=int, default=8)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--morton-depths', type=int, nargs='+', choices=range(22), default=(),
                        help='also compare grouped Morton prefix grids at these depths against the same baselines')
    parser.add_argument('--memory', action='store_true', help='separately profile each method with glibc memusage')
    args = parser.parse_args()
    if not (1 <= args.calls <= 1024 and args.repeats > 0 and all(1 <= count <= 4096 for count in args.queries)):
        parser.error('expected 1-1024 calls, positive repeats and 1-4096 queries')
    if len(set(args.morton_depths)) != len(args.morton_depths):
        parser.error('Morton depths must be distinct')
    writer = csv.writer(sys.stdout, lineterminator='\n')
    header = ('dim cloud sources queries calls repeats method build_us space_us one_shot_us warm_evaluate_us '
              'total_us break_even_calls rejected_calls index_bytes peak_heap_bytes warm_build_sort_events '
              'prefix_medians_us').split()
    if args.morton_depths:
        header.extend(('morton_depth', 'order_bytes', 'break_even_vs_grid', 'break_even_vs_morton'))
    writer.writerow(header)
    for workload in itertools.product(args.dimensions, args.clouds, args.size_levels, args.queries):
        compare(args, *workload, writer)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as error:
        sys.exit(str(error))
