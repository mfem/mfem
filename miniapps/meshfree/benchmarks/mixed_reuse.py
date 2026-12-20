"""Measure the marginal cost of adding a Morton grid to a tree used for RBF evaluation."""

import argparse
import csv
import itertools
import os
from pathlib import Path
from statistics import median
import sys

from evaluate_reuse import CLOUDS, sustained_crossover, trajectory, verify


def prefixes(rows, cold):
    keys = ('view_us', 'graph_us')
    if cold:
        keys += ('build_us', 'space_us', 'evaluate_us')
    return itertools.accumulate(sum(float(row[key]) for key in keys) for row in rows)


def compare(args, dim, cloud, level, kind, writer):
    base = [str(args.executable.resolve()), '--dimension', str(dim), '--cloud', cloud, '--size-level', str(level),
            '--calls', str(args.calls), '--queries', str(args.queries), '--graph-rows', str(args.rows), '--graph-kind', kind]
    env = dict(os.environ, LC_ALL='C', MFEM_DEVICE='cpu', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', BLIS_NUM_THREADS='1')
    baseline = ('tree_only', None)
    configs = [baseline] + list(itertools.product(('shared_grid', 'independent_grid'), args.depths))

    def run(config, check=False):
        method, depth = config
        cmd = base + ['--method', method] + ([] if depth is None else ['--morton-depth', str(depth)])
        if check:
            cmd.append('--verify-graph')
        return trajectory(cmd, env, args.calls)[0]

    reference = run(('brute', None), check=True)

    def checked(config, check=False):
        rows = run(config, check)
        label = '{} {} {}'.format(' '.join(base), *config)
        verify(rows, reference, args.queries, label)
        for row, oracle in zip(rows, reference):
            if (row['entries'], row['csr_hash']) != (oracle['entries'], oracle['csr_hash']):
                raise ValueError('{}: graph differs at call {}'.format(label, row['call']))
            del row['result']
        return rows

    for config in configs:
        checked(config, check=True)
    trials = {config: [] for config in configs}
    for repeat in range(args.repeats):
        offset = repeat % len(configs)
        for config in configs[offset:] + configs[:offset]:
            trials[config].append(checked(config))

    def median_prefixes(cold):
        return {config: list(map(median, zip(*(prefixes(rows, cold) for rows in samples))))
                for config, samples in trials.items()}

    graph, cold = median_prefixes(False), median_prefixes(True)
    rejected = sum(row['status'] == 'rejected' for row in reference)

    def crossover(config, times):
        if rejected:
            return 'rejected'
        return 'baseline' if config == baseline else sustained_crossover(times[config], times[baseline])

    for config, samples in trials.items():
        def median_total(*keys):
            return round(median(sum(float(row[key]) for row in rows for key in keys) for rows in samples), 3)

        first = samples[0][0]
        writer.writerow([dim, cloud, first['sources'], kind, args.rows, args.queries, args.calls, args.repeats,
                         config[0], config[1] if config[1] is not None else 'NA', rejected,
                         first['index_bytes'], first['view_bytes'], first['key_builds'], first['spatial_orders'],
                         median_total('build_us', 'space_us'), median_total('view_us'), median_total('graph_us'),
                         median_total('evaluate_us'), round(cold[config][-1], 3), crossover(config, graph),
                         crossover(config, cold), ' '.join('{:.3f}'.format(time) for time in graph[config]),
                         ' '.join('{:.3f}'.format(time) for time in cold[config])])
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path, help='path to meshfree-evaluate-bench (double + LAPACK)')
    parser.add_argument('--dimensions', type=int, nargs='+', choices=(2, 3), default=(2, 3))
    parser.add_argument('--clouds', nargs='+', choices=CLOUDS, default=CLOUDS)
    parser.add_argument('--size-levels', type=int, nargs='+', choices=(-1, 0, 1), default=(0,))
    parser.add_argument('--kinds', nargs='+', choices=('ball', 'box'), default=('ball', 'box'))
    parser.add_argument('--depths', type=int, nargs='+', choices=range(22), default=(3, 4))
    parser.add_argument('--queries', type=int, default=8, help='RBF queries per call')
    parser.add_argument('--rows', type=int, default=128, help='graph rows per call')
    parser.add_argument('--calls', type=int, default=8)
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    if not (1 <= args.calls <= 1024 and 1 <= args.queries <= 4096 and 1 <= args.rows <= 4096 and args.repeats > 0):
        parser.error('expected 1-1024 calls, 1-4096 RBF queries and graph rows, and positive repeats')
    if len(set(args.depths)) != len(args.depths):
        parser.error('Morton depths must be distinct')
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(('dim cloud sources kind graph_rows rbf_queries calls repeats layout depth rejected_calls '
                     'index_bytes view_bytes key_builds spatial_orders base_setup_us view_us graph_total_us '
                     'rbf_total_us cold_total_us graph_break_even cold_break_even graph_prefix_us cold_prefix_us').split())
    for workload in itertools.product(args.dimensions, args.clouds, args.size_levels, args.kinds):
        compare(args, *workload, writer)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as error:
        sys.exit(str(error))
