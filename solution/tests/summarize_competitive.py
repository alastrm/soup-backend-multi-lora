"""Collect measured evidence; never imported by the delivery service."""
import csv
import hashlib
import json
import math
import re
from pathlib import Path
import statistics


def main():
    root=Path(__file__).resolve().parents[2]
    def load(name):
        path=root/name
        return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
    report={'environment':{'device':'RTX 4060 Laptop 8 GiB, Windows WDDM',
        'torch':'2.6.0+cu124','actual_gpu_count':1,'new_kaggle_run':False,'full_official_harness_run':False},
        'official_user_report':{'score':1.7018,'steady':1.5189,'burst':2.6310,
            'hetero':1.1292,'tiny':1.8587,'fast_p95':2.173,'cold_startup_s':62,'sla':'186/186',
            'api':'PASS','quality':'PASS','isolation':'PASS'},
        'stable_archive_sha256':hashlib.sha256((root/'solution-stable-1.7018.zip').read_bytes()).hexdigest()}
    paths={
        'candidate_selector_ab':'quick/competitive-final-ab.json',
        'major_ab':'quick/competitive-major-ab.json',
        'real_major_ab':'quick/competitive-real-major-ab.json',
        'budget_ab':'quick/competitive-budget-ab.json',
        'final_default_ab':'quick/competitive-default-ab.json',
        'real_default_ab':'quick/competitive-real-default-ab.json',
        'phase_stable':'quick/competitive-profile.json',
        'phase_native':'quick/competitive-profile-native.json',
        'operator_counts':'quick/competitive-launches.json',
        'rejected_packing':'quick/competitive-packed-safe-ab.json',
        'rejected_cost_scheduler':'quick/competitive-scheduler-replay.json',
        'zero_b_ab':'quick/competitive-zero-valid-ab.json',
        'isolation_cpu':'quick/isolation-math-cpu-native.json',
        'isolation_cuda':'quick/isolation-math-cuda-0-native.json',
        'memory':'quick/memory-budget.json',
        'stress_export':'quick/final-stress-exports.json',
        'quality':'quick/competitive-final-quality/report.json',
        'quality_fp32':'quick/competitive-final-fp32/report.json',
        'export_precision':'quick/competitive-final-precision/export-precision.json',
        'extreme_subset_including_failed_one_job_mean':'quick/competitive-extremes-quality/report.json',
        'burst_before_selector':'quick/competitive-burst-quality/report.json',
        'burst_rejected_selector':'quick/competitive-final-burst/report.json',
        'regression_attempts':'quick/competitive-regression/results.json',
        'package':'quick/competitive-package.json',
    }
    for label,path in paths.items(): report[label]={'source':path,'data':load(path)}
    report['latest_regression']={r['gate']:r for r in report['regression_attempts']['data']}
    unit=(root/'quick/competitive-regression/unit.log').read_text(encoding='utf-8')
    report['unit_test_count']=int(re.search(r'Ran (\d+) tests',unit).group(1))
    reference=load('harness/reference.json'); bounds=[]
    for name,hours,ratio in zip(('steady','burst','hetero','tiny'),(.1446,.1852,.2068,.1066),(1.5189,2.631,1.1292,1.8587)):
        arrivals=[v['arrival_s'] for v in reference['jobs'].values() if v['scenario']==name]
        span=max(arrivals)-min(arrivals); wall=hours*1800
        bounds.append(dict(scenario=name,arrival_span_s=span,reported_makespan_s=wall,
                           tail_s=wall-span,release_ratio_upper=ratio*wall/span))
    report['public_schedule_analysis']={'scenarios':bounds,'release_only_geo_upper':math.prod(x['release_ratio_upper'] for x in bounds)**.25}
    telemetry=root/'quick/competitive-burst-gpu-window.csv'
    if telemetry.exists():
        rows=list(csv.DictReader(telemetry.open()))
        report['mid_burst_30s_window']={key:{'samples':len(rows),'mean':statistics.mean(float(r[key].strip().split()[0]) for r in rows),
            'min':min(float(r[key].strip().split()[0]) for r in rows),'max':max(float(r[key].strip().split()[0]) for r in rows)} for key in list(rows[0])[1:]}
    target=root/'solution/benchmarks/competitive.json'
    target.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(target)


if __name__=='__main__': main()
