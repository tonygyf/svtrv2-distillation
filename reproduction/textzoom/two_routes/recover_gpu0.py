"""Retry an import-time container-user failure; frozen model/training sources unchanged."""
import hashlib,json,os,time
from pathlib import Path
from .run import JOBS,OUT,PY,ROOT,execute,folder_for,save
import subprocess


def main():
    original_pid=json.loads((OUT/'queue-status.json').read_text()).get('pid')
    job=JOBS[0];folder=folder_for(job)
    assert not (folder/'last.pth').exists() and not (folder/'config.json').exists()
    if (folder/'failed.json').exists():(folder/'failed.json').rename(folder/'infrastructure-start-failure.json')
    save(OUT/'execution-env-fix.json',dict(reason='GPU0 container has no passwd entry for uid1001; set USER and LOGNAME before importing torch',
        no_training_updates_before_failure=True,training_sources_unchanged=True,
        patched_runner_sha256=hashlib.sha256((Path(__file__).parent/'run.py').read_bytes()).hexdigest(),time=time.time()))
    execute(job)
    for _ in range(1440):
        if all((folder_for(j)/'completed.json').exists() for j in JOBS):break
        failures=[str(folder_for(j)) for j in JOBS if (folder_for(j)/'failed.json').exists()]
        if failures:raise RuntimeError(failures)
        time.sleep(10)
    else:raise TimeoutError('Other fixed jobs did not finish')
    # Let the original queue finish its monitors before replacing its stale failure status.
    for _ in range(12):
        try:os.kill(original_pid,0)
        except ProcessLookupError:break
        time.sleep(5)
    report=subprocess.run([PY,'-m','reproduction.textzoom.two_routes.report'],cwd=ROOT)
    save(OUT/'report-status.json',dict(returncode=report.returncode))
    save(OUT/'queue-status.json',dict(status='complete',jobs=JOBS,finished=[dict(**j,status='complete') for j in JOBS],
        recovered_import_failure=True,updated=time.time()))
    save(OUT/'gpu-release.json',dict(used_gpus=[0,1,2,3],training_processes_exited=True,time=time.time()))

if __name__=='__main__':
    try:main()
    except Exception as error:save(OUT/'recovery-failed.json',dict(error=repr(error)));raise
