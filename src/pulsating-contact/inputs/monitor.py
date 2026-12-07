"""Display actual committed work and a wall-clock heartbeat while the solver is silent."""
import datetime, html, json, os, queue, signal, subprocess, sys, threading, time
from pathlib import Path
from IPython.display import HTML, clear_output, display
from design import TOTAL

def observe(work,storage,batch):
    start=time.monotonic();last_commit=start;last_probe=-100.;hardware='取得待ち'
    state=dict(done=0,restored=0,total=TOTAL,stage='起動中',grid='',case='',phase='–')
    directory=storage/'progress_logs';directory.mkdir(parents=True,exist_ok=True)
    log=directory/(datetime.datetime.now().strftime('%Y%m%dT%H%M%S%f')+'.log')
    msg='';q=queue.Queue()
    def clock(t):
        s=max(0,int(t));return f'{s//3600}:{s//60%60:02}:{s%60:02}'
    def render():
        nonlocal hardware,last_probe
        now=time.monotonic()
        if now-last_probe>15:
            last_probe=now
            try:
                p=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader'],capture_output=True,text=True,timeout=2)
                hardware=p.stdout.strip() if p.returncode==0 else '取得不可'
            except (OSError,subprocess.TimeoutExpired):hardware='取得不可'
        s=state;done=s['done'];new=done-s['restored']
        eta=clock((now-start)*(TOTAL-done)/new) if new else '計測中'
        cond=' ／ '.join(str(x) for x in [s['grid'],s['case']] if x)
        phase='–' if s['phase']=='–' else str(s['phase'])+'/16 周期'
        escape=html.escape
        return HTML(f'<b>{done:,}/{TOTAL:,} 本　{done/TOTAL:.1%}</b>　今回 {new:,} 本　再利用 {s["restored"]:,} 本<br>'
           f'<progress value="{done}" max="{TOTAL}"></progress>　{escape(s["stage"])}<br>'
           f'{escape(cond)}　開始位相 {escape(phase)}<br> 経過 {clock(now-start)}　残り目安 {eta}　直近の保存・照合から {clock(now-last_commit)}　'
           f'GPU使用率・使用/総メモリ {escape(hardware)}<br><small>{escape(msg[-180:])}<br>ログ {escape(str(log))}</small>')
    handle=display(render(),display_id=True)
    def refresh():
        if handle is None:clear_output(wait=True);display(render())
        else:handle.update(render())
    env=dict(os.environ,VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    proc=subprocess.Popen([sys.executable,'-u',str(work/'code/run.py'),str(storage),str(work/'runtime_cache'),str(batch)],env=env,start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
    def drain():
        try:
            for s in proc.stdout:q.put(s.rstrip())
        finally:q.put(None)
    threading.Thread(target=drain,daemon=True).start()
    with log.open('w',encoding='utf-8',buffering=1) as f:
        try:
            while True:
                try:line=q.get(timeout=5)
                except queue.Empty:refresh();continue
                if line is None:break
                f.write(datetime.datetime.now().isoformat(timespec='seconds')+' '+line+'\n')
                if line.startswith('@R80 '):
                    event=json.loads(line[5:])
                    if event.get('action')=='commit' or 'restored' in event:last_commit=time.monotonic()
                    state.update(event)
                elif line:msg=line
                refresh()
            if proc.wait():
                state['stage']='停止・ログを確認';refresh()
                raise RuntimeError(f'{msg}　ログ {log}')
        except KeyboardInterrupt:
            state['stage']='中断・保存済みの位相から再開可能';refresh();raise
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=6)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            proc.stdout.close()
    refresh()
    if 'archive' not in state:raise RuntimeError('返却ZIPの完了通知がありません')
    return Path(state['archive'])
