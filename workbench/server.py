"""SpaAnno • trusted, single-user loopback interface. No network dependencies."""
import argparse, os, re, sys, secrets, json, shutil, signal, time, webbrowser, threading, subprocess, zipfile, tempfile
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlsplit, quote
import comparisons, timing, worker_group, import_session

HOME=Path(__file__).resolve().parent
TOKEN=secrets.token_urlsafe(32)
MUTEX=threading.RLock()
ACTIVE=None
INPUTS=('ref_in.h5ad','ref_in.csv','query_in.h5ad','query_in.csv','query_in.h5','coords.csv','labels.csv')
RESULTS=('preprocessing.json','grid_membership.csv','reference.h5ad','query.h5ad','config.json','report.json','run.json','provenance.json','result.json','fractions.csv','annotations.csv','enhanced.h5ad','enhanced.csv','projection.csv','observed.csv','diagnostics.csv','timing.json','rerun.txt','analysis.log')
CONFIG={'task':'annotate','mode':'reference','device':'auto','calibration':'auto','grid_width':100,'genes':[],'seed':42,'label_key':'cell_type','section_key':'section','xy_key':'spatial','cells_key':'n_cells','donor_key':'donor','query_layer':'auto','reference_layer':'auto'}
DEMO=HOME/'demo'
CONFIG.update(expected_cells=30,controls=[],nnls_protocol='imaging')
def valid_id(k):return re.fullmatch(r'[0-9a-f]{24}',str(k))
def load(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def save(f,data):
    tmp=f.with_suffix('.new')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
    for attempt in range(6):
        try:os.replace(tmp,f);break
        except PermissionError:
            if attempt==5:raise
            time.sleep(.02*(attempt+1))
def status(p):
    with MUTEX:d=load(p/'job.json')
    if (p/'report.json').is_file() and d['stage']!='checking':d['report']=load(p/'report.json')
    if d['stage']=='ready' and 'report' in d:
        # Historical preflight records may predate timing support. Never rewrite those files.
        d.update(timing.plan(p,d['config'],d['report'],d.get('check_seconds')))
    d['eta']=timing.progress(p,d)
    return d
def mark(p,stage,**kw):
    with MUTEX:
        d=load(p/'job.json')
        d.update(stage=stage,updated=time.time(),**kw)
        save(p/'job.json',d)
def safe_config(q):
    c={k:q.get(k,v) for k,v in CONFIG.items()}
    if c['task'] not in ('annotate','enhance') or c['mode'] not in (('reference','transfer') if c['task']=='annotate' else ('counts','percell','projection')):raise ValueError('请选择分析任务和输入模式。')
    if c['device'] not in ('auto','cpu','cuda','directml') or c['calibration'] not in ('auto','frequency','expression'):raise ValueError('无效设备或校准选项。')
    if c['seed']!=42 or not 0<float(c['grid_width'])<1e15: raise ValueError('网格宽度必须是有限正数。')
    if c['task']=='annotate':c['genes']=[]
    if not isinstance(c['genes'],list) or (not c['genes'] and c['task']=='enhance'):raise ValueError('请输入至少一个目标基因。')
    for s in c['genes']+[v for k,v in c.items() if k.endswith(('key','layer'))]:
        if not isinstance(s,str) or not s.strip() or s.startswith('-') or any(ord(ch)<32 for ch in s) or len(s)>260:raise ValueError('检查基因或字段名。')
    c['grid_width']=float(c['grid_width'])
    comparisons.validate(c)
    return c
def begin(q):
    selection=q.get('intake')
    if selection:
        if q.get('source') or not isinstance(selection,dict):raise ValueError('请从新文件夹导入。')
        if q.get('task')=='enhance' and not q.get('genes') and selection.get('auto_genes') is True:
            q['genes']=['AUTO_REFERENCE_PANEL']
    c=safe_config(q)
    job=secrets.token_hex(12)
    p=WORK/job
    original=q.get('source')
    other=None
    if original=='demo':other=(DEMO/'sections' if c['mode']=='transfer' else DEMO)
    elif original:
        if not valid_id(original) or not (WORK/original/'job.json').exists():raise ValueError('找不到历史输入。')
        other=WORK/original
    p.mkdir(mode=0o700)
    if selection:
        try:POOL.stage(p,selection)
        except Exception:
            shutil.rmtree(p,ignore_errors=True)
            raise
    if other:
        for k in (*INPUTS,'preprocessing.json','grid_membership.csv'):
            f=other/k
            if f.is_file():
                if f.is_symlink():raise ValueError('输入不能是符号链接。')
                try:os.link(f,p/k)
                except OSError:shutil.copyfile(f,p/k)
    save(p/'config.json',c)
    save(p/'job.json',dict(id=job,autostart=bool(selection and q.get('autostart') is True),title=str(q.get('title') or 'SpaAnno')[:90],config=c,stage='created',updated=time.time(),started=time.time(),demo=(original=='demo' or bool(other and load(other/'job.json').get('demo')))))
    return status(p)
def work(p,action):
    global ACTIVE
    started=time.monotonic()
    timings={}
    launch_checked=False
    env=dict(os.environ,PYTHONHASHSEED='42',PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1')
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):env[k]='1'
    env['PYTHONPATH']=str(HOME/'src')+os.pathsep+env.get('SPAANNO_EXT','')
    try:
        def invoke(folder,script,*args):
            with (folder/'analysis.log').open('ab') as f:
                cmd=[comparisons.python(args[0] if args else 'SpaAnno'),'-B','-u',str(HOME/script),str(folder),*args]
                with MUTEX:
                    if ACTIVE['cancel']:raise InterruptedError()
                    proc=subprocess.Popen(cmd,cwd=HOME,env=env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),start_new_session=os.name!='nt')
                    group=worker_group.Group(proc)
                    ACTIVE.update(proc=proc,group=group)
                launch=time.monotonic()
                try:result=proc.wait()
                finally:
                    with MUTEX:
                        group.close()
                        ACTIVE.update(proc=None,group=None)
                        if ACTIVE['cancel']:raise InterruptedError()
                if not result and action=='run':
                    timings[args[0] if args else 'SpaAnno']=round(time.monotonic()-launch,3)
                return result
        code=invoke(p,'prepare.py' if action=='check' else 'engine.py')
        if action=='check' and (p/'input_plan.json').is_file() and not code:
            with MUTEX:
                meta=load(p/'job.json')
                meta['config']=load(p/'config.json')
                save(p/'job.json',meta)
        if not code and action=='check':code=invoke(p,'comparisons.py')
        if not code and action=='run':
            def note(k):
                if ACTIVE['cancel']:raise InterruptedError()
                mark(p,'running',method=k,method_at=time.time(),timings=timings,can_view=True)
            def publish(rows):
                if ACTIVE['cancel']:raise InterruptedError()
                mark(p,'running',partial=rows,timings=timings)
            comparisons.run_controls(p,invoke,note,publish)
        dur=round(time.monotonic()-started,2)
        with MUTEX:
            if ACTIVE['cancel']:return
            if code:
                error=p/'error.txt'
                msg=error.read_text(encoding='utf-8',errors='replace') if error.exists() else (p/'analysis.log').read_bytes()[-1050:].decode('utf8','replace')
                raise ValueError(msg.strip() or f'Worker exited ({code})')
            needed=p/('report.json' if action=='check' else 'result.json')
            if not needed.stat().st_size:raise ValueError('没有生成结果。')
            if action=='check':
                estimation=timing.plan(p,load(p/'config.json'),load(p/'report.json'),dur)
                rep=load(p/'report.json')
                state=load(p/'job.json')
                launch_checked=state.get('autostart',False) and not rep.get('warnings') and not state['config'].get('controls')
                mark(p,'ready',check_seconds=dur,method=None,**estimation)
            else:
                info=load(p/'job.json')
                save(p/'timing.json',dict(estimate=info.get('plan'),method_seconds=timings,analysis_seconds=dur,check_seconds=info.get('check_seconds')))
                mark(p,'done',seconds=dur,method=None,timings=timings,has_compare=(p/'compare.json').exists())
    except InterruptedError:
        mark(p,'cancelled')
    except Exception as e:
        mark(p,'failed',error=str(e)[-2200:])
    finally:
        if action=='check' and (p/'input_plan.json').exists():
            shutil.rmtree(p/'raw',ignore_errors=True)
        with MUTEX:
            cancelled=ACTIVE['cancel']
            if cancelled:mark(p,'cancelled')
            ACTIVE=None
            if launch_checked and not cancelled:
                try:dispatch(p,'run')
                except Exception as exc:mark(p,'failed',error=str(exc)[:500])
def dispatch(p,action):
    global ACTIVE
    with MUTEX:
        if action=='cancel':
            if ACTIVE and ACTIVE['path']==p:
                ACTIVE['cancel']=True
                if ACTIVE.get('group'):ACTIVE['group'].cancel()
            return status(p)
        if ACTIVE:raise ValueError('已有分析正在执行，可在运行记录中查看。')
        j=status(p)
        if (action,j['stage']) not in [('check','created'),('run','ready')]:raise ValueError('该操作已执行或尚未通过预检。')
        plan={'plan':timing.probe(p)} if action=='check' else timing.plan(p,j['config'],j['report'])
        mark(p,'checking' if action=='check' else 'running',phase_at=time.time(),method_at=time.time(),method='check' if action=='check' else 'SpaAnno',**plan)
        ACTIVE=dict(path=p,cancel=False,proc=None)
        threading.Thread(target=work,args=(p,action),daemon=True).start()
        return status(p)
def pack(p,kind):
    dest=p/(kind+'.zip')
    if dest.exists():return dest
    with tempfile.NamedTemporaryFile(dir=p,delete=False) as z:tmp=Path(z.name)
    try:
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as file:
            for name in (INPUTS if kind=='inputs' else RESULTS):
                f=p/name
                if f.is_file() and not f.is_symlink():file.write(f,name)
            if kind=='results':
                for f in comparisons.files(p):file.write(f,f.relative_to(p))
        os.replace(tmp,dest)
    finally:tmp.unlink(missing_ok=True)
    return dest
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def respond(self,obj,code=200):
        data=json.dumps(obj,ensure_ascii=False,allow_nan=False).encode()
        self.send_response(code);self.send_header('Content-Type','application/json; charset=UTF-8')
        self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def end_headers(self):
        for h,v in [('Cache-Control','no-store'),('Referrer-Policy','no-referrer'),('X-Content-Type-Options','nosniff'),('X-Frame-Options','DENY'),('Content-Security-Policy',"default-src 'self'; img-src 'self' data: blob:; script-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")]:
            self.send_header(h,v)
        super().end_headers()
    def file(self,p):
        if not p.is_file() or p.is_symlink():raise ValueError('文件不可用。')
        mime={'.html':'text/html; charset=utf-8','.css':'text/css; charset=utf-8','.js':'text/javascript; charset=utf-8','.json':'application/json','.svg':'image/svg+xml','.zip':'application/zip'}.get(p.suffix,'application/octet-stream')
        with p.open('rb') as f:
            self.send_response(200);self.send_header('Content-Type',mime)
            self.send_header('Content-Length',str(p.stat().st_size))
            if p.suffix in ('.zip','.h5ad','.csv','.log'):self.send_header('Content-Disposition',"attachment; filename*=UTF-8''"+quote(p.name))
            self.end_headers();shutil.copyfileobj(f,self.wfile,1024*1024)
    def upload(self,p,name):
        n=int(self.headers['Content-Length'])
        if name not in INPUTS or n<=0 or n+32*1024**2>shutil.disk_usage(p).free:raise ValueError('文件为空、格式不支持或磁盘空间不足。')
        with MUTEX:
            if status(p)['stage']!='created':raise ValueError('该输入已锁定。')
            if (p/name).exists():raise ValueError('请新建分析。')
        with (p/name).open('xb') as f:
            while n:
                b=self.rfile.read(min(n,1024*1024))
                if not b:raise ValueError('文件传输中断。')
                f.write(b);n-=len(b)
        return self.respond({'ok':True})
    def route(self):
        path=urlsplit(self.path).path
        get=self.command=='GET'
        if self.headers.get('Host')!=HOST or self.headers.get('Origin',URL)!=URL or self.headers.get('Sec-Fetch-Site','same-origin') not in ('none','same-origin'):
            return self.respond({'error':'仅允许本机同源访问。'},403)
        if get and path in ('/','/ui/app.js','/ui/style.css','/ui/icon.svg','/ui/refine.html','/ui/refine.css','/ui/refine.js'):return self.file(HOME/('ui/index.html' if path=='/' else path[1:]))
        if not secrets.compare_digest(self.headers.get('X-SpaAnno',''),TOKEN):return self.respond({'error':'请从启动器重新打开本机页面。'},403)
        if path.startswith(('/api/refine','/refine/')):
            import refine_ui
            return refine_ui.route(self,path,WORK)
        if path=='/api/intake' and self.command=='POST':
            n=int(self.headers.get('content-length','0'))
            if not 0<n<=4*1024**2:raise ValueError('文件列表过大，请选择单个数据集。')
            return self.respond(POOL.new(json.loads(self.rfile.read(n))))
        batch=re.fullmatch(r'/intake/([0-9a-f]{24})/(scan|report|close|[0-9]{1,5})',path)
        if batch:
            k,action=batch.groups()
            if get and action=='report':return self.respond(POOL.report(k))
            if self.command=='PUT' and action.isdigit():
                POOL.upload(k,int(action),self.rfile,int(self.headers.get('Content-Length','0')))
                return self.respond({'ok':True})
            if self.command=='POST' and action in ('close','scan'):
                if action=='close':POOL.drop(k)
                else:POOL.scan(k)
                return self.respond({'ok':True})
            raise ValueError('无效的导入操作。')
        if path=='/api/active' and get:
            with MUTEX:active=status(ACTIVE['path']) if ACTIVE else {}
            return self.respond(active)
        if path=='/api/registry' and get:return self.respond(load(HOME/'catalog.json'))
        if path=='/api/methods' and get:return self.respond(comparisons.catalog())
        if path=='/api/references' and get:return self.respond(POOL.references())
        if path=='/api/history' and get:
            rows=[]
            for f in WORK.glob('*/job.json'):
                if valid_id(f.parent.name):
                    try:
                        with MUTEX:item=load(f)
                    except (ValueError,OSError):continue
                    if item['stage']!='created':
                        item['eta']=timing.progress(f.parent,item)
                        rows.append(item)
            return self.respond({'jobs':sorted(rows,key=lambda x:-x['updated']),'location':str(WORK)})
        if path=='/api/new' and self.command=='POST':
            n=int(self.headers.get('content-length','0'))
            if not 0<n<=1024*1024:raise ValueError('输入参数无效。')
            return self.respond(begin(json.loads(self.rfile.read(n))))
        parts=path.strip('/').split('/')
        if len(parts)==3 and parts[0]=='demo' and parts[1] in ('annotate','enhance','whole','transfer') and get:
            if parts[2]=='inputs.zip':return self.file((DEMO/'sections' if parts[1]=='transfer' else DEMO)/'inputs.zip')
            if parts[2] in ('result.json','report.json','results.zip','compare.json','fractions.csv','enhanced.csv'):return self.file(DEMO/parts[1]/parts[2])
        if len(parts)==3 and parts[0]=='job' and valid_id(parts[1]):
            p=WORK/parts[1];action=parts[2]
            if not (p/'job.json').exists() or p.is_symlink():raise ValueError('无此分析。')
            if self.command=='PUT':return self.upload(p,action)
            if self.command=='POST' and action in ('check','run','cancel'):return self.respond(dispatch(p,action))
            if get:
                if action=='status':return self.respond(status(p))
                if action=='analysis.log':return self.file(p/action)
                state=status(p)
                if state.get('can_view'):
                    if action=='snapshot':return self.respond(comparisons.partial(p,state.get('partial',[])))
                    if action in ('result.json','report.json','fractions.csv','enhanced.csv'):return self.file(p/action)
                if state['stage']=='done':
                    if action=='results.zip':return self.file(pack(p,'results'))
                    if action in RESULTS or action in ('compare.json','citations.txt'):return self.file(p/action)
        self.respond({'error':'找不到该项目。'},404)
    def do_GET(self):
        try:self.route()
        except (ConnectionError,BrokenPipeError):pass
        except Exception as ex:self.respond({'error':str(ex)[:1500]},400)
    do_POST=do_PUT=do_GET
if __name__=='__main__':
    opt=argparse.ArgumentParser()
    opt.add_argument('--no-browser',action='store_true');opt.add_argument('--port',type=int,default=0)
    opt.add_argument('--workdir',type=Path,default=Path.home()/'SpaAnno'/'runs')
    opt.add_argument('--session-file',type=Path)
    args=opt.parse_args();WORK=args.workdir.resolve();WORK.mkdir(parents=True,exist_ok=True)
    POOL=import_session.Pool(WORK)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    HOST='127.0.0.1:'+str(server.server_port);URL='http://'+HOST
    entry=URL+'/#'+TOKEN
    if args.session_file:args.session_file.write_text(entry,encoding='utf-8')
    print('SpaAnno  |  Local workspace\n'+entry+'\nResults: '+str(WORK)+'\nCtrl+C to exit',flush=True)
    if not args.no_browser:webbrowser.open(entry)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        with MUTEX:
            if ACTIVE:
                ACTIVE['cancel']=True
                if ACTIVE.get('group'):ACTIVE['group'].cancel()
                mark(ACTIVE['path'],'cancelled')
        POOL.expire(True)
        server.server_close()
