"""Private temporary cache for locally selected folders. No API accepts a local path."""
import os,re,sys,shutil,subprocess,threading,secrets,tempfile,time,json
from pathlib import Path
import bundle_reader as br
from worker_group import Group
from contextlib import contextmanager

class Pool:
    def __init__(self,work):
        self.work=work;self.batches={};self.guard=threading.RLock()
    def _reference(self,folder):
        """Offer only this user's completed local snapshots. Paths never come from an API."""
        try:
            if not re.fullmatch('[0-9a-f]{24}',folder.name):return
            if folder.is_symlink() or folder.resolve().parent!=self.work.resolve():return
            for name in ('job.json','report.json','reference.h5ad'):
                f=folder/name
                if not f.is_file() or f.is_symlink() or f.resolve().parent!=folder.resolve():return
            job=br.load(folder/'job.json')
            if job['stage']!='done' or job.get('demo') or job.get('id')!=folder.name:return
            report=br.load(folder/'report.json')
            species=report.get('preprocessing',{}).get('reference',{}).get('species','unknown')
            return dict(id='saved_'+folder.name,name=str(job['title'])[:90],time=float(job['updated']),
                        species=species if species in ('human','mouse','rat','other') else '',
                        cells=int(report['cells']),types=len(report['types']),kind='h5ad',fields=['cell_type'],
                        layers=['X'],obsm=[],gene_keys=[],saved=True)
        except (OSError,ValueError,TypeError,KeyError,AttributeError):return
    def references(self):
        rows=(self._reference(x) for x in self.work.iterdir())
        return sorted((r for r in rows if r),key=lambda v:-v['time'])[:100]
    def new(self,entries):
        br.require(isinstance(entries,list) and 0<len(entries)<=br.MAX_FILES,'请按实验选择文件，每批最多 4096 项。')
        files=[];total=0
        for e in entries:
            name=br.virtual(e['name'])
            size=e['size']
            br.require(type(size)==int and size>0,'文件不能为空。')
            if not br.allowed(name):continue
            total+=size
            files.append({'name':name,'size':size,'source':len(files)})
        br.require(0<total<=br.MAX_EXPANDED,'请选择包含矩阵或表格的文件夹，单批最多 32 GiB。')
        br.require(shutil.disk_usage(self.work).free>total+512*1024**2,'磁盘空间不足，无法创建临时副本。')
        with self.guard:
            self.expire()
            br.require(len(self.batches)<8,'当前暂存较多，请关闭未使用的导入窗口或重启工作台。')
            k=secrets.token_hex(12)
            p=Path(tempfile.mkdtemp(dir=self.work,prefix='.intake-'))
            br.save(p/'upload.json',files)
            self.batches[k]=dict(p=p,state='input',updated=time.time(),files=files)
        return dict(key=k,files=[x['name'] for x in files])
    def get(self,k):
        with self.guard:
            b=self.batches.get(k)
            br.require(b is not None,'暂存已结束，请重新选择文件。')
            b['updated']=time.time()
            return b
    def upload(self,k,index,reader,n):
        with self.guard:
            b=self.get(k)
            br.require(b['state']=='input' and 0<=index<len(b['files']) and n==b['files'][index]['size'],'文件列表发生改变，请重新选择。')
            b['state']='upload'
        try:
            with (b['p']/f'in{index}').open('xb') as f:
                while n:
                    buf=reader.read(min(n,2**20))
                    br.require(buf,'未能读完文件。')
                    f.write(buf);n-=len(buf)
        finally:
            with self.guard:b['state']='input'
    def scan(self,k):
        with self.guard:
            b=self.get(k)
            br.require(b['state']=='input' and all((b['p']/f'in{i}').exists() for i in range(len(b['files']))),'请先完成本地文件读取。')
            cmd=[sys.executable,'-B',str(Path(__file__).with_name('bundle_reader.py')),str(b['p'])]
            proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),start_new_session=os.name!='nt')
            b.update(state='scanning',proc=proc,group=Group(proc))
    def report(self,k):
        with self.guard:
            b=self.get(k)
            if b['state']=='scanning' and b['proc'].poll() is not None:
                b.pop('group').close()
                b['state']='scanned'
            if b['state']!='scanned':return dict(busy=True)
            f=b['p']/'scan.json'
            return br.load(f) if f.is_file() else {'error':'识别未完成。请检查文件或内存。'}
    def drop(self,k):
        with self.guard:
            b=self.batches.get(k)
            if not b or b['state']=='upload':return
            if 'group' in b:
                if b['proc'].poll() is None:b['group'].cancel()
                b['proc'].wait(timeout=10);b['group'].close()
            root=b['p']
            if root.resolve().parent==self.work.resolve() and root.name.startswith('.intake-'):
                shutil.rmtree(root,ignore_errors=True)
            del self.batches[k]
    def expire(self,all_batches=False):
        with self.guard:
            for k,b in list(self.batches.items()):
                if all_batches or time.time()-b['updated']>3600:self.drop(k)
    def stage(self,p,options):
        with self.guard:
            b=self.get(options.get('key'));data=self.report(options['key'])
            br.require('matrices' in data,'请先识别输入。')
            root=b['p'];index={x['id']:x for x in br.load(root/'index.json')}
            mats={x['id']:x for x in data['matrices']}
            tables={t['id']:t for t in data['tables']}
            keys=('reference','query')
            past=options.get('reference')
            if isinstance(past,str) and re.fullmatch('saved_[0-9a-f]{24}',past):
                folder=self.work/past[6:]
                memo=self._reference(folder)
                br.require(memo and not options.get('labels'),'历史参考必须来自本机已完成的任务，不能另配标签。')
                f=folder/'reference.h5ad'
                index['past']=dict(name='saved/reference.h5ad',size=f.stat().st_size)
                mats[past]=dict(id='past',name='saved/reference.h5ad',kind='h5ad',files=['past'],saved=True,prior_species=memo['species'])
            refs=[options.get(k) for k in keys]
            br.require(not str(options.get('query','')).startswith('saved_') and all(x in mats for x in refs) and refs[0]!=refs[1],'请选择不同的参考与空间矩阵。')
            picked={k:mats[options[k]] for k in keys}
            br.require(options.get('trust_rds') is True or not any(m['kind']=='RDS' for m in picked.values()),'RDS 只允许来自可信来源，请先确认。')
            ids=set(sum((m['files'] for m in picked.values()),[]))
            for key in ['labels','coords']:
                t=options.get(key)
                if t:
                    br.require(t in tables and t not in ids,'标注或坐标表选择无效。')
                    ids.add(t)
            raw=p/'raw';raw.mkdir()
            selected={}
            for x in sorted(ids):
                row=index[x]
                target=raw/x;src=(folder/'reference.h5ad') if x=='past' else root/row['disk']
                try:os.link(src,target)
                except OSError:shutil.copyfile(src,target)
                selected[x]=dict(name=row['name'],size=row['size'])
            fields=['ref_species','query_species','same_species','align_case','labels','coords','label','section','donor','cells','xy','ref_xy','ref_x','ref_y','x','y','ref_axis','query_axis','ref_layer','query_layer','ref_orientation','query_orientation','grid','grid_width','min_grid','ref_umi','query_umi','ref_genes','query_genes','ref_mito','query_mito','min_ref_cells','ref_assay','query_assay','drop_empty','allow_missing','ref_id','query_id','auto_genes','trust_rds']
            opts={k:options[k] for k in fields if k in options}
            for k,v in opts.items():
                br.require(isinstance(v,(str,int,float,bool)) and len(str(v))<=260 and str(v).isprintable(),'导入选项无效。')
            br.save(p/'input_plan.json',dict(sources=selected,matrices=picked,options=opts))
