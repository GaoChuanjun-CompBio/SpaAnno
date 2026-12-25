"""Native optional Python workers. No test labels, early stopping on model diagnostics only."""
from control_io import *
def tangram(j,ref,q):
    import tangram as tg
    if version('tangram-sc')!='1.0.4':raise RuntimeError('Install tangram-sc==1.0.4')
    mode='cells' if j.whole and ref.n_obs<=4000 else 'clusters'
    epochs=500 if j.whole else 1000
    if j.whole:
        import scanpy as sc
        # Both the alignment and the normalization use non-target genes only.
        for a in (ref,q):
            sc.pp.normalize_total(a,target_sum=1e4);sc.pp.log1p(a)
    if mode=='cells' and ref.n_obs*q.n_obs>100_000_000:raise ValueError('Tangram 的细胞×点位矩阵过大，请按切片分别处理。')
    tg.pp_adatas(ref,q,genes=list(ref.var_names))
    if len(ref.uns.get('training_genes',[]))<3:raise ValueError('Tangram 需要至少 3 个可用基因。')
    j.note.update(mode=mode,epochs=epochs,genes=list(ref.uns['training_genes']),density_prior='rna_count_based',learning_rate=.1,
                  normalization='log1p CP10K on training genes' if j.whole else 'raw counts')
    j.progress(.08,'正在拟合映射权重','Fitting map')
    m=tg.map_cells_to_space(ref,q,mode=mode,cluster_label='cell_type' if mode=='clusters' else None,
                            density_prior='rna_count_based',num_epochs=epochs,learning_rate=.1,device='cpu',random_state=42,verbose=False)
    if not j.whole:
        tg.project_cell_annotations(m,q,annotation='cell_type')
        v=q.obsm['tangram_ct_pred'].loc[q.obs_names,j.codes].to_numpy()
        j.store(v,v);return
    w=dense(m.X).astype(float)
    if mode=='cells':
        y=j.y[ref.obs_names.get_indexer(m.obs_names)]
        if set(m.obs_names)!=set(ref.obs_names):raise ValueError('Tangram 参考细胞不齐。')
    else:
        codes=m.obs.cell_type.astype(str).to_numpy()
        if set(codes)!=set(j.codes):raise ValueError('Tangram 未覆盖全部类型。')
        w*=np.asarray([sum(j.labels==a) for a in codes])[:,None]
        y=np.vstack([j.y[j.labels==a].mean(0) for a in codes])
    if (w.sum(0)<=1e-12).any():raise ValueError('Tangram 有点位的映射总权重为零。')
    j.note.update(projection='column-normalized cell weights x raw target counts')
    j.store((w/w.sum(0)).T@y)
def bayes(j,ref,q):
    import scvi,torch,pyro
    from lightning.pytorch.callbacks import Callback
    if version('scvi-tools')!='1.4.0.post1':raise ValueError('Requires scvi-tools 1.4.0.post1')
    scvi.settings.seed=42;scvi.settings.dl_num_workers=0
    pyro.clear_param_store();seed()
    class Steps(Callback):
        def __init__(self,n,reference=False):
            self.n=n;self.reference=reference;self.completed=0
        def on_train_epoch_end(self,trainer,pl_module):
            i=self.completed=int(trainer.current_epoch)+1
            if i==1 or i%max(5,self.n//200)==0 or i==self.n:
                zh='参考训练' if self.reference else '空间训练'
                en='Reference training' if self.reference else 'Spatial training'
                j.progress(.01+.09*i/self.n if self.reference else .12+.87*i/self.n, f'{zh} {i}/{self.n}',f'{en} {i}/{self.n}')
    common=dict(accelerator='cpu',train_size=1.,enable_progress_bar=False,enable_checkpointing=False,logger=False,
                default_root_dir=str(j.path/'training'))
    red=Steps(250,True)
    if j.method=='DestVI':
        from scvi.model import CondSCVI,DestVI
        import scanpy as sc
        ref.layers['counts']=ref.X.copy()
        if ref.n_vars>2000:
            sc.pp.highly_variable_genes(ref,layer='counts',flavor='seurat_v3',n_top_genes=2000,subset=True)
        q=q[:,ref.var_names].copy();q.layers['counts']=q.X.copy()
        if np.min(np.asarray(q.X.sum(1)))<=0:raise ValueError('DestVI 按参考细胞选基因后出现总计数为 0 的点。')
        CondSCVI.setup_anndata(ref,layer='counts',labels_key='cell_type')
        base=CondSCVI(ref,weight_obs=True)
        base.train(max_epochs=250,batch_size=128,lr=.001,callbacks=[red],early_stopping=False,devices=1,**common)
        if red.completed!=250:raise RuntimeError('Reference training incomplete')
        DestVI.setup_anndata(q,layer='counts')
        spatial=DestVI.from_rna_model(q,base,vamp_prior_p=15)
        blue=Steps(2500)
        spatial.train(max_epochs=2500,batch_size=128,lr=.003,n_epochs_kl_warmup=200,callbacks=[blue],early_stopping=False,devices=1,**common)
        if blue.completed!=2500:raise RuntimeError('Spatial training incomplete')
        prop=spatial.get_proportions()
        j.note.update(reference_epochs=red.completed,epochs=blue.completed,genes=list(ref.var_names),n_epochs_kl_warmup=200,
                      weight_obs=True,vamp_prior_p=15,learning_rates=[.001,.003],batch_size=128)
        j.store(prop.loc[q.obs_names,j.codes].to_numpy());return
    if j.method!='Cell2location' or version('cell2location')!='0.1.5' or version('pyro-ppl')!='1.9.1':raise ValueError('Requires cell2location 0.1.5 and pyro-ppl 1.9.1')
    from cell2location.models import RegressionModel,Cell2location
    RegressionModel.setup_anndata(ref,labels_key='cell_type')
    base=RegressionModel(ref)
    base.train(max_epochs=250,batch_size=2500,lr=.002,device='auto',callbacks=[red],**common)
    if red.completed!=250:raise RuntimeError('Incomplete RegressionModel')
    j.progress(.105,'估计各类型参考表达谱','Estimating signatures')
    ref=base.export_posterior(ref,add_to_varm=['means'],sample_kwargs={
        'num_samples':1000,'batch_size':2500,'accelerator':'cpu','device':'auto',
        'return_sites':['per_cluster_mu_fg','detection_y_c'],'summary_fun':{'post_sample_means':np.mean},'show_progress':False})
    keys=['means_per_cluster_mu_fg_'+a for a in j.codes]
    signature=ref.varm.get('means_per_cluster_mu_fg',ref.var).loc[ref.var_names,keys].copy()
    signature.columns=j.codes
    if not np.isfinite(signature.to_numpy()).all():raise ValueError('Nonfinite signature')
    del base
    pyro.clear_param_store();seed()
    Cell2location.setup_anndata(q)
    n_cells=float(j.c.get('expected_cells',30))
    model=Cell2location(q,cell_state_df=signature,N_cells_per_location=n_cells,detection_alpha=200)
    def posterior():
        with torch.no_grad():v=np.asarray(model.posterior_quantile(q=.05,accelerator='cpu',device='auto')['w_sf']).reshape(q.n_obs,-1)
        if not np.isfinite(v).all() or (v<0).any() or (v.sum(1)<=0).any():raise ValueError('Cell2location 返回无效丰度。')
        return v
    class Stable(Steps):
        def __init__(self):
            super().__init__(30000);self.prev=None;self.streak=0;self.series=[];self.converged=False
        def on_train_epoch_end(self,trainer,pl_module):
            super().on_train_epoch_end(trainer,pl_module)
            if self.completed%500:return
            v=posterior();model.module.train();w=v/v.sum(1,keepdims=True)
            tv=float(np.abs(w-self.prev).sum(1).mean()/2) if self.prev is not None else None
            self.series.append(tv);self.prev=w.copy()
            self.streak=self.streak+1 if tv is not None and tv<=.005 else 0
            if self.completed>=3000 and self.streak>=3:
                self.converged=True;trainer.should_stop=True
    blue=Stable()
    model.train(max_epochs=30000,lr=.002,batch_size=None,device='auto',callbacks=[blue],**common)
    if not blue.converged and blue.completed!=30000:raise RuntimeError('Incomplete Cell2location')
    v=posterior()
    j.note.update(reference_epochs=red.completed,expected_cells=n_cells,detection_alpha=200,
                  epochs=blue.completed,limit=30000,lr=.002,posterior='q05',posterior_samples=1000,
                  converged=blue.converged,stability_tv_per_500_epochs=blue.series,threshold=.005)
    j.store(v,v)

def run(j):
    import anndata as ad,torch
    torch.set_num_threads(1)
    for x in j.steps():
        seed()
        g=pd.Index(j.genes)
        ref=ad.AnnData(j.r.astype(np.float32),obs=pd.DataFrame({'cell_type':pd.Categorical(j.labels,categories=j.codes)},
                    index=['ref'+str(i) for i in range(len(j.labels))]),var=pd.DataFrame(index=g))
        q=ad.AnnData(x.astype(np.float32),obs=pd.DataFrame(index=['spot'+str(i) for i in range(x.shape[0])]),var=pd.DataFrame(index=g))
        if j.method=='Tangram':tangram(j,ref,q)
        elif j.method in ('Cell2location','DestVI') and not j.whole:bayes(j,ref,q)
        else:raise ValueError('不支持的任务。')
if __name__=='__main__':worker(run)
