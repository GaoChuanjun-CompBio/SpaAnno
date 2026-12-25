"""STdGCN CPU adapter using separately verified Zenodo 12775443.
The runtime injects sparse graphs and streamed sampling and adds progress events.
Each sample is fitted on its own physical coordinates. No evaluation data.
"""
from control_io import *
from optional_sources import verified,activate
from pathlib import Path
import tempfile,importlib,anndata
from scipy.spatial import cKDTree
import torch
import sklearn.metrics
import sklearn.neighbors
from hashlib import sha256
import importlib
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity
import scanpy as sc
import torch

def top_neighbors(query, reference, k, block_size=256):
    """Apply the same torch topk to complete rows, keeping only k indices."""
    blocks = []
    for start in range(0, len(query), block_size):
        score = cosine_similarity(query[start:start+block_size], reference)
        blocks.append(torch.topk(torch.from_numpy(score), k=k, dim=1).indices.numpy())
    return np.vstack(blocks)

def directional_graph(neighbors, n_reference):
    n_query, k = neighbors.shape
    return sp.csr_matrix((np.ones(n_query*k), (np.repeat(np.arange(n_query), k), neighbors.ravel())),
                         shape=(n_query, n_reference))

def within_graph(adata, parms):
    assert (parms["find_neighbor_method"], parms["dist_method"], parms["PCA_dimensionality_reduction"]) == ("MNN", "cosine", False)
    expr = adata.copy()
    # The archived non-PCA branch calls sc.pp.scale twice.
    sc.pp.scale(expr, max_value=None, zero_center=True)
    sc.pp.scale(expr, max_value=None, zero_center=True)
    X = np.asarray(expr.X)
    directed = directional_graph(top_neighbors(X, X, parms["corr_dist_neighbors"]), len(X))
    return directed.multiply(directed.T) - sp.eye(len(X), format="csr")

def normalized_tensor(matrix):
    matrix = matrix.tocsr()
    matrix.eliminate_zeros()
    degree = np.asarray(matrix.sum(axis=1)).ravel()
    if np.any(degree <= 0) or not np.isfinite(degree).all():
        raise ValueError("Invalid degree in STdGCN graph")
    weight = sp.diags(np.sqrt(1 / degree))
    adj = (weight @ matrix @ weight).tocsr()
    adj.sort_indices()
    return torch.sparse_csr_tensor(torch.from_numpy(adj.indptr.astype(np.int64)),
                                   torch.from_numpy(adj.indices.astype(np.int64)), torch.from_numpy(adj.data),
                                   size=adj.shape)

def build_adjacencies(integrated, real, pseudo, inter, real_exp, pseudo_exp, spatial, intra_dist_adj):
    assert (inter["find_neighbor_method"], inter["dist_method"]) == ("MNN", "cosine")
    n, m = real.n_obs, pseudo.n_obs
    assert list(integrated["ST_type"].astype(str)) == ["real"]*n + ["pseudo"]*m
    left, right = integrated.iloc[:n, 3:].to_numpy(), integrated.iloc[n:, 3:].to_numpy()
    k = inter["corr_dist_neighbors"]
    cross = directional_graph(top_neighbors(left, right, k), m).multiply(
        directional_graph(top_neighbors(right, left, k), n).T)
    # Keep the small physical graph on the archived code path, including distance threshold and weights.
    physical = intra_dist_adj(real, link_method=spatial["link_method"],
                              space_dist_threshold=spatial["space_dist_threshold"])
    real_adj = within_graph(real, real_exp)
    pseudo_adj = within_graph(pseudo, pseudo_exp)
    exp = sp.bmat([[real_adj, cross], [cross.T, pseudo_adj]], format="csr")
    phys = sp.block_diag((sp.csr_matrix(np.asarray(physical)), sp.csr_matrix((m, m))), format="csr")
    eye = sp.eye(n + m, format="csr")
    return normalized_tensor(exp/60 + eye), normalized_tensor(phys/20 + eye)

def install(package_dir):
    """Replace the archived function's dense graph block in memory. Preserve its source files."""
    module = importlib.import_module("STdGCN.STdGCN")
    path = Path(package_dir)/"STdGCN.py"
    assert Path(module.__file__).resolve() == path.resolve()
    original = path.read_bytes()
    if sha256(original).hexdigest() != EXPECTED:
        raise ValueError("Unexpected STdGCN source; sparse switch has not been checked for this file")
    source = original.decode("utf-8-sig").replace("\r\n", "\n")
    start = source.index("    A_inter_exp =  inter_adj(")
    end = source.index("    ST_integration_batch_removed = data_integration", start)
    # These sizes are used downstream for the train and prediction ranges.
    patched = source[:start] + """    real_num = ST_adata_filter.shape[0]
    pseudo_num = pseudo_adata.shape[0]
    adj_exp, adj_sp = _exact_sparse_adjacencies(
        ST_integration, ST_adata_filter_norm, pseudo_adata_norm, inter_exp_adj_paras,
        real_intra_exp_adj_paras, pseudo_intra_exp_adj_paras, spatial_adj_paras, intra_dist_adj)
""" + source[end:]
    module.__dict__["_exact_sparse_adjacencies"] = build_adjacencies
    exec(compile(patched, str(path), "exec"), module.__dict__)
    return module.run_STdGCN

EXPECTED = '98d3324a9afc0251f3cbe509be2650e2d076afe082b55c460fa1abf040951e3e'
def draw_indices(sc_exp, spot_num, low, high, type_max):
    labels = sc_exp.obs["cell_type"]
    ordered = labels.value_counts().keys()
    members = {k: np.flatnonzero((labels == k).to_numpy()).tolist() for k in ordered}
    for _ in range(spot_num):
        count = random.randint(low, high)
        n_types = random.randint(1, type_max)
        while True:
            chosen = random.choices(ordered, k=n_types)
            if len(set(chosen)) == n_types:
                break
        yield [random.sample(members[k], 1)[0] for k in random.choices(chosen, k=count)]


def stream_pseudo(sc_exp, idx_to_word_celltype, spot_num, min_cell_number_in_spot,
                 max_cell_number_in_spot, max_cell_types_in_spot, generation_method, n_jobs):
    """Keep the archived random draws and aggregation, without holding AnnData objects per spot."""
    if n_jobs != 1 or generation_method != "celltype":
        raise ValueError("This adapter is checked for the single-worker celltype protocol")
    n_types = len(idx_to_word_celltype)
    totals = np.empty((spot_num, sc_exp.n_vars), dtype=float)
    numbers = np.zeros((spot_num, n_types), dtype=float)
    types = sc_exp.obs["cell_type_idx"].to_numpy()
    for i, cells in enumerate(draw_indices(sc_exp, spot_num, min_cell_number_in_spot,
                                           max_cell_number_in_spot, max_cell_types_in_spot)):
        totals[i] = sc_exp.X[cells].sum(axis=0)
        numbers[i] = np.bincount(types[cells], minlength=n_types)
    labels = [idx_to_word_celltype[i] for i in range(n_types)]
    idx = [str(i) for i in range(spot_num)]
    obs = pd.DataFrame(numbers / numbers.sum(axis=1, keepdims=True), columns=labels, index=idx)
    obs["cell_num"] = numbers.sum(axis=1)
    return anndata.AnnData(X=totals, obs=obs, var=pd.DataFrame(index=sc_exp.var_names.copy()))


def compatibility_check(sc_exp):
    """Check identical draws, count sums and fractions including within-spot repeated cells."""
    from STdGCN.utils import generate_a_spot
    state = random.getstate()
    random.seed(991)
    cap=min(4,sc_exp.obs.cell_type.nunique())
    manual = list(draw_indices(sc_exp, 128, 8, 12, cap))
    random.seed(991)
    repeats = 0
    for selected in manual:
        original = generate_a_spot(sc_exp, 8, 12, cap, "celltype")
        repeats += int(original.obs_names.has_duplicates)
        if (sc_exp.obs_names[selected].tolist() != original.obs_names.tolist()
                or not np.array_equal(sc_exp.X[selected].sum(axis=0), original.X.sum(axis=0))):
            raise ValueError("Pseudo-sampling parity failure")
        y = np.zeros(sc_exp.obs["cell_type"].nunique())
        for j in original.obs.index:
            y[original.obs.loc[j, "cell_type_idx"]] += 1
        if not np.array_equal(y, np.bincount(sc_exp.obs["cell_type_idx"].to_numpy()[selected], minlength=len(y))):
            raise ValueError("Pseudo-fraction parity failure")
    random.setstate(state)
    return {"seeds": [991], "spots": len(manual), "identical_cell_orders_counts_and_fractions": True,
            "spots_containing_repeated_cells": repeats}



def options(spots,ntypes):
    inter_corr_neighbors=min(20,spots)
    real_corr_neighbors=min(10,spots-1)
    pseudo_corr_neighbors=20
    find_marker_genes_paras = {
        "preprocess": True, "normalize": True, "log": True,
        "highly_variable_genes": False, "highly_variable_gene_num": None,
        "regress_out": False, "PCA_components": 30,
        "marker_gene_method": "logreg", "top_gene_per_type": 100,
        "filter_wilcoxon_marker_genes": True,
        "pvals_adj_threshold": 0.10, "log_fold_change_threshold": 1,
        "min_within_group_fraction_threshold": None,
        "max_between_group_fraction_threshold": None,
    }

    pseudo_spot_simulation_paras = {
        "spot_num": 30000,
        "min_cell_num_in_spot": 8,
        "max_cell_num_in_spot": 12,
        "generation_method": "celltype",
        "max_cell_types_in_spot": min(ntypes,4),
    }

    data_normalization_paras = {"normalize": True, "log": True, "scale": False}

    integration_for_adj_paras = {
        "batch_removal_method": None, "dim": 30,
        "dimensionality_reduction_method": "PCA", "scale": True,
    }

    inter_exp_adj_paras = {
        "find_neighbor_method": "MNN", "dist_method": "cosine",
        "corr_dist_neighbors": inter_corr_neighbors,
    }
    real_intra_exp_adj_paras = {
        "find_neighbor_method": "MNN", "dist_method": "cosine",
        "corr_dist_neighbors": real_corr_neighbors,
        "PCA_dimensionality_reduction": False, "dim": 50,
    }
    pseudo_intra_exp_adj_paras = {
        "find_neighbor_method": "MNN", "dist_method": "cosine",
        "corr_dist_neighbors": pseudo_corr_neighbors,
        "PCA_dimensionality_reduction": False, "dim": 50,
    }

    spatial_adj_paras = {"link_method": "soft", "space_dist_threshold": 2}

    integration_for_feature_paras = {
        "batch_removal_method": None,
        "dimensionality_reduction_method": None,
        "dim": 80, "scale": True,
    }

    GCN_paras = {
        "epoch_n": 3000,
        "dim": 80, "common_hid_layers_num": 1, "fcnn_hid_layers_num": 1,
        "dropout": 0, "learning_rate_SGD": 2e-1, "weight_decay_SGD": 3e-4,
        "momentum": 0.9, "dampening": 0, "nesterov": True,
        "early_stopping_patience": 20, "clip_grad_max_norm": 1,
        "print_loss_epoch_step": 100,
    }


    return {k:v for k,v in locals().items() if k.endswith('_paras')}

def run(j):
    if j.whole or j.method!='STdGCN' or j.xy is None:raise ValueError("STdGCN requires count matrices, coordinates and cell labels.")
    if len(j.codes)<3 or min(sum(j.labels==key) for key in j.codes)<10:raise ValueError("STdGCN requires at least three types with ten reference cells each.")
    j.meta['author_archive_sha256']=activate('STdGCN')
    j.meta['adaptation']='CPU, sparse CSR graph storage, streamed pseudo-spot generation checked against 128 native draws. Categorical labels, unique row IDs, bounded PCA, pandas and sklearn compatibility.'
    j.meta['preprocessing']['uses_coordinates_for_fit']=True
    torch.set_num_threads(1)
    sklearn.neighbors.DistanceMetric=sklearn.metrics.DistanceMetric
    if not hasattr(pd.DataFrame,'append'):pd.DataFrame.append=lambda a,b:pd.concat([a,b])
    if not hasattr(np,'round_'):np.round_=np.round
    f=install(verified('STdGCN')/'STdGCN')
    mod=f.__globals__
    raw_marker=mod['find_marker_genes']
    def select(data,*args,**kw):
        data.obs['cell_type']=pd.Categorical(data.obs.cell_type)
        return raw_marker(data,*args,**kw)
    mod['find_marker_genes']=select
    old_pca=sc.tl.pca
    def pca(data,*args,**kw):
        if kw.get('n_comps'):kw['n_comps']=min(kw['n_comps'],min(data.shape)-1)
        return old_pca(data,*args,**kw)
    sc.tl.pca=pca
    def sample(data,*args,**kwargs):
        j.progress(.02,'核对伪点位采样','Checking pseudo-spots')
        j.note['parity']=compatibility_check(data)
        return stream_pseudo(data,*args,**kwargs)
    mod['pseudo_spot_generation']=sample
    original=mod['conGCN_train']
    def train(*args,**kw):
        count=[0]
        def event(model,inp):
            count[0]+=1
            if count[0]==1 or count[0]%50==0:
                j.progress(.15+.83*count[0]/3000, f'训练 {count[0]}/3000，可能提前停止',f'Training {count[0]}/3000, early stopping enabled')
        hook=kw['model'].register_forward_pre_hook(event)
        try:
            result=original(*args,**kw)
            j.note['epochs']=len(result[1])
            return result
        finally:hook.remove()
    mod['conGCN_train']=train
    genes=np.asarray(j.genes);order=np.argsort(genes)
    rids=['R'+str(i) for i in range(len(j.labels))]
    for q in j.steps():
        seed()
        if q.shape[0]<28:raise ValueError("STdGCN requires at least 28 spots in each section.")
        xy=j.xy[j.rows];dist=cKDTree(xy).query(xy,k=2)[0][:,1]
        if not np.all(np.isfinite(dist)) or min(dist)<=0:raise ValueError("Check duplicated or missing coordinates.")
        scale=np.median(dist);xy=xy/scale
        with tempfile.TemporaryDirectory(prefix='stdgcn-') as work:
            folder=Path(work);ref=folder/'reference';target=folder/'target';out=folder/'out'
            for v in (ref,target,out):v.mkdir()
            gids=['G'+str(i) for i in range(len(order))];sids=['S'+str(i) for i in range(len(xy))]
            def dump_blocks(file,a,ids):
                with file.open('w',encoding='utf8',newline='') as fd:
                    for k in range(0,len(ids),512):
                        pd.DataFrame(dense(a[k:k+512,order]).astype('int64'),index=ids[k:k+512],columns=gids).to_csv(fd,sep='\t',header=k==0)
            dump_blocks(ref/'sc_data.tsv',j.r,rids)
            pd.DataFrame({'bio_celltype':j.labels},index=rids).to_csv(ref/'sc_label.tsv',sep='\t')
            dump_blocks(target/'ST_data.tsv',q,sids)
            pd.DataFrame(xy,index=sids,columns=['x','y']).to_csv(target/'coordinates.csv')
            params=options(len(xy),len(j.codes))
            f(paths={'sc_path':str(ref),'ST_path':str(target),'output_path':str(out)},**params,n_jobs=1,
              GCN_device='CPU',fraction_pie_plot=False,cell_type_distribution_plot=False,load_test_groundtruth=False)
            y=pd.read_csv(out/'predict_result.csv',index_col=0)
            if not y.index.is_unique or set(y.index)!=set(sids) or set(y.columns)!=set(j.codes):
                raise ValueError('STdGCN output axis mismatch.')
            j.note.update(settings=params,median_neighbor_distance=float(scale))
            z=y.loc[sids,j.codes].values;j.store(z,z)
            import matplotlib.pyplot as plt
            plt.close('all')
if __name__=='__main__':worker(run)
