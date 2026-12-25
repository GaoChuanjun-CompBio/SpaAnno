"""Native whole-gene adapters, CPU execution on the GUI input panel."""
from __future__ import annotations
from control_io import *
from optional_sources import activate,verified,DETAILS
import contextlib,gc
def git_commit(p):
    return dict(ENVI='138464fa177f',SpaIM='Zenodo 16684835',SPRITE='af5375a37d2d')[p.name]
REPOS_DIR=Path('.')


def estimate_percell_x(X: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Zero-leakage fit-gene library-ratio scaling of multi-cell grid X to single-cell R scale."""
    ref_mean_lib = max(float(R.sum(axis=1).mean()), 1.0e-6)
    spot_lib = X.sum(axis=1)
    est_cells = np.maximum(spot_lib / ref_mean_lib, 0.1)
    return X / est_cells[:, None]

def run_envi_unit(
    X: np.ndarray,
    R: np.ndarray,
    Yref: np.ndarray,
    xy: np.ndarray,
    sections: np.ndarray,
    train_genes: np.ndarray,
    test_genes: np.ndarray,
    *,
    training_steps: int = 16000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict]:
    import anndata as ad
    import jax
    import scenvi

    t0 = time.perf_counter()
    X_in = np.maximum(0.0, X).astype(np.float32)
    sc_X = np.maximum(0.0, np.hstack([R, Yref])).astype(np.float32)
    tr_names = train_genes.astype(str)
    te_names = test_genes.astype(str)
    all_genes = np.concatenate([tr_names, te_names])

    uniq_sec, sec_counts = np.unique(sections, return_counts=True)
    if len(uniq_sec) > 1 and int(sec_counts.min()) >= 3:
        batch_key = "batch"
        k_nearest = min(8, int(sec_counts.min()) - 1)
    else:
        batch_key = "NO_BATCH_COL"
        k_nearest = min(8, len(X_in) - 1)
    k_nearest = max(2, k_nearest)

    obs_sp = pd.DataFrame({"batch": sections.astype(str)}, index=[f"s{i}" for i in range(len(X_in))])
    st_ad = ad.AnnData(X=X_in, obs=obs_sp, var=pd.DataFrame(index=tr_names))
    st_ad.obsm["spatial"] = xy.astype(np.float32)

    sc_ad = ad.AnnData(
        X=sc_X,
        obs=pd.DataFrame(index=[f"c{i}" for i in range(len(sc_X))]),
        var=pd.DataFrame(index=all_genes),
    )

    num_cov = min(64, len(tr_names))
    model = scenvi.ENVI(
        spatial_data=st_ad,
        sc_data=sc_ad,
        spatial_key="spatial",
        batch_key=batch_key,
        k_nearest=k_nearest,
        num_cov_genes=num_cov,
        num_HVG=len(all_genes),
        sc_genes=list(all_genes),
        spatial_dist="pois",
        sc_dist="nb",
    )
    bs = min(128, len(X_in), len(sc_X))
    import scenvi._envi as impl
    class Meter:
        def __init__(self,n,**opts):self.n=n
        def __iter__(self):
            for t in range(self.n):
                if t%200==0:progress(t/self.n,f"训练 {t}/{self.n}",f"Training {t}/{self.n}")
                yield t
        def set_description(self,*args):pass
        def refresh(self):pass
    impl.trange=Meter
    model.train(training_steps=training_steps, batch_size=bs, key=jax.random.key(seed))
    model.impute_genes()
    imp_df = model.spatial_data.obsm["imputation"]
    if not imp_df.index.equals(obs_sp.index):raise ValueError("ENVI spot axis mismatch")
    pred = np.maximum(0.0, imp_df[te_names].to_numpy(dtype=np.float64))
    del model, st_ad, sc_ad
    jax.clear_caches()
    gc.collect()
    elapsed = round(time.perf_counter() - t0, 3)
    meta = {
        "method": "ENVI",
        "repo_commit": git_commit(REPOS_DIR / "ENVI"),
        "seed": seed,
        "training_steps": training_steps,
        "batch_size": int(bs),
        "k_nearest": int(k_nearest),
        "num_cov_genes": int(num_cov),
        "batch_key_used": batch_key,
        "spatial_dist": "pois",
        "sc_dist": "nb",
        "scale_x": False,
        "elapsed_sec": elapsed,
    }
    return pred, pred.copy(), meta

def run_spaim_unit(
    X: np.ndarray,
    R: np.ndarray,
    Yref: np.ndarray,
    *,
    epochs: int = 50,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict]:
    from types import SimpleNamespace
    from sklearn.cluster import KMeans
    import torch
    from src.model import ImputeModule as Native
    from src.utils import seed_everything
    # CPU tensor transfer. Reuse original architecture and optimizer.
    class ImputeModule(Native):
        def set_input(self,inputs,istrain=1):
            for key in (("scx","stx","sc_style","st_style") if istrain else ("scx","st_style")):
                setattr(self,key,inputs[key].detach().cpu())
    def Data_augmentation(x,y,style,times,zero_fraction):
        aug=[x]
        for i in range(times-1):
            mask=torch.rand(x.shape,device=x.device)<zero_fraction
            aug.append(torch.where(mask,torch.zeros_like(x),x))
        return torch.cat(aug),torch.cat([y]*times),torch.cat([style]*times)


    t0 = time.perf_counter()
    seed_everything(seed)
    st_log = np.log1p(np.maximum(0.0, X)).astype(np.float32)
    sc_train_log = np.log1p(np.maximum(0.0, R)).astype(np.float32)
    sc_test_log = np.log1p(np.maximum(0.0, Yref)).astype(np.float32)

    # Unsupervised reference clustering strictly on fit genes (zero eval-gene leakage)
    if len(R) >= 12:
        n_clusters = min(12, max(4, len(R) // 12))
        km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(sc_train_log)
        labs = km.labels_
        uniq_labs = np.unique(labs)
        sc_tr_agg = np.vstack([sc_train_log[labs == c].mean(0) for c in uniq_labs]).astype(np.float32)
        sc_te_agg = np.vstack([sc_test_log[labs == c].mean(0) for c in uniq_labs]).astype(np.float32)
    else:
        uniq_labs = np.arange(len(R))
        sc_tr_agg = sc_train_log
        sc_te_agg = sc_test_log

    seq_train = torch.from_numpy(sc_tr_agg.T)  # (n_train, sc_dim)
    spa_train = torch.from_numpy(st_log.T)     # (n_train, st_dim)
    seq_test = torch.from_numpy(sc_te_agg.T)   # (n_test, sc_dim)

    opt = SimpleNamespace(
        sc_dim=int(seq_train.shape[1]),
        st_dim=int(spa_train.shape[1]),
        style_dim=1,
        model_layers=[256, 512],
        lr=1e-3,
        beta1=0.9,
        beta2=0.999,
        parallel=0,
        gpu=0,
        batch_size=500,
        epochs=epochs,
        seed=seed,
    )
    model = ImputeModule(opt).cpu()
    n_train = seq_train.shape[0]
    gen = torch.Generator().manual_seed(seed)

    for epoch in range(epochs):
        if epoch%5==0: progress(epoch/epochs, f"训练 {epoch}/{epochs}",f"Training {epoch}/{epochs}")
        perm = torch.randperm(n_train, generator=gen)
        for start in range(0, n_train, opt.batch_size):
            idx = perm[start : start + opt.batch_size]
            st_style = torch.ones((len(idx), 1), dtype=torch.float32)
            sc_style = torch.zeros((len(idx), 1), dtype=torch.float32)
            seq_aug, spa_aug, st_style_aug = Data_augmentation(
                seq_train[idx], spa_train[idx], st_style, times=4, zero_fraction=0.5
            )
            model.set_input(
                {"scx": seq_aug, "stx": spa_aug, "sc_style": sc_style, "st_style": st_style_aug},
                istrain=1,
            )
            model.update_parameters()

    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, seq_test.shape[0], opt.batch_size):
            sb = seq_test[start : start + opt.batch_size]
            st_style = torch.ones((len(sb), 1), dtype=torch.float32)
            model.set_input({"scx": sb, "st_style": st_style}, istrain=0)
            preds.append(model.inference()["st_fake"].detach().cpu().numpy())

    native = np.maximum(0.0, np.concatenate(preds, axis=0).T).astype(np.float64)
    # Zero-leakage per-gene reference mean alignment (molecules/cell):
    # SpaIM's cosine_similarity loss is scale-invariant per gene; scaling each predicted
    # positive spatial profile to Yref[:, g].mean() preserves Spearman rho bit-for-bit
    # while restoring single-cell molecules/cell amplitude without touching test truth.
    ref_mean = np.maximum(0.0, Yref).mean(axis=0)
    nat_mean = native.mean(axis=0)
    if ((nat_mean<=1.e-12)&(ref_mean>1.e-12)).any():
        raise ValueError("SpaIM returned a zero spatial profile for a positive reference target.")
    percell = np.where(
        nat_mean[None, :] > 1.0e-12,
        native * (ref_mean / np.maximum(nat_mean, 1.0e-12))[None, :],
        ref_mean[None, :],
    )
    percell = np.maximum(0.0, percell)
    elapsed = round(time.perf_counter() - t0, 3)
    meta = {
        "method": "SpaIM",
        "repo_commit": git_commit(REPOS_DIR / "SpaIM"),
        "seed": seed,
        "epochs": epochs,
        "batch_size": 500,
        "lr": 1e-3,
        "model_layers": [256, 512],
        "n_ref_clusters": int(len(uniq_labs)),
        "percell_alignment": "Yref_gene_mean_linear_zero_leakage",
        "elapsed_sec": elapsed,
    }
    return percell, native, meta

def _safe_scaling_update(E, Et1, conf_bool, scale):
    """Exact SPRITE scaling_update with safe zero-division handling (0/0 -> 0)."""
    if scale == "auto":
        E_conf = E[:, conf_bool]
        l1_conf = np.mean(np.abs(E_conf), axis=1)
        l1_pred = np.mean(np.abs(Et1), axis=1)
        ratio = np.divide(l1_pred, l1_conf, out=np.ones_like(l1_pred), where=(l1_conf > 1e-12) & (l1_pred > 1e-12))
        return np.where(l1_pred[:, None] > 1e-12, Et1 / ratio[:, None], 0.0)
    elif scale == "auto_gene":
        E_conf = E[conf_bool, :]
        l1_conf = np.mean(np.abs(E_conf), axis=0)
        l1_pred = np.mean(np.abs(Et1), axis=0)
        ratio = np.divide(l1_pred, l1_conf, out=np.ones_like(l1_pred), where=(l1_conf > 1e-12) & (l1_pred > 1e-12))
        return np.where(l1_pred[None, :] > 1e-12, Et1 / ratio[None, :], 0.0)
    raise ValueError(f"Unknown scale: {scale}")

def run_sprite_unit(
    X: np.ndarray,
    R: np.ndarray,
    Yref: np.ndarray,
    xy: np.ndarray,
    sections: np.ndarray,
    train_genes: np.ndarray,
    test_genes: np.ndarray,
    *,
    n_folds: int = 10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict]:


    import anndata as ad
    import scipy.stats as st_stats
    from sklearn.decomposition import PCA
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler, normalize
    from sprite.SpaGE.principal_vectors import PVComputation
    # Only the reinforcement and smoothing functions are used. Our supplied graph
    # does not call the optional Squidpy graph constructors.
    import types
    location=verified("SPRITE")/"sprite"/"sprite.py"
    spr_mod=types.ModuleType("sprite_cpu")
    source=location.read_text(encoding="utf8").replace("import squidpy as sq","")
    exec(compile(source,str(location),"exec"),spr_mod.__dict__)

    spr_mod.scaling_update = _safe_scaling_update

    t0 = time.perf_counter()
    n_spots, n_fit = X.shape
    n_ref = R.shape[0]
    r_all_lib = R.sum(axis=1) + Yref.sum(axis=1)

    def _spage_proj(X_sub: np.ndarray, R_sub: np.ndarray, Y_proj: np.ndarray) -> np.ndarray:
        spot_lib = X_sub.sum(axis=1)
        med_lib = float(np.median(spot_lib))
        sp_norm = np.log((X_sub / np.maximum(spot_lib[:, None], 1.0)) * med_lib + 1.0)
        r_cpm = np.log((R_sub / np.maximum(r_all_lib[:, None], 1.0)) * 1e6 + 1.0)
        good = (sp_norm.std(0) > 1e-12) & (r_cpm.std(0) > 1e-12)
        n_good = int(good.sum())
        n_pv = min(50, n_good - 1, n_ref - 1, n_spots - 1)
        if n_pv < 2:
            raise ValueError("Too few nonconstant genes in a SPRITE confidence fold.")
        rna_z = st_stats.zscore(r_cpm[:, good], axis=0)
        sp_z = st_stats.zscore(sp_norm[:, good], axis=0)
        np.random.seed(seed)
        pv = PVComputation(n_factors=n_pv, n_pv=n_pv, dim_reduction="pca", dim_reduction_target="pca")
        pv.fit(rna_z, sp_z)
        cos_diag = np.diag(pv.cosine_similarity_matrix_)
        eff_pv = max(1, int(np.sum(cos_diag > 0.3)))
        S_pv = pv.source_components_.T[:, :eff_pv]
        k_nn = min(50, n_ref)
        nn = NearestNeighbors(n_neighbors=k_nn, metric="cosine").fit(rna_z @ S_pv)
        dists, inds = nn.kneighbors(sp_z @ S_pv)
        W = np.zeros((n_spots, n_ref), dtype=np.float64)
        for i in range(n_spots):
            keep = dists[i] < 1.0
            dk, ik = dists[i][keep], inds[i][keep]
            if len(ik) >= 2 and dk.sum() > 0:
                W[i, ik] = (1.0 - dk / dk.sum()) / (len(ik) - 1.0)
            elif len(ik) == 1:
                W[i, ik] = 1.0
            else:
                W[i, inds[i]] = 1.0 / len(inds[i])
        return W @ Y_proj

    # 1. Target genes predicted using all fit genes (exact Fig. 4 SpaGE percell baseline)
    pred_eval_init = _spage_proj(X, R, Yref)

    # 2. Out-of-fold predictions for confidence (fit) genes (official SPRITE 10-fold CV)
    rng = np.random.default_rng(444)
    perm = rng.permutation(n_fit)
    k_folds = min(n_folds, max(2, n_fit // 5))
    folds = np.array_split(perm, k_folds)
    pred_fit_oof = np.zeros((n_spots, n_fit), dtype=np.float64)
    for fold in folds:
        keep_mask = np.ones(n_fit, dtype=bool)
        keep_mask[fold] = False
        pred_fit_oof[:, fold] = _spage_proj(X[:, keep_mask], R[:, keep_mask], R[:, fold])

    # 3. Official SPRITE Reinforce + Smooth
    Y_fit_est = estimate_percell_x(X, R)
    tr_names = list(train_genes.astype(str))
    te_names = list(test_genes.astype(str))
    all_cols = te_names + tr_names
    pred_df = pd.DataFrame(
        np.hstack([pred_eval_init, pred_fit_oof]),
        index=[f"s{i}" for i in range(n_spots)],
        columns=all_cols,
    )
    adata = ad.AnnData(
        X=Y_fit_est.astype(np.float64),
        obs=pd.DataFrame(index=pred_df.index),
        var=pd.DataFrame(index=tr_names),
    )
    adata.obsm["spage_predicted_expression"] = pred_df
    adata.uns["conf_genes_used"] = tr_names
    adata.uns["target_genes_used"] = te_names

    # Per-section fixed_radius spatial graph + PCA-5 cosine edge weights (exact SPRITE spec)
    S_sp = np.zeros((n_spots, n_spots), dtype=np.float64)
    uniq_sec, sec_counts = np.unique(sections, return_counts=True)
    use_sec = sections if int(sec_counts.min()) >= 3 else np.zeros(n_spots, dtype=int)
    for sec in np.unique(use_sec):
        idx = np.flatnonzero(use_sec == sec)
        if len(idx) <= 1:
            S_sp[idx, idx] = 1.0
            continue
        k_s = min(20, len(idx) - 1)
        nn_s = NearestNeighbors(n_neighbors=k_s + 1).fit(xy[idx])
        dists_s, nbrs_s = nn_s.kneighbors(xy[idx])
        pos_d = dists_s[:, 1:].ravel()
        pos_d = pos_d[pos_d > 0]
        rad = (
            np.percentile(pos_d, 75) + 1.5 * (np.percentile(pos_d, 75) - np.percentile(pos_d, 25))
            if len(pos_d)
            else np.inf
        )
        A = np.zeros((len(idx), len(idx)), dtype=np.float64)
        for loc_i in range(len(idx)):
            A[loc_i, loc_i] = 1.0
            for j_pos in range(1, k_s + 1):
                if dists_s[loc_i, j_pos] <= rad:
                    A[loc_i, nbrs_s[loc_i, j_pos]] = 1.0
        n_pc = min(5, len(idx) - 1, Y_fit_est.shape[1])
        X_sec = Y_fit_est[idx]
        if n_pc >= 1 and np.std(X_sec) > 1e-12:
            pcs = PCA(n_components=n_pc, svd_solver="full").fit_transform(StandardScaler().fit_transform(X_sec))
            cos_sim = cosine_similarity(pcs)
            A = A * cos_sim
            A[A < 0] = 0.0
        S_loc = normalize(A, norm="l1", axis=1)
        S_sp[np.ix_(idx, idx)] = S_loc
    adata.obsp["S"] = S_sp

    alpha_grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    # Silence verbose prints from SPRITE internals inside workers
    old_stdout = sys.stdout
    try:
        sys.stdout = open(os.devnull, "w")
        spr_mod.reinforce_gene(
            adata,
            predicted="spage_predicted_expression",
            update_method="joint",
            alpha=alpha_grid,
            max_iter=100,
            tol=1e-3,
            scale="auto_gene",
            correlation_threshold="auto",
            optimization_metric="MAE",
            cv=5,
        )
        reinf_key = "reinforced_gene_joint_spage_predicted_expression"
        spr_mod.smooth(
            adata,
            predicted=reinf_key,
            update_method="joint",
            alpha=alpha_grid,
            max_iter=100,
            tol=1e-3,
            optimization_metric="Ensemble",
        )
    finally:
        sys.stdout.close()
        sys.stdout = old_stdout

    sm_key = "smoothed_" + reinf_key
    if not adata.obsm[sm_key].index.equals(pred_df.index):raise ValueError("SPRITE spot axis mismatch")
    raw_out = adata.obsm[sm_key][te_names].to_numpy(dtype=np.float64)
    if not np.isfinite(raw_out).all():raise ValueError("Non-finite SPRITE predictions.")
    percell = np.maximum(0.0, raw_out)
    elapsed = round(time.perf_counter() - t0, 3)
    meta = {
        "method": "SPRITE",
        "repo_commit": git_commit(REPOS_DIR / "SPRITE"),
        "seed": seed,
        "base_method": "SpaGE_percell",
        "n_folds_conf": int(k_folds),
        "reinforce_scale": "auto_gene",
        "smooth_metric": "Ensemble",
        "alpha_grid": alpha_grid,
        "elapsed_sec": elapsed,
    }
    return percell, raw_out, meta
def run(j):
    global progress
    if not j.whole:raise ValueError("Whole-gene prediction only")
    method={'SpaIM':'SpaIM','ENVI':'ENVI','SpaGE_SPRITE':'SPRITE'}[j.method]
    j.meta.update(author_archive_sha256=activate(method),adapter="Projection only, training genes and reference cells shared with SpaAnno")
    progress=j.progress
    if method=='SpaIM':
        import torch
        torch.set_num_threads(1)
        j.meta['adaptation']='CPU tensors for the original network; local training loop and reference-gene mean scale'
    if method=='SPRITE':
        j.meta['adaptation']='SpaGE + SPRITE. Graph supplied per section; no Squidpy graph calls. Zero-denominator protections.'
    for q in j.steps():
        seed()
        a=(dense(q).astype(float),dense(j.r).astype(float),j.y)
        b=(j.xy[j.rows],j.sections[j.rows],np.array(j.genes),np.array(j.names))
        if method=='SpaIM':pred,native,meta=run_spaim_unit(*a)
        elif method=='ENVI':pred,native,meta=run_envi_unit(*a,*b)
        else:
            if len(j.labels)<50 or len(j.rows)<10 or len(j.genes)<10:raise ValueError("SpaGE + SPRITE requires 50 reference cells, 10 spots and 10 fit genes.")
            pred,native,meta=run_sprite_unit(*a,*b)
        j.note.update(meta)
        j.store(pred,native)
if __name__=='__main__':worker(run)
