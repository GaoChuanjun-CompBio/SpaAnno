# Local CPU worker. Paths below are created by the parent, which passes numeric IDs.
args <- commandArgs(trailingOnly=TRUE)
runpath <- getwd()
set.seed(42L)
options(digits=17, warn=1)
main <- function(method, task) {
  suppressPackageStartupMessages(library(Matrix))
  pk <- switch(method, RCTD="spacexr", Seurat="Seurat", dtangle="dtangle")
  req <- switch(method, RCTD="2.2.1", Seurat="5.4.0", dtangle="2.0.10")
  invisible(loadNamespace(pk))
  ver <- as.character(getNamespaceVersion(pk))
  if (!identical(ver,req)) stop(sprintf("Requires %s %s. Found %s.", pk, req, ver))
  X <- as(readMM("reference.mtx"), "CsparseMatrix")
  Q <- as(readMM("spatial.mtx"), "CsparseMatrix")
  if (nrow(Q)!=nrow(X)) stop("Training panel mismatch")
  ref <- paste0("r",seq_len(ncol(X)))
  spots <- paste0("s",seq_len(ncol(Q)))
  genes <- paste0("g",seq_len(nrow(X)))
  dimnames(X) <- list(genes,ref)
  dimnames(Q) <- list(genes,spots)
  idx <- scan("types.txt",what=integer(),quiet=TRUE)
  names <- paste0("ct",seq_len(max(idx)))
  labels <- setNames(names[idx],ref)
  meta <- list(R=R.version.string,package=pk,version=ver,Matrix=as.character(packageVersion("Matrix")))
  if(method=="dtangle") {
    y <- log2(1+1e4*t(as.matrix(X))/colSums(X))
    query <- log2(1+1e4*t(as.matrix(Q))/colSums(Q))
    pure <- setNames(lapply(seq_along(names), function(i) which(idx==i)),names)
    native <- dtangle::find_markers(Y=y,pure_samples=pure,data_type="rna-seq",marker_method="ratio")
    candidates <- native$L
    empty <- which(lengths(candidates)==0L)
    for(i in empty){
      binary <- list(focal=pure[[i]],remainder=setdiff(seq_len(ncol(X)),pure[[i]]))
      focal <- dtangle::find_markers(Y=y,pure_samples=binary,data_type="rna-seq",marker_method="ratio")
      keep <- which(is.finite(focal$V$focal)&focal$V$focal>1)
      if(!length(keep))stop(sprintf("No enriched markers for %s",names[i]))
      candidates[[i]] <- focal$L$focal[keep]
    }
    fit <- dtangle::dtangle(Y=query,references=y,pure_samples=pure,n_markers=.10,
               data_type="rna-seq",markers=candidates,marker_method="ratio",summary_fn=mean)
    out <- fit$estimates
    if(ncol(Q)==1 && is.null(dim(out)))out <- matrix(out,nrow=1,dimnames=list(spots,names(out)))
    if(is.null(colnames(out)))colnames(out)<-names
    meta$joint_marker_indices <- empty
    meta$marker_counts <- sapply(fit$markers,length)
    meta$gamma <- fit$gamma
    meta$normalization <- "log2(1 + CP10K)"
  } else if (method=="RCTD") {
    suppressPackageStartupMessages(library(spacexr))
    xy <- read.csv("coords.csv",header=FALSE)
    dimnames(xy)<-list(spots,c("x","y"))
    f <- setNames(factor(labels,levels=names),ref)
    rn <- spacexr::Reference(X,f,min_UMI=0,require_int=TRUE,n_max_cells=10000)
    puck <- spacexr::SpatialRNA(xy,Q,require_int=TRUE)
    k <- min(25L,min(table(f)))
    fit <- spacexr::create.RCTD(puck,rn,max_cores=1,UMI_min=0,UMI_min_sigma=0,CELL_MIN_INSTANCE=k,keep_reference=TRUE)
    kept <- colnames(fit@spatialRNA@counts)
    if(!setequal(kept,spots))stop(sprintf("RCTD retained %d of %d spots. Full coverage required.",length(kept),length(spots)))
    fit <- spacexr::run.RCTD(fit,doublet_mode="full")
    out <- as.matrix(fit@results$weights)
    meta$cell_min_instance <- k
    meta$doublet_mode <- "full"
    neg <- max(rowSums(pmax(-out/rowSums(out),0)))
    if(neg>0.001)stop("Excessive negative mass in RCTD weights")
    meta$max_negative_mass <- neg
    out <- pmax(out,0)
  } else if(method=="Seurat") {
    suppressPackageStartupMessages(library(Seurat))
    future::plan("sequential")
    message("Seurat normalize")
    a <- NormalizeData(CreateSeuratObject(counts=X,min.cells=0,min.features=0),verbose=FALSE)
    b <- NormalizeData(CreateSeuratObject(counts=Q,min.cells=0,min.features=0),verbose=FALSE)
    n <- min(ncol(X),ncol(Q),nrow(X))-1L
    if(n<3)stop("Seurat requires at least four reference cells, spots and features")
    if(task=="projection") {
      targets <- as.matrix(readMM("targets.mtx"))
      names <- paste0("tg",seq_len(nrow(targets)))
      dimnames(targets) <- list(names,ref)
      dims <- seq_len(min(30L,ncol(X)-2L,ncol(Q)-2L,nrow(X)-1L))
      message("Seurat anchors")
      anchors <- FindTransferAnchors(reference=a,query=b,features=genes,normalization.method="LogNormalize",
         reduction="pcaproject",dims=dims,k.anchor=min(5L,n),k.filter=if(n<49L)NA else min(200L,n),k.score=min(30L,n),verbose=FALSE)
      kw <- max(2L,min(50L,length(unique(anchors@anchors[,2]))-1L,nrow(anchors@anchors)-1L,ncol(Q)-1L))
      raw <- rbind(targets,CONST=rep(1,ncol(targets)))
      tr <- TransferData(anchorset=anchors,refdata=raw,dims=dims,k.weight=kw,verbose=FALSE)
      y <- t(as.matrix(GetAssayData(tr,layer="data")))
      if(any(y[,"CONST"]<=1e-12))stop("Seurat returned zero anchor weight")
      out <- pmax(y[,names,drop=FALSE]/y[,"CONST"],0)
      meta$projection <- "raw target molecules with audited anchor-weight normalization"
      meta$reduction <- "pcaproject"
    }else{
      a <- FindVariableFeatures(a,selection.method="vst",nfeatures=min(3000,nrow(X)),verbose=FALSE)
      b <- FindVariableFeatures(b,selection.method="vst",nfeatures=min(3000,nrow(X)),verbose=FALSE)
      dims <- seq_len(min(30L,n))
      anchors <- FindTransferAnchors(reference=a,query=b,reduction="cca",dims=dims,
        k.filter=min(200L,n),k.score=min(30L,n),verbose=FALSE)
      kw <- min(50L,n)
      tr <- TransferData(anchorset=anchors,refdata=labels,weight.reduction="cca",dims=dims,k.weight=kw,verbose=FALSE)
      out <- as.matrix(tr[,make.names(paste0("prediction.score.",names)),drop=FALSE]);colnames(out)<-names
      meta$reduction <- "cca"
    }
    meta$k_weight <- kw
    meta$dims <- length(dims)
    meta$anchors <- nrow(anchors@anchors)
  }else stop("Unsupported R method")
  if(is.null(rownames(out))||anyDuplicated(rownames(out))||anyDuplicated(colnames(out))||
      !setequal(rownames(out),spots)||!setequal(colnames(out),names))stop("Incomplete spot or output coverage")
  out <- out[spots,names,drop=FALSE]
  if(!all(is.finite(out)))stop("Nonfinite native output")
  write.table(out,file="data.csv",row.names=TRUE,col.names=NA,sep=",",quote=FALSE)
  jsonlite::write_json(meta,"metadata.json",auto_unbox=TRUE,digits=16)
}
tryCatch(main(args[1],args[2]),error=function(e){message(conditionMessage(e));print(conditionCall(e));writeLines(conditionMessage(e),file.path(runpath,"error.txt"),useBytes=TRUE);quit(status=1)})
