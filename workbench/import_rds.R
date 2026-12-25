# Runs only after explicit trust confirmation for a local RDS.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==5)
src <- args[[1]]; dest <- args[[2]]; requested <- args[[3]]; role <- args[[4]]; xy_req <- args[[5]]
suppressPackageStartupMessages(library(Matrix))
obj <- readRDS(src)
spatial <- NULL
assay <- "counts"
if (inherits(obj,"Seurat")) {
    suppressPackageStartupMessages(library(SeuratObject))
    avail <- names(obj@assays)
    if (requested!="auto") {
        assay <- requested
    } else {
        preferred <- intersect(c("Spatial","RNA","Xenium","Vizgen","Nanostring","CosMx"),avail)
        if (length(preferred)==1L) assay <- preferred[1]
        else if (length(avail)==1L) assay <- avail[1]
        else stop("Select one raw assay in advanced settings: ",paste(avail,collapse=", "))
    }
    if (!assay %in% avail || tolower(assay) %in% c("sct","integrated")) stop("Specify a raw RNA or Spatial assay: ",paste(avail,collapse=", "))
    if (inherits(obj[[assay]],"Assay5")) {
        keys <- grep("^counts($|[.])",SeuratObject::Layers(obj[[assay]]),value=TRUE)
        if (length(keys)!=1) stop("Expected one raw counts layer. Join or export the intended layers explicitly.")
        m <- SeuratObject::LayerData(obj,assay=assay,layer=keys[[1]])
    } else m <- obj[[assay]]@counts
    meta <- as.data.frame(obj[[]])
    if (role=="query" || xy_req=="yes") {
        ims <- names(obj@images)
        if (length(ims)>0L) {
            if (!requireNamespace("Seurat",quietly=TRUE)) stop("Seurat is required to read image coordinates.")
            tmp <- lapply(ims,function(key) {
                xy <- SeuratObject::GetTissueCoordinates(obj,image=key,scale=NULL)
                if (all(c("imagecol","imagerow") %in% colnames(xy))) xy <- xy[,c("imagecol","imagerow"),drop=FALSE]
                else if (all(c("x","y") %in% colnames(xy))) {
                    if ("cell" %in% colnames(xy)) rownames(xy) <- xy$cell
                    xy <- xy[,c("x","y"),drop=FALSE]
                } else stop("Unsupported spatial axis. Provide a coordinate table.")
                colnames(xy) <- c("x","y")
                xy$section <- key
                xy
            })
            if (anyDuplicated(unlist(lapply(tmp,rownames)))) stop("Overlapping images. Export one slice per object.")
            spatial <- do.call(rbind,tmp)
        }
    }
} else if (inherits(obj,c("SpatialExperiment","SingleCellExperiment","SummarizedExperiment"))) {
    if (!requireNamespace("SummarizedExperiment",quietly=TRUE)) stop("Install SummarizedExperiment.")
    assay <- if (requested=="auto") "counts" else requested
    m <- SummarizedExperiment::assay(obj,assay)
    meta <- as.data.frame(SummarizedExperiment::colData(obj))
    if (inherits(obj,"SpatialExperiment")) {
        spatial <- as.data.frame(SpatialExperiment::spatialCoords(obj))
        if (!all(c("x","y") %in% names(spatial)) && ncol(spatial)==2) {
            if (all(c("pxl_col_in_fullres","pxl_row_in_fullres") %in% names(spatial))) spatial <- spatial[,c("pxl_col_in_fullres","pxl_row_in_fullres")]
            colnames(spatial) <- c("x","y")
        }
        rownames(spatial) <- colnames(m)
    }
} else if (inherits(obj,"Matrix") || is.matrix(obj)) {
    m <- obj
    meta <- data.frame(row.names=colnames(m))
} else stop("Expected a Seurat, SummarizedExperiment or genes-by-cells matrix RDS.")
if (is.null(rownames(m)) || is.null(colnames(m)) || any(dim(m)==0) || anyDuplicated(colnames(m))) stop("Counts need unique barcodes and named genes.")
if (!all(colnames(m) %in% rownames(meta))) stop("Metadata are missing barcodes.")
meta <- meta[colnames(m),vapply(meta,function(v) is.atomic(v) && is.null(dim(v)),logical(1)),drop=FALSE]
if (!is.null(spatial)) {
    if (!setequal(rownames(spatial),rownames(meta))) stop("Spatial coordinate IDs do not match the matrix.")
    spatial <- spatial[rownames(meta),,drop=FALSE]
    for (key in names(spatial)) {
        if (key %in% names(meta) && !all(as.character(meta[[key]])==as.character(spatial[[key]]))) stop("Conflicting spatial metadata: ",key)
        meta[[key]] <- spatial[[key]]
    }
}
if (anyDuplicated(colnames(meta))) stop("Repeated metadata names.")
write.table(data.frame(.barcode=colnames(m),meta,check.names=FALSE),file.path(dest,"metadata.csv"),sep=",",row.names=FALSE,na="",qmethod="double",fileEncoding="UTF-8")
write.table(data.frame(gene=rownames(m)),file.path(dest,"genes.csv"),row.names=FALSE,col.names=FALSE,qmethod="double",fileEncoding="UTF-8")
writeLines(c(assay,as.character(getRversion()),if (inherits(obj,"Seurat")) as.character(packageVersion("SeuratObject")) else ""),file.path(dest,"assay.txt"),useBytes=TRUE)
invisible(Matrix::writeMM(as(m,"CsparseMatrix"),file.path(dest,"matrix.mtx")))
