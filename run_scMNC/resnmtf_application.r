args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 7) {
  stop(
    paste(
      "Usage: Rscript resnmtf_application.r",
      "<input_dir> <output_dir> <k_val> <phi_11> <phi_12> <phi_21> <phi_22>"
    ),
    call. = FALSE
  )
}

library(resnmtf)

input_dir <- args[[1]]
output_dir <- args[[2]]
k_val <- suppressWarnings(as.integer(args[[3]]))
phi_values <- suppressWarnings(as.numeric(args[4:7]))
if (is.na(k_val) || k_val < 1L) {
  stop("k_val must be a positive integer.", call. = FALSE)
}
if (any(!is.finite(phi_values)) || any(phi_values < 0)) {
  stop("All phi values must be finite and non-negative.", call. = FALSE)
}
phi <- matrix(phi_values, nrow = 2, byrow = TRUE)
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

read_view <- function(path) {
  frame <- read.csv(path, check.names = FALSE)
  cell_ids <- frame[[1]]
  values <- as.matrix(frame[-1])
  storage.mode(values) <- "double"
  rownames(values) <- cell_ids
  values
}

exp_train <- read_view(file.path(input_dir, "exp_train.csv"))
exp_test <- read_view(file.path(input_dir, "exp_test.csv"))
feat_train <- read_view(file.path(input_dir, "feat_train.csv"))
feat_test <- read_view(file.path(input_dir, "feat_test.csv"))

if (!identical(colnames(exp_train), colnames(exp_test)) ||
    !identical(colnames(feat_train), colnames(feat_test))) {
  stop("Training and test feature columns must match.", call. = FALSE)
}
if (nrow(exp_train) != nrow(feat_train) ||
    nrow(exp_test) != nrow(feat_test) ||
    !identical(rownames(exp_train), rownames(feat_train)) ||
    !identical(rownames(exp_test), rownames(feat_test))) {
  stop("Expression and feature rows must use the same cell IDs.", call. = FALSE)
}
if (any(!is.finite(exp_train)) || any(!is.finite(exp_test)) ||
    any(!is.finite(feat_train)) || any(!is.finite(feat_test))) {
  stop("Input data contain non-finite values.", call. = FALSE)
}

exp_all <- rbind(exp_train, exp_test)
feat_all <- rbind(feat_train, feat_test)

prepare_views <- function(views) {
  kept_columns <- lapply(views, function(view) {
    offsets <- pmax(0, -apply(view, 2, min))
    shifted <- sweep(view, 2, offsets, "+")
    colSums(shifted) > 0
  })

  for (view_idx in seq_along(views)) {
    if (sum(kept_columns[[view_idx]]) < k_val) {
      stop("Each resNMTF view needs at least k_val nonzero columns.", call. = FALSE)
    }
    views[[view_idx]] <- views[[view_idx]][, kept_columns[[view_idx]], drop = FALSE]
  }

  list(views = views, kept_columns = kept_columns)
}

fit_resnmtf <- function(views) {
  prepared <- prepare_views(views)
  result <- apply_resnmtf(
    prepared$views,
    phi = phi,
    k_val = k_val,
    stability = FALSE,
    spurious = FALSE
  )

  for (view_idx in seq_along(prepared$views)) {
    factors <- result$output_f[[view_idx]]
    if (nrow(factors) != nrow(prepared$views[[view_idx]])) {
      stop("Unexpected resNMTF row-factor dimensions.", call. = FALSE)
    }
    if (is.null(rownames(factors))) {
      rownames(factors) <- rownames(prepared$views[[view_idx]])
      result$output_f[[view_idx]] <- factors
    }
  }

  list(result = result, kept_columns = prepared$kept_columns)
}

get_factor_rows <- function(result, view_idx, cell_ids, expected_ids) {
  factors <- result$output_f[[view_idx]]
  if (!is.null(rownames(factors)) && all(cell_ids %in% rownames(factors))) {
    return(factors[cell_ids, , drop = FALSE])
  }
  if (nrow(factors) == length(expected_ids)) {
    rownames(factors) <- expected_ids
    return(factors[cell_ids, , drop = FALSE])
  }
  stop("Could not align resNMTF cell factors to cell IDs.", call. = FALSE)
}

reconstruct_view <- function(
    fit, source_view, target_view, cell_ids, source_ids,
    target_training_data, target_kept_columns) {
  result <- fit$result
  source_factors <- get_factor_rows(
    result,
    source_view,
    cell_ids,
    source_ids
  )
  core <- result$output_s[[target_view]]
  target_factors <- result$output_g[[target_view]]
  scale <- nrow(result$output_f[[source_view]]) / nrow(result$output_f[[target_view]])
  print(scale)
  reconstruction <- scale * source_factors %*% core %*% t(target_factors)

  offsets <- pmax(0, -apply(target_training_data, 2, min))
  shifted_training <- sweep(target_training_data, 2, offsets, "+")
  column_totals <- colSums(shifted_training)
  reconstruction <- sweep(
    reconstruction,
    2,
    column_totals[target_kept_columns],
    "*"
  )
  reconstruction <- sweep(
    reconstruction,
    2,
    offsets[target_kept_columns],
    "-"
  )

  full_reconstruction <- matrix(
    0,
    nrow = nrow(reconstruction),
    ncol = ncol(target_training_data),
    dimnames = list(cell_ids, colnames(target_training_data))
  )
  full_reconstruction[, target_kept_columns] <- reconstruction
  full_reconstruction
}

full_fit <- fit_resnmtf(list(exp_all, feat_all))
exp_missing_fit <- fit_resnmtf(list(exp_train, feat_all))
feat_missing_fit <- fit_resnmtf(list(exp_all, feat_train))

exp_test_recon_from_exp <- reconstruct_view(
  full_fit,
  source_view = 1,
  target_view = 1,
  cell_ids = rownames(exp_test),
  source_ids = rownames(exp_all),
  target_training_data = exp_all,
  target_kept_columns = full_fit$kept_columns[[1]]
)
feat_test_recon_from_feat <- reconstruct_view(
  full_fit,
  source_view = 2,
  target_view = 2,
  cell_ids = rownames(feat_test),
  source_ids = rownames(feat_all),
  target_training_data = feat_all,
  target_kept_columns = full_fit$kept_columns[[2]]
)
exp_test_recon <- reconstruct_view(
  exp_missing_fit,
  source_view = 2,
  target_view = 1,
  cell_ids = rownames(exp_test),
  source_ids = rownames(feat_all),
  target_training_data = exp_train,
  target_kept_columns = exp_missing_fit$kept_columns[[1]]
)
feat_test_recon <- reconstruct_view(
  feat_missing_fit,
  source_view = 1,
  target_view = 2,
  cell_ids = rownames(feat_test),
  source_ids = rownames(exp_all),
  target_training_data = feat_train,
  target_kept_columns = feat_missing_fit$kept_columns[[2]]
)

write_view <- function(values, path) {
  frame <- as.data.frame(values, check.names = FALSE)
  frame <- cbind(cell_id = rownames(values), frame)
  write.csv(frame, path, row.names = FALSE)
}

write_view(
  exp_test_recon_from_exp,
  file.path(output_dir, "exp_test_recon_from_exp.csv")
)
write_view(
  feat_test_recon_from_feat,
  file.path(output_dir, "feat_test_recon_from_feat.csv")
)
write_view(
  exp_test_recon,
  file.path(output_dir, "exp_test_recon_from_feat.csv")
)
write_view(
  feat_test_recon,
  file.path(output_dir, "feat_test_recon_from_exp.csv")
)
write_view(
  full_fit$result$output_f[[1]],
  file.path(output_dir, "latent_exp.csv")
)
write_view(
  full_fit$result$output_f[[2]],
  file.path(output_dir, "latent_feat.csv")
)
