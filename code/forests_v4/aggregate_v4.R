#!/usr/bin/env Rscript
# Combine the task files of one block (or all blocks) and summarise.  Base R + grf-free.
#
#   Rscript aggregate_v4.R A          # or: Rscript aggregate_v4.R   (every block with results)
#
# Writes $OUT_DIR/<block>_summary/
#   reps_all.csv.gz    every replicate x method row (+ per-replicate oracle rows, paired differences)
#   summary.csv        per cell x method: MSE (SE), paired difference vs fraction 0.5 and vs adaptive,
#                      coverage, width, ATE coverage, calibration-test power, chosen fraction
#   best_fraction.csv  per cell: MSE-optimal fraction and what the tuner / selectors / oracle pick
#   probe_points.csv   per cell x probe fit x point: bias, Monte-Carlo SD, mean SE, coverage
#   probe_summary.csv  per cell x probe fit: mean |bias|/SE, SD/SE, coverage, RMSE
source("config_v4.R")
out_root <- Sys.getenv("OUT_DIR", "results")
args   <- toupper(commandArgs(trailingOnly = TRUE))
blocks <- if (length(args)) args else BLOCKS[dir.exists(file.path(out_root, BLOCKS))]
se <- function(x) { x <- x[!is.na(x)]; if (length(x) > 1) sd(x) / sqrt(length(x)) else NA_real_ }
read_all <- function(dir, kind) {
  f <- list.files(dir, pattern = sprintf("^task_[0-9]+\\.%s\\.csv\\.gz$", kind), full.names = TRUE)
  if (!length(f)) return(NULL)
  do.call(rbind, lapply(f, read.csv, stringsAsFactors = FALSE))
}

for (b in blocks) {
  dir <- file.path(out_root, b)
  R <- read_all(dir, "reps")
  if (is.null(R)) { cat("block", b, ": no results\n"); next }
  n_exp <- nrow(block_tasks(b)); n_got <- length(list.files(dir, "\\.reps\\.csv\\.gz$"))
  cat(sprintf("block %s: %d/%d task files%s\n", b, n_got, n_exp, ifelse(n_got < n_exp, "  (PARTIAL)", "")))
  dup <- duplicated(R[, c("cell", "rep", "method")])
  if (any(dup)) { cat("  dropping", sum(dup), "duplicated rows\n"); R <- R[!dup, ] }

  # per-replicate oracle: honest fraction with the lowest test MSE (benchmark only)
  hon <- R[grepl("^honest_f", R$method), ]
  orc <- do.call(rbind, lapply(split(hon, list(hon$cell, hon$rep), drop = TRUE), function(s) {
    x <- s[which.min(s$mse), ]; x$method <- "oracle"; x }))
  R <- rbind(R, orc)

  key <- c("cell", "rep")
  b05 <- setNames(R[R$method == "honest_f0.5", c(key, "mse", "cover")], c(key, "mse_f05", "cover_f05"))
  bad <- setNames(R[R$method == "adaptive",    c(key, "mse")],          c(key, "mse_adaptive"))
  R <- merge(merge(R, b05, by = key), bad, by = key)
  R$d_vs_f05      <- R$mse - R$mse_f05
  R$d_vs_adaptive <- R$mse - R$mse_adaptive

  sdir <- file.path(out_root, paste0(b, "_summary"))
  dir.create(sdir, showWarnings = FALSE)
  con <- gzfile(file.path(sdir, "reps_all.csv.gz"), "w"); write.csv(R, con, row.names = FALSE); close(con)

  S <- do.call(rbind, lapply(split(R, list(R$cell, R$method), drop = TRUE), function(s) data.frame(
    block = b, cell = s$cell[1], key = s$key[1], shape = s$shape[1], snr = s$snr[1], p = s$p[1],
    n = s$n[1], design = s$design[1], corr = s$corr[1], mns = s$mns[1],
    method = s$method[1], n_reps = nrow(s),
    mse = mean(s$mse), mse_se = se(s$mse),
    d_vs_f05 = mean(s$d_vs_f05), d_vs_f05_se = se(s$d_vs_f05),
    d_vs_adaptive = mean(s$d_vs_adaptive), d_vs_adaptive_se = se(s$d_vs_adaptive),
    rel_f05 = mean(s$mse) / mean(s$mse_f05),
    cover = mean(s$cover), cover_se = se(s$cover), width = mean(s$width),
    ate_cover = mean(s$ate_cover), ate_rmse = sqrt(mean((s$ate - s$ate_true)^2)),
    calib_power = mean(s$calib_p < 0.05, na.rm = TRUE),
    frac_mean = mean(s$frac, na.rm = TRUE), frac_median = median(s$frac, na.rm = TRUE),
    share_frac_below_05 = mean(s$frac < 0.5 - 1e-9, na.rm = TRUE),
    share_frac_above_05 = mean(s$frac > 0.5 + 1e-9, na.rm = TRUE),
    secs = mean(s$secs))))
  for (v in c("frac_mean", "share_frac_below_05", "share_frac_above_05", "calib_power"))
    S[[v]][is.nan(S[[v]])] <- NA
  S <- S[order(S$cell, S$method), ]
  write.csv(S, file.path(sdir, "summary.csv"), row.names = FALSE)

  fr <- function(s, m, col) { v <- s[s$method == m, col]; if (length(v)) v[1] else NA }
  B <- do.call(rbind, lapply(split(S, S$cell), function(s) {
    h <- s[grepl("^honest_f", s$method), ]
    best <- h[which.min(h$mse), ]
    out <- data.frame(block = b, cell = s$cell[1], key = s$key[1], shape = s$shape[1], snr = s$snr[1],
                      p = s$p[1], n = s$n[1], design = s$design[1], corr = s$corr[1], mns = s$mns[1],
                      best_frac = as.numeric(sub("honest_f", "", best$method)),
                      best_rel_f05 = best$rel_f05, best_z = best$d_vs_f05 / best$d_vs_f05_se,
                      oracle_rel_f05 = fr(s, "oracle", "rel_f05"), oracle_frac = fr(s, "oracle", "frac_mean"),
                      adaptive_rel_f05 = fr(s, "adaptive", "rel_f05"))
    for (m in c("grf_tuned", "sel_argmin", "sel_smooth", "sel_1se_default", "sel_1se_large", "sel_grfrange")) {
      out[[paste0(m, "_frac")]]    <- fr(s, m, "frac_mean")
      out[[paste0(m, "_rel_f05")]] <- fr(s, m, "rel_f05")
      out[[paste0(m, "_cover")]]   <- fr(s, m, "cover")
    }
    out$cover_f05 <- fr(s, "honest_f0.5", "cover"); out$cover_adaptive <- fr(s, "adaptive", "cover")
    out$cover_best <- best$cover
    out
  }))
  write.csv(B, file.path(sdir, "best_fraction.csv"), row.names = FALSE)

  # ---- probe points: bias and variance at fixed x across replicates ----
  P <- read_all(dir, "probe")
  if (!is.null(P)) {
    P$hit <- as.numeric(abs(P$est - P$tau) <= Z95 * P$se)
    g  <- interaction(P$cell, P$method, P$point, drop = TRUE, lex.order = TRUE)
    nn <- as.vector(table(g))
    mu <- function(x) as.vector(rowsum(x, g, reorder = TRUE)) / nn
    first <- P[match(levels(g), as.character(g)), c("cell", "method", "point", "tau")]
    PP <- data.frame(block = b, first, n_reps = nn, mean_est = mu(P$est), mean_se = mu(P$se),
                     cover = mu(P$hit), row.names = NULL)
    PP$mc_sd  <- sqrt(pmax(mu(P$est^2) - PP$mean_est^2, 0) * nn / pmax(nn - 1, 1))
    PP$bias   <- PP$mean_est - PP$tau
    write.csv(PP, file.path(sdir, "probe_points.csv"), row.names = FALSE)
    PS <- do.call(rbind, lapply(split(PP, list(PP$cell, PP$method), drop = TRUE), function(s) data.frame(
      block = b, cell = s$cell[1], method = s$method[1],
      mean_abs_bias_over_se = mean(abs(s$bias) / s$mean_se),
      mean_sd_over_se       = mean(s$mc_sd / s$mean_se),
      cover = mean(s$cover), rmse = sqrt(mean(s$bias^2 + s$mc_sd^2)),
      share_bias_dominant = mean(abs(s$bias) > s$mc_sd))))
    write.csv(PS[order(PS$cell, PS$method), ], file.path(sdir, "probe_summary.csv"), row.names = FALSE)
  }

  cat(sprintf("  replicates per cell %d-%d -> %s\n", min(S$n_reps), max(S$n_reps), sdir))
  print(B[, c("key", "best_frac", "best_rel_f05", "grf_tuned_frac", "sel_argmin_rel_f05",
              "sel_1se_large_cover", "cover_f05")], digits = 3, row.names = FALSE)
}
