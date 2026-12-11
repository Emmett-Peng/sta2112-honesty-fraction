#!/usr/bin/env Rscript
# =============================================================================
# v4 simulation: one array task = one scenario cell x REPS_PER_TASK replicates.
#
#   Rscript sim_v4.R --block A --count          number of array tasks in block A
#   Rscript sim_v4.R --block A --list           task -> cell table
#   Rscript sim_v4.R --block A --slowest        task id of the heaviest cell (for the timing run)
#   Rscript sim_v4.R --test                     ~2 min check: one small replicate per block
#   Rscript sim_v4.R --block A --task 7         run one task (default: $SLURM_ARRAY_TASK_ID)
#
# Output (skipped if present unless --force):
#   $OUT_DIR/<block>/task_00007.reps.csv.gz    one row per replicate x method
#   $OUT_DIR/<block>/task_00007.probe.csv.gz   estimates + SEs at the fixed probe points
# =============================================================================
suppressPackageStartupMessages(library(grf))
source("config_v4.R")

# ------------------------------------------------------------- one replicate --
run_rep <- function(cell, rep, ctx, nthreads = 1L, num_trees = NUM_TREES, n_test = N_TEST) {
  set.seed(rep_seed(cell$dkey, rep))
  d     <- simulate(cell)
  Xt    <- gen_X(n_test, cell$p, cell$corr)
  tau_t <- cell$delta * g_fun(Xt, cell$shape)
  fseed <- sample.int(.Machine$integer.max, 1)               # same forest seed for every fit
  Xall  <- rbind(Xt, ctx$Xp)
  it    <- seq_len(n_test)
  ip    <- n_test + seq_len(nrow(ctx$Xp))

  # nuisance estimates shared by all fits (paired comparison)
  Y.hat <- predict(regression_forest(d$X, d$Y, num.trees = num_trees, seed = fseed,
                                     num.threads = nthreads))$predictions
  W.hat <- if (cell$design == "rct") rep(0.5, cell$n) else
    predict(regression_forest(d$X, d$W, num.trees = num_trees, seed = fseed,
                              num.threads = nthreads))$predictions
  ry <- d$Y - Y.hat
  rw <- d$W - W.hat

  fit_one <- function(method, frac, ...) {
    t0 <- proc.time()[["elapsed"]]
    cf <- causal_forest(d$X, d$Y, d$W, Y.hat = Y.hat, W.hat = W.hat, num.trees = num_trees,
                        min.node.size = cell$mns, seed = fseed, num.threads = nthreads, ...)
    loss <- (ry - rw * predict(cf)$predictions)^2            # per-observation OOB R-loss
    pr   <- predict(cf, Xall, estimate.variance = TRUE)
    est  <- pr$predictions
    se   <- sqrt(pmax(pr$variance.estimates, 0))
    ate  <- average_treatment_effect(cf)                     # AIPW: estimate, std.err
    cal  <- tryCatch(test_calibration(cf), error = function(e) NULL)
    getc <- function(j) {
      v <- tryCatch(cal["differential.forest.prediction", j], error = function(e) NA_real_)
      if (length(v) == 1) as.numeric(v) else NA_real_
    }
    tp   <- cf[["tunable.params"]]
    getp <- function(nm, conv) {
      v <- tryCatch(tp[[nm]], error = function(e) NULL)
      if (length(v) == 1) conv(v) else conv(NA)
    }
    if (is.na(frac) && method != "adaptive") frac <- getp("honesty.fraction", as.numeric)
    row <- data.frame(
      method = method, frac = frac, prune = getp("honesty.prune.leaves", as.logical),
      mse    = mean((est[it] - tau_t)^2),
      cover  = mean(abs(est[it] - tau_t) <= Z95 * se[it]),
      width  = mean(2 * Z95 * se[it]),
      rloss  = mean(loss),
      ate    = as.numeric(ate[["estimate"]]), ate_se = as.numeric(ate[["std.err"]]),
      ate_cover  = as.numeric(abs(ate[["estimate"]] - ctx$ate_true) <= Z95 * ate[["std.err"]]),
      calib_diff = getc(1), calib_p = getc(4),
      secs   = proc.time()[["elapsed"]] - t0)
    probe <- if (method %in% PROBE_FITS)
      data.frame(method = method, point = seq_along(ip), tau = ctx$tau_p, est = est[ip], se = se[ip]) else NULL
    list(row = row, loss = loss, probe = probe)
  }

  fits <- lapply(FRACS, function(f) fit_one(sprintf("honest_f%.1f", f), f,
                                            honesty = TRUE, honesty.fraction = f))
  fits[[length(fits) + 1]] <- fit_one("adaptive", NA_real_, honesty = FALSE)
  fits[[length(fits) + 1]] <- fit_one("grf_tuned", NA_real_, honesty = TRUE,
                                      tune.parameters = c("honesty.fraction", "honesty.prune.leaves"))
  rows <- do.call(rbind, lapply(fits, `[[`, "row"))

  # ---- data-driven selectors over the honest grid (no extra forests needed) ----
  k_hon <- seq_along(FRACS)
  r  <- rows$rloss[k_hon]
  L  <- sapply(fits[k_hon], `[[`, "loss")                     # n x 9 per-observation losses
  k0 <- which.min(r)
  se_d   <- apply(L - L[, k0], 2, sd) / sqrt(nrow(L))         # SE of the paired difference vs the best
  within <- which((r - r[k0]) <= se_d)                        # always contains k0
  k_def   <- within[order(abs(FRACS[within] - 0.5), r[within])[1]]
  k_large <- max(within)
  qf <- tryCatch(coef(lm(r ~ FRACS + I(FRACS^2))), error = function(e) c(NA, NA, NA))
  k_sm <- if (all(is.finite(qf)) && qf[3] > 0)
    which.min(abs(FRACS - min(max(-qf[2] / (2 * qf[3]), min(FRACS)), max(FRACS)))) else k0
  g_in <- which(FRACS >= GRF_RANGE[1] - 1e-9 & FRACS <= GRF_RANGE[2] + 1e-9)
  k_g  <- g_in[which.min(r[g_in])]
  pick <- function(k, name) { x <- rows[k, ]; x$method <- name; x }
  rows <- rbind(rows, pick(k0, "sel_argmin"), pick(k_sm, "sel_smooth"),
                pick(k_def, "sel_1se_default"), pick(k_large, "sel_1se_large"),
                pick(k_g, "sel_grfrange"))

  meta <- data.frame(block = cell$block, cell = cell$id, key = cell$key, dkey = cell$dkey,
                     shape = cell$shape, snr = cell$snr, delta = cell$delta, p = cell$p, n = cell$n,
                     design = cell$design, corr = cell$corr, mns = cell$mns, rep = rep,
                     var_tau = var(tau_t), ate_true = ctx$ate_true)
  probe <- do.call(rbind, lapply(fits, `[[`, "probe"))      # NULL entries (non-probe fits) are dropped
  probe$block <- cell$block; probe$cell <- cell$id; probe$rep <- rep
  list(rows  = cbind(meta[rep(1, nrow(rows)), ], rows, row.names = NULL),
       probe = probe[, c("block", "cell", "rep", "method", "point", "tau", "est", "se")])
}

write_gz <- function(df, path) {
  tmp <- paste0(path, ".tmp")
  con <- gzfile(tmp, "w"); write.csv(df, con, row.names = FALSE); close(con)
  file.rename(tmp, path)                                     # never leaves a half-written file
}

# ------------------------------------------------------------------- main ----
args <- commandArgs(trailingOnly = TRUE)
argval <- function(flag, default = NULL) {
  i <- match(flag, args)
  if (is.na(i) || i == length(args)) default else args[i + 1]
}
nthreads <- as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "1"))
block    <- toupper(argval("--block", Sys.getenv("BLOCK", "A")))

if ("--test" %in% args) {
  cat(sprintf("grf %s | %d threads\n", as.character(packageVersion("grf")), nthreads))
  Xc <- matrix(runif(2e6), ncol = 2)
  for (s in SHAPES) { g <- g_fun(Xc, s); cat(sprintf("  %-18s mean %+.4f var %.4f\n", s, mean(g), var(g))) }
  Xr <- gen_X(1e5, 3, 0.5)
  cat(sprintf("  copula: margins mean %.3f / var %.4f (U(0,1): 0.5 / 0.0833), cor(X1,X2) %.2f\n",
              mean(Xr[, 1]), var(Xr[, 1]), cor(Xr[, 1], Xr[, 2])))
  for (b in BLOCKS) {
    cc <- block_cells(b); cell <- cc[nrow(cc), ]             # last cell of each block
    ctx <- cell_context(cell)
    t0 <- proc.time()[["elapsed"]]
    out <- run_rep(cell, 0L, ctx, nthreads, num_trees = 100L, n_test = 300L)
    cat(sprintf("\nblock %s, %s (ATE %.4f): %d rows, %d probe rows, %.1f s with 100 trees\n",
                b, cell$key, ctx$ate_true, nrow(out$rows), nrow(out$probe), proc.time()[["elapsed"]] - t0))
    print(out$rows[, c("method", "frac", "prune", "mse", "cover", "width", "rloss", "ate_cover",
                       "calib_p", "secs")], digits = 3, row.names = FALSE)
  }
  for (b in BLOCKS) cat(sprintf("block %s: %d cells, %d array tasks\n", b,
                                nrow(block_cells(b)), nrow(block_tasks(b))))
  cat("A full replicate (2,000 trees, 2,000 test points) costs roughly 15-20x the time above.\n")
} else {
  if (!block %in% BLOCKS) stop("unknown block ", block)
  cc <- block_cells(block); tk <- block_tasks(block)
  if ("--count" %in% args) {
    cat(nrow(tk), "\n")
  } else if ("--list" %in% args) {
    for (t in seq_len(nrow(tk))) cat(sprintf("%5d  %-55s reps %d-%d\n", t, cc$key[tk$row[t]], tk$rep0[t], tk$rep1[t]))
  } else if ("--slowest" %in% args) {
    cost <- cc$n * cc$p * ifelse(cc$mns == 1L, 2, 1)
    cat(match(which.max(cost), tk$row), "\n")
  } else {
    tid <- as.integer(argval("--task", Sys.getenv("SLURM_ARRAY_TASK_ID", "1")))
    if (is.na(tid) || tid < 1 || tid > nrow(tk)) stop("task id out of range 1..", nrow(tk))
    out_dir <- file.path(Sys.getenv("OUT_DIR", "results"), block)
    dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
    stem <- file.path(out_dir, sprintf("task_%05d", tid))
    p_rep <- paste0(stem, ".reps.csv.gz"); p_prb <- paste0(stem, ".probe.csv.gz")
    if (file.exists(p_rep) && file.exists(p_prb) && !("--force" %in% args)) {
      cat("[skip] task", tid, "outputs exist\n")
    } else {
      cell <- cc[tk$row[tid], ]; ctx <- cell_context(cell)
      cat(sprintf("block %s task %d/%d: %s, reps %d-%d, %d thread(s)\n", block, tid, nrow(tk),
                  cell$key, tk$rep0[tid], tk$rep1[tid], nthreads))
      t0 <- proc.time()[["elapsed"]]
      outs <- lapply(tk$rep0[tid]:tk$rep1[tid], function(r) run_rep(cell, r, ctx, nthreads))
      write_gz(do.call(rbind, lapply(outs, `[[`, "rows")),  p_rep)
      write_gz(do.call(rbind, lapply(outs, `[[`, "probe")), p_prb)
      cat(sprintf("done in %.0f s\n", proc.time()[["elapsed"]] - t0))
    }
  }
}
