# =============================================================================
# v4 design: tuning the honesty fraction in grf causal forests.  See ../v4_design.md.
# Sourced by sim_v4.R and aggregate_v4.R.  EDIT HERE to change the design.
# =============================================================================

BASE_SEED     <- 20261128L
N_TEST        <- 2000L        # fresh random test points per replicate (MSE, coverage)
N_PROBE       <- 100L         # FIXED probe points per scenario (bias / variance across replicates)
N_ATE_MC      <- 200000L      # Monte-Carlo draws for the true ATE when covariates are correlated
NUM_TREES     <- 2000L
REPS          <- 100L
REPS_PER_TASK <- 10L
FRACS         <- seq(0.1, 0.9, by = 0.1)                 # honesty.fraction grid (share used for splitting)
GRF_RANGE     <- c(0.5, 0.8)                             # grf's own tuning range for honesty.fraction
PROBE_FITS    <- c("honest_f0.2", "honest_f0.5", "honest_f0.8", "adaptive")
SHAPES        <- c("threshold", "linear", "smooth_interaction")
SMOOTH_STEP_K <- 10
Z95           <- qnorm(0.975)

# ------------------------------------------------------------------ cells ----
finish_cells <- function(df, block, design, corr = 0, p = NULL, n = NULL, mns = 5L) {
  if (!is.null(p))   df$p   <- p
  if (!is.null(n))   df$n   <- n
  if (is.null(df$corr)) df$corr <- corr
  if (is.null(df$mns))  df$mns  <- mns
  df$block  <- block
  df$design <- design
  df[, c("block", "shape", "snr", "p", "n", "design", "corr", "mns")]
}
cells_A <- finish_cells(expand.grid(shape = SHAPES, snr = c(0.0625, 0.25, 1, 9), p = c(2L, 10L, 30L),
                                    n = c(1000L, 4000L), stringsAsFactors = FALSE), "A", "rct")
cells_B <- finish_cells(expand.grid(shape = SHAPES, snr = c(0.25, 1), corr = c(0, 0.5),
                                    stringsAsFactors = FALSE), "B", "obs", p = 10L, n = 2000L)
cells_C <- finish_cells(expand.grid(shape = SHAPES, snr = c(0.25, 1), mns = c(1L, 5L, 20L, 50L),
                                    stringsAsFactors = FALSE), "C", "rct", p = 10L, n = 1000L)
CELLS <- rbind(cells_A, cells_B, cells_C)
CELLS$p     <- as.integer(CELLS$p); CELLS$n <- as.integer(CELLS$n); CELLS$mns <- as.integer(CELLS$mns)
CELLS$delta <- sqrt(CELLS$snr)                             # sigma = 1, Var(g) = 1  =>  SNR = delta^2
CELLS$id    <- ave(seq_len(nrow(CELLS)), CELLS$block, FUN = seq_along)   # id within block
# data key: everything that defines the DATA (not the forest settings), so cells that differ only
# in min.node.size (block C), or a C cell and the matching A cell, see identical datasets
CELLS$dkey  <- sprintf("%s_snr%g_p%d_n%d_%s_c%g", CELLS$shape, CELLS$snr, CELLS$p, CELLS$n,
                       CELLS$design, CELLS$corr)
CELLS$key   <- sprintf("%s%03d_%s_mns%d", CELLS$block, CELLS$id, CELLS$dkey, CELLS$mns)
BLOCKS <- c("A", "B", "C")

block_cells <- function(b) CELLS[CELLS$block == b, ]
block_tasks <- function(b, reps = REPS, rpt = REPS_PER_TASK) {
  cc <- block_cells(b)
  tk <- do.call(rbind, lapply(seq_len(nrow(cc)), function(i)
    data.frame(row = i, rep0 = seq(0L, reps - 1L, by = rpt))))
  tk$rep1 <- pmin(tk$rep0 + rpt, reps) - 1L
  tk
}

# string -> reproducible 31-bit seed
str_seed <- function(s) {
  h <- 0
  for (x in utf8ToInt(s)) h <- (h * 31 + x) %% 2147483647
  as.integer(h)
}
# sum in double precision: integer + integer overflows to NA in R when str_seed(dkey) > 2^31 - 1 - BASE_SEED
# (only cell A034 did). For every other cell the seed is unchanged.
rep_seed <- function(dkey, rep) as.integer((as.numeric(str_seed(dkey)) + BASE_SEED + 7919 * rep) %% 2147483647)

# --------------------------------------------- effect shapes (same as v3) ----
wa_s <- function(x) 1 + 1 / (1 + exp(-20 * (x - 1 / 3)))          # Wager & Athey (2018)
.int <- function(f) integrate(f, 0, 1, rel.tol = 1e-10)$value
TANH_SD <- sqrt(.int(function(u) tanh(SMOOTH_STEP_K * (u - 0.5))^2))
WA_M1   <- .int(wa_s)
WA_M2   <- .int(function(u) wa_s(u)^2)
WA_MEAN <- WA_M1^2
WA_SD   <- sqrt(WA_M2^2 - WA_M1^4)

g_fun <- function(X, shape) {
  x1 <- X[, 1]; x2 <- X[, 2]
  u1 <- 2 * (x1 > 0.5) - 1; u2 <- 2 * (x2 > 0.5) - 1
  switch(shape,
         threshold          = u1,
         interaction        = (u1 + u1 * u2) / sqrt(2),
         linear             = sqrt(3) * (2 * x1 - 1),
         smooth_step        = tanh(SMOOTH_STEP_K * (x1 - 0.5)) / TANH_SD,
         smooth_interaction = (wa_s(x1) * wa_s(x2) - WA_MEAN) / WA_SD,
         stop("unknown shape: ", shape))
}

# ----------------------------------------------------------------- DGP -------
# covariates: U(0,1) margins; with corr > 0 a Gaussian copula with correlation corr^|j-k|
gen_X <- function(n, p, corr) {
  if (corr == 0) return(matrix(runif(n * p), n, p))
  S <- corr^abs(outer(seq_len(p), seq_len(p), "-"))
  pnorm(matrix(rnorm(n * p), n, p) %*% chol(S))
}
m_fun <- function(X, design) if (design == "obs") X[, 1] + X[, 2] + 2 * X[, 3] else X[, 1] + X[, 2]
e_fun <- function(X, design) if (design == "obs") 0.2 + 0.6 * X[, 3] else rep(0.5, nrow(X))

simulate <- function(cell) {
  X   <- gen_X(cell$n, cell$p, cell$corr)
  e   <- e_fun(X, cell$design)
  W   <- rbinom(cell$n, 1, e)
  tau <- cell$delta * g_fun(X, cell$shape)
  Y   <- m_fun(X, cell$design) + W * tau + rnorm(cell$n)
  list(X = X, W = W, Y = Y, tau = tau, e = e)
}

# fixed per-scenario context: probe points and the population ATE
cell_context <- function(cell) {
  set.seed(str_seed(paste0(cell$dkey, "|probe")))
  Xp <- gen_X(N_PROBE, cell$p, cell$corr)
  ate_true <- 0                                            # every g has mean 0 under independent U(0,1)
  if (cell$corr > 0) {
    set.seed(str_seed(paste0(cell$dkey, "|ate")))
    ate_true <- mean(cell$delta * g_fun(gen_X(N_ATE_MC, cell$p, cell$corr), cell$shape))
  }
  list(Xp = Xp, tau_p = cell$delta * g_fun(Xp, cell$shape), ate_true = ate_true)
}
