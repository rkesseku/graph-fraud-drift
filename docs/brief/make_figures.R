# Build the brief's figures: an architecture diagram plus the F1 and per-step drift charts.
# Charts are saved at the size they print (figure width in brief.qmd x 6.3 in text column) so text is ~9 pt.
# Run from the repo root after `graphfraud run-all`:  Rscript docs/brief/make_figures.R

suppressPackageStartupMessages({
  library(ggplot2)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(here, "theme_brief.R"))
results <- file.path(here, "..", "results")
fig <- file.path(here, "figures")
dir.create(fig, showWarnings = FALSE)

# ---- architecture ----------------------------------------------------------
# python-style boxes given as (x, y, w, h) with (x, y) the lower-left corner
bx <- function(id, x, y, w, h, label, kind)
  data.frame(id = id, x = x + w / 2, y = y + h / 2, w = w, h = h, label = label, kind = kind)
nodes <- rbind(
  bx("data", 0.1, 1.6, 1.8, 1.1, "Elliptic CSVs\n203k transactions\n234k payment edges\n49 time steps", "plain"),
  bx("feat", 2.4, 2.75, 2.2, 1.0, "Label-free graph features\ndegree, PageRank,\n1- and 2-hop means", "main"),
  bx("split", 2.4, 0.45, 2.2, 1.0, "Temporal split\nfit 1-29 | val 30-34\ntest 35-49", "main"),
  bx("xgb", 5.1, 2.75, 2.1, 1.0, "XGBoost x3\nlocal / +aggregated /\n+graph features", "plain"),
  bx("gnn", 5.1, 1.55, 2.1, 0.95, "GraphSAGE, GAT\n(plain PyTorch,\nfull-batch)", "accent"),
  bx("val", 5.1, 0.1, 2.1, 0.9, "Validation block\nearly stopping +\ncost threshold", "main"),
  bx("test", 7.7, 1.6, 2.2, 1.3, "Test 35-49\nF1, AUPRC, cost,\nper-step drift,\nstep bootstrap CIs", "plain")
)
edges <- data.frame(
  x    = c(1.9, 1.9, 4.6, 4.6, 4.6, 6.15, 7.2, 7.2),
  y    = c(2.35, 1.9, 3.25, 1.15, 0.8, 1.0, 3.25, 2.0),
  xend = c(2.4, 2.4, 5.1, 4.95, 5.1, 6.15, 7.7, 7.7),
  yend = c(3.2, 1.0, 3.25, 1.8, 0.55, 1.42, 2.6, 2.2)
)
notes <- data.frame(
  x = c(6.15, 8.8), y = c(4.03, 1.1),
  label = c("all five models",
            "Refit on steps 1-34 with the\nselected trees / epochs, then\nscore the test steps")
)
# the split and the validation block apply to all five models, so their arrows end on a dashed
# frame around both model boxes; only XGBoost uses the engineered graph features
p <- diagram_brief(nodes, edges, notes, xlim = c(0, 10), ylim = c(0, 4.2), size = 3.0) +
  annotate("rect", xmin = 4.95, xmax = 7.35, ymin = 1.42, ymax = 3.88,
           fill = NA, colour = "#8a8a8a", linewidth = 0.4, linetype = "dashed")
save_brief(p, file.path(fig, "architecture.png"), width = 7.0, height = 2.95)

# ---- results ---------------------------------------------------------------
result <- fromJSON(file.path(results, "metrics.json"), simplifyVector = FALSE)
models <- result$models
labels <- c(
  xgb_local     = "XGBoost, local (93)",
  xgb_all       = "XGBoost, local + aggregated (165)",
  xgb_all_graph = "XGBoost, 165 + graph features",
  sage          = "GraphSAGE (165)\u2020",
  gat           = "GAT (165)\u2020"
)
cols <- c(
  xgb_local     = BRIEF_BASE,
  xgb_all       = BRIEF_PAL[["navy"]],
  xgb_all_graph = BRIEF_PAL[["teal"]],
  sage          = BRIEF_PAL[["ochre"]],
  gat           = BRIEF_PAL[["plum"]]
)
names_present <- names(labels)[names(labels) %in% names(models)]

# F1 bars with 95% time-step bootstrap intervals
f1 <- do.call(rbind, lapply(names_present, function(n) data.frame(
  model = n,
  mean = models[[n]]$summary$f1$mean,
  lo = models[[n]]$bootstrap$f1_ci95[[1]],
  hi = models[[n]]$bootstrap$f1_ci95[[2]]
)))
f1$model <- factor(f1$model, levels = rev(names_present))
p <- ggplot(f1, aes(y = model, x = mean, fill = model)) +
  geom_col(width = 0.62) +
  geom_errorbar(aes(xmin = lo, xmax = hi), width = 0.25, linewidth = 0.4, colour = BRIEF_INK,
                orientation = "y") +
  geom_text(aes(x = hi + 0.015, label = sprintf("%.3f", mean)), hjust = 0, size = 3.0,
            family = BRIEF_FONT, colour = BRIEF_INK) +
  scale_fill_manual(values = cols, guide = "none") +
  scale_y_discrete(labels = labels) +
  scale_x_continuous(limits = c(0, 1.05), breaks = seq(0, 1, 0.2), expand = c(0, 0)) +
  labs(x = "Illicit F1 at threshold 0.5, test steps 35-49", y = NULL) +
  theme_brief(base_size = 10, grid = "x") +
  theme(axis.line.x = element_blank(), axis.text.y = element_text(size = rel(0.95)))
save_brief(p, file.path(fig, "f1_comparison.png"), width = 4.6, height = 1.95)

# per-step F1 lines over gray illicit-count bars (secondary axis)
dark <- result$protocol$dark_market_step
steps <- sort(as.integer(names(models[[1]]$summary$per_step_f1_mean)))
counts <- sapply(steps, function(t) result$label_counts_by_step[[as.character(t)]]$illicit)
bars <- data.frame(step = steps, illicit = counts)
k <- 1.1 / (max(counts) * 1.08)   # bar scale: tallest bar reaches ~93% of the F1 axis
lines <- do.call(rbind, lapply(names_present, function(n) {
  v <- models[[n]]$summary$per_step_f1_mean
  data.frame(model = n, step = steps, f1 = sapply(steps, function(t) v[[as.character(t)]]))
}))
lines$model <- factor(lines$model, levels = names_present)
p <- ggplot() +
  geom_col(data = bars, aes(x = step, y = illicit * k), fill = "#dcdcdc", width = 0.7) +
  geom_vline(xintercept = dark - 0.5, linetype = "dashed", linewidth = 0.4, colour = BRIEF_INK) +
  annotate("text", x = dark - 0.3, y = 1.07, label = "dark-market shutdown", hjust = 0,
           size = 3.0, family = BRIEF_FONT, colour = BRIEF_INK) +
  geom_line(data = lines, aes(step, f1, colour = model), linewidth = 0.6) +
  geom_point(data = lines, aes(step, f1, colour = model), size = 1.1) +
  scale_colour_manual(values = cols, labels = labels) +
  scale_x_continuous(breaks = steps, expand = expansion(add = 0.4)) +
  scale_y_continuous(limits = c(0, 1.1), breaks = seq(0, 1, 0.2), expand = c(0, 0),
                     sec.axis = sec_axis(~ . / k, name = "Illicit transactions (bars)")) +
  labs(x = "Test time step", y = "Illicit F1 (threshold 0.5)") +
  guides(colour = guide_legend(ncol = 1)) +
  theme_brief(base_size = 10) +
  theme(legend.position = "inside", legend.position.inside = c(1, 0.9), legend.justification = c(1, 1),
        legend.key.size = unit(0.7, "lines"),
        legend.text = element_text(size = rel(0.85)),
        axis.title.y.right = element_text(colour = BRIEF_MUTE, margin = margin(l = 6)),
        axis.text.y.right = element_text(colour = BRIEF_MUTE))
save_brief(p, file.path(fig, "per_step_f1.png"), width = 5.45, height = 2.45)

# ---- drift replay (graphfraud replay) ---------------------------------------
replay <- fromJSON(file.path(results, "replay.json"), simplifyVector = FALSE)
seeds <- names(replay$seeds)
main_delay <- replay$config$main_delay
shutdown <- replay$config$shutdown
num <- function(v) if (is.null(v)) NA_real_ else as.numeric(v)

# detector statistics on the frozen model, seed means, with the calibrated firing thresholds
det_keys <- c(feature_psi = "Feature PSI",
              domain_auc = "Domain AUC (saturated)",
              score_psi = "Score PSI",
              alert_rate = "Alert-rate shift")
det_keys[paste0("perf_f1_delay", main_delay)] <-
  sprintf("Delayed F1 (%d-step delay)", main_delay)
det <- do.call(rbind, lapply(names(det_keys), function(k) {
  base <- sub("_delay.*", "", k)
  m0 <- replay$seeds[[1]]$monitoring[[k]]
  st <- as.integer(names(m0$values))
  vals <- sapply(seeds, function(s) sapply(replay$seeds[[s]]$monitoring[[k]]$values, num))
  fired <- sapply(seeds, function(s) st %in% unlist(replay$seeds[[s]]$monitoring[[k]]$fired_steps))
  data.frame(detector = det_keys[[k]], step = st,
             value = rowMeans(matrix(vals, nrow = length(st)), na.rm = TRUE),
             fired = rowSums(matrix(fired, nrow = length(st))) >= 2,
             threshold = mean(sapply(seeds, function(s)
               replay$seeds[[s]]$calibration[[base]]$threshold)))
}))
det$value[is.nan(det$value)] <- NA
det$detector <- factor(det$detector, levels = unname(det_keys))
thr <- unique(det[, c("detector", "threshold")])
p <- ggplot(det, aes(step, value)) +
  geom_vline(xintercept = shutdown - 0.5, linetype = "dashed", linewidth = 0.35, colour = BRIEF_MUTE) +
  geom_hline(data = thr, aes(yintercept = threshold), colour = BRIEF_PAL[["ochre"]], linewidth = 0.45) +
  geom_line(colour = BRIEF_PAL[["navy"]], linewidth = 0.5, na.rm = TRUE) +
  geom_point(aes(shape = fired, fill = fired), colour = BRIEF_PAL[["navy"]], size = 1.5,
             stroke = 0.5, na.rm = TRUE) +
  scale_shape_manual(values = c(`FALSE` = 21, `TRUE` = 21),
                     labels = c("below threshold", "fires (2 of 3 seeds or more)")) +
  scale_fill_manual(values = c(`FALSE` = "white", `TRUE` = BRIEF_PAL[["navy"]]),
                    labels = c("below threshold", "fires (2 of 3 seeds or more)")) +
  scale_x_continuous(breaks = seq(35, 49, 2)) +
  facet_wrap(~detector, scales = "free_y", ncol = 3) +
  labs(x = "Test time step (dashed line: shutdown)", y = NULL) +
  theme_brief(base_size = 9.5) +
  theme(legend.position = "inside", legend.position.inside = c(0.84, 0.22),
        legend.justification = c(0.5, 0.5))
save_brief(p, file.path(fig, "drift_detectors.png"), width = 6.4, height = 3.3)

# per-step F1 of selected policies at the main label delay
dkey <- paste0("delay", main_delay)
pol_lab <- c(frozen = "Frozen (trained on 1-34)",
             recal_only = "Frozen, threshold recalibrated",
             every1_expanding = "Retrain every step, threshold 0.5",
             every1_sliding10 = "Retrain every step, last 10 steps",
             every1_expanding_recal = "Retrain every step + recalibrate")
pol_col <- c(frozen = BRIEF_BASE, recal_only = BRIEF_PAL[["ochre"]],
             every1_expanding = BRIEF_PAL[["teal"]], every1_sliding10 = BRIEF_PAL[["plum"]],
             every1_expanding_recal = BRIEF_PAL[["navy"]])
ps <- do.call(rbind, lapply(names(pol_lab), function(n) {
  f <- sapply(seeds, function(s) sapply(replay$seeds[[s]]$policies[[dkey]][[n]]$per_step,
                                        function(r) r$f1))
  st <- sapply(replay$seeds[[1]]$policies[[dkey]][[n]]$per_step, function(r) r$step)
  data.frame(policy = n, step = st, f1 = rowMeans(matrix(f, nrow = length(st))))
}))
ps$policy <- factor(ps$policy, levels = names(pol_lab))
st_all <- sort(unique(ps$step))
cnt <- sapply(st_all, function(t) replay$label_counts_by_step[[as.character(t)]]$illicit)
kk <- 1.0 / (max(cnt) * 1.08)
p <- ggplot() +
  geom_col(data = data.frame(step = st_all, n = cnt), aes(step, n * kk), fill = "#e2e2e2",
           width = 0.7) +
  geom_vline(xintercept = shutdown - 0.5, linetype = "dashed", linewidth = 0.4, colour = BRIEF_INK) +
  geom_line(data = ps, aes(step, f1, colour = policy), linewidth = 0.6) +
  geom_point(data = ps, aes(step, f1, colour = policy), size = 1.1) +
  scale_colour_manual(values = pol_col, labels = pol_lab) +
  scale_x_continuous(breaks = st_all, expand = expansion(add = 0.4)) +
  scale_y_continuous(limits = c(0, 1.02), breaks = seq(0, 1, 0.2), expand = c(0, 0),
                     sec.axis = sec_axis(~ . / kk, name = "Illicit transactions (bars)")) +
  labs(x = sprintf("Test time step (label delay %d steps)", main_delay),
       y = "Illicit F1, seed mean") +
  guides(colour = guide_legend(ncol = 2)) +
  theme_brief(base_size = 9.5) +
  theme(legend.text = element_text(size = rel(0.85)),
        axis.title.y.right = element_text(colour = BRIEF_MUTE, margin = margin(l = 6)),
        axis.text.y.right = element_text(colour = BRIEF_MUTE))
save_brief(p, file.path(fig, "replay_per_step.png"), width = 6.3, height = 2.9)

# pooled post-shutdown F1 with 95% bootstrap intervals, per policy and label delay
rec_lab <- c(frozen = "Frozen", recal_only = "Frozen, recalibrated threshold",
             every5_expanding = "Every 5 steps", every3_expanding = "Every 3 steps",
             every1_expanding = "Every step", every1_expanding_recal = "Every step + threshold",
             every1_sliding10 = "Every step, last 10 steps",
             every1_sliding5 = "Every step, last 5 steps",
             on_feature_psi_expanding = "On feature PSI", on_domain_auc_expanding = "On domain AUC",
             on_score_psi_expanding = "On score PSI", on_alert_rate_expanding = "On alert rate",
             on_perf_f1_expanding = "On delayed F1")
rec <- do.call(rbind, lapply(names(replay$totals), function(dk) {
  tot <- replay$totals[[dk]]$post_shutdown
  do.call(rbind, lapply(names(rec_lab), function(n) data.frame(
    delay = sub("delay", "", dk), policy = n, f1 = tot[[n]]$f1$estimate,
    lo = tot[[n]]$f1$ci95[[1]], hi = tot[[n]]$f1$ci95[[2]])))
}))
pre_f1 <- replay$totals[[dkey]]$post_shutdown[["_frozen_pre_shutdown"]]$f1
rec$policy <- factor(rec$policy, levels = rev(names(rec_lab)))
rec$delay <- factor(paste("delay", rec$delay), levels = paste("delay", 1:3))
p <- ggplot(rec, aes(f1, policy, colour = delay)) +
  geom_vline(xintercept = pre_f1, linetype = "dashed", linewidth = 0.4, colour = BRIEF_MUTE) +
  annotate("text", x = pre_f1 - 0.01, y = length(rec_lab) + 0.75, hjust = 1, size = 2.8,
           family = BRIEF_FONT,
           colour = BRIEF_MUTE, label = sprintf("frozen model before shutdown: %.3f", pre_f1)) +
  geom_errorbar(aes(xmin = lo, xmax = hi), width = 0, linewidth = 0.45,
                position = position_dodge(width = 0.65), orientation = "y") +
  geom_point(size = 1.5, position = position_dodge(width = 0.65)) +
  scale_colour_manual(values = c(BRIEF_PAL[["teal"]], BRIEF_PAL[["navy"]], BRIEF_PAL[["ochre"]]),
                      labels = c("label delay 1 step", "2 steps", "3 steps")) +
  scale_y_discrete(labels = rec_lab, expand = expansion(add = c(0.6, 1.1))) +
  scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2), expand = c(0, 0.01)) +
  labs(x = "Illicit F1 pooled over steps 43-49 (95% interval over steps and seeds)", y = NULL) +
  theme_brief(base_size = 9.5, grid = "x")
save_brief(p, file.path(fig, "recovery.png"), width = 6.3, height = 3.4)
