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
