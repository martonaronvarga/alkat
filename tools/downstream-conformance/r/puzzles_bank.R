# All five hierarchical fixed-effect subsets under two random structures.
# Print one canonical copy of the input for every engine or fit the full bank.
suppressPackageStartupMessages(library(BayesFactor))
stopifnot(packageVersion("BayesFactor") == "0.9.12-4.8")
options(BFprogress = FALSE, digits = 17)
data(puzzles)
stopifnot(all(xtabs(~ ID + shape + color, puzzles) == 1))
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
if (args[1] == "data") {
  d <- with(puzzles, data.frame(y=RT, id=as.integer(ID),
                                shape=as.integer(shape), color=as.integer(color)))
  write.table(d[order(d$id,d$shape,d$color),], row.names=FALSE, col.names=FALSE)
} else {
  set.seed(as.integer(args[1]))
  start <- proc.time()[["elapsed"]]
  for (random in c("ID", "ID + shape:ID + color:ID")) {
    for (fixed in c("1", "shape", "color", "shape + color", "shape * color")) {
      formula <- as.formula(paste("RT ~", fixed, "+", random))
      model <- lmBF(formula, data=puzzles, whichRandom="ID", method="importance",
                    iterations=100000, progress=FALSE)
      estimate <- extractBF(model, logbf=TRUE)
      stopifnot(nrow(estimate) == 1)
      cat(estimate$bf, estimate$error, "\n")
    }
  }
  cat(proc.time()[["elapsed"]] - start, "\n")
}
