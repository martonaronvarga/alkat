//! Law-specific qualification of native affine sampling kernels. Keep the
//! eligibility checks and the diagnostic reasons on the same execution path.
use super::{
    AffineOffset, AffinePredictor, AffineRows, BernoulliLogit, BoundedLikelihoodEvaluation,
    LikelihoodScalar, LogitGroups, Normal, NormalFactor, PoissonLog, PreparedGroupedNormal,
    PreparedReferenceNormal,
};
use crate::modeling::regression::{BernoulliLogitRegression, PoissonLogRegression, normal_rows};
use alkat_core::model::assembly::{
    LikelihoodRoute, LikelihoodSamplingRequest, PreparedLikelihoodSampling,
    SamplingRejection as Reject, SamplingRule, SamplingStrategy,
};
use alkat_math::gemm::MatrixArithmetic;

pub(in crate::modeling) fn replay_safe(
    metadata: &alkat_core::model::assembly::PrimitiveMetadata,
) -> bool {
    metadata.descriptor::<NormalFactor>().is_some()
}

fn ordered(kernel: Box<BoundedLikelihoodEvaluation>) -> PreparedLikelihoodSampling {
    PreparedLikelihoodSampling::Ordered {
        kernel,
        replay_safe,
    }
}

fn ordered_rows(predictor: &AffinePredictor, kernel: &'static str) -> SamplingRule {
    SamplingRule {
        kernel,
        strategy: SamplingStrategy::Rows,
        route: LikelihoodRoute::Ordered,
        rows: predictor.rows,
        // Scores owns one sum and correction per column.
        scratch_bytes: predictor
            .coefficients
            .len()
            .saturating_mul(2 * size_of::<f64>()),
    }
}

fn reuse(request: LikelihoodSamplingRequest<'_>, minimum: usize) -> Result<(), Reject> {
    if request.expected_evaluations < minimum {
        return Err(Reject::Reuse { minimum });
    }
    Ok(())
}

fn ordered_shape(
    predictor: &AffinePredictor,
    request: LikelihoodSamplingRequest<'_>,
) -> Result<(), Reject> {
    if predictor.coefficients.len() != 2 || !(128..=512).contains(&predictor.rows) {
        return Err(Reject::Shape);
    }
    checked_affine_rows(predictor, request)
}

fn checked_affine_rows(
    predictor: &AffinePredictor,
    request: LikelihoodSamplingRequest<'_>,
) -> Result<(), Reject> {
    checked_link_inputs(predictor, request, 1)
}

fn checked_link_inputs(
    predictor: &AffinePredictor,
    request: LikelihoodSamplingRequest<'_>,
    factors: usize,
) -> Result<(), Reject> {
    checked_row_context(predictor, request, predictor.coefficients.len(), factors)?;
    if !matches!(
        predictor.offset,
        AffineOffset::None
            | AffineOffset::Rows(_)
            | AffineOffset::Scalar(LikelihoodScalar::Fixed(_))
    ) {
        return Err(Reject::Parameters);
    }
    reuse(request, 1_024)
}

fn checked_row_context(
    predictor: &AffinePredictor,
    request: LikelihoodSamplingRequest<'_>,
    parameters: usize,
    factors: usize,
) -> Result<(), Reject> {
    if request.likelihood_factors != factors
        || request.retained_nodes > 64
        || request.retained_factors > parameters.saturating_add(factors)
    {
        return Err(Reject::Shape);
    }
    if predictor.matrix.is_accelerated() {
        return Err(Reject::MatrixPolicy);
    }
    Ok(())
}

fn ordered_link(
    predictor: &AffinePredictor,
    request: LikelihoodSamplingRequest<'_>,
) -> Result<(), Reject> {
    ordered_shape(predictor, request)?;
    compensated(predictor)
}

fn compensated(predictor: &AffinePredictor) -> Result<(), Reject> {
    if predictor.matrix.requested().arithmetic != MatrixArithmetic::Compensated {
        return Err(Reject::MatrixPolicy);
    }
    Ok(())
}

// Keep the wider study separate from ordinary dispatch and the three
// two-column portfolios. The tensor plan checks its own supported widths
// and the identity of the complete immutable matvec -> law -> sum site.
#[cfg(alkat_l42_joint)]
fn tile_shape(
    predictor: &AffinePredictor,
    request: LikelihoodSamplingRequest<'_>,
) -> Result<(), Reject> {
    if request.ordered_portfolio() {
        return ordered_link(predictor, request);
    }
    if !(128..=10_000).contains(&predictor.rows) {
        return Err(Reject::Shape);
    }
    checked_affine_rows(predictor, request)?;
    compensated(predictor)
}

#[cfg(alkat_l42_joint)]
pub(super) fn shared_shape(
    predictor: &AffinePredictor,
    request: LikelihoodSamplingRequest<'_>,
) -> Result<(), Reject> {
    if request.likelihood_factors < 2 || !(128..=10_000).contains(&predictor.rows) {
        return Err(Reject::Shape);
    }
    checked_link_inputs(predictor, request, request.likelihood_factors)?;
    compensated(predictor)
}

fn link_row_shape(
    predictor: &AffinePredictor,
    request: LikelihoodSamplingRequest<'_>,
) -> Result<(), Reject> {
    #[cfg(alkat_l42_joint)]
    if request.registered_rows(predictor.coefficients.len()) {
        return tile_shape(predictor, request);
    }
    ordered_link(predictor, request)
}

#[cfg(alkat_l42_joint)]
fn live_shape(
    predictor: &AffinePredictor,
    request: LikelihoodSamplingRequest<'_>,
) -> Result<(), Reject> {
    let AffineOffset::Grouped { effects, .. } = &predictor.offset else {
        return ordered_link(predictor, request);
    };
    // Keep the fixed-row portfolio's calibration population unchanged.
    if request.ordered_portfolio()
        || predictor.coefficients.len() != 2
        || !(128..=512).contains(&predictor.rows)
    {
        return Err(Reject::Shape);
    }
    checked_row_context(predictor, request, effects.len().saturating_add(2), 1)?;
    compensated(predictor)?;
    reuse(request, 1_024)
}

pub(super) fn prepare_automatic_logit(
    predictor: &AffinePredictor,
    rows: &AffineRows<BernoulliLogit>,
    request: LikelihoodSamplingRequest<'_>,
) -> Option<PreparedLikelihoodSampling> {
    let eligible = ordered_link(predictor, request);
    let prepared = || {
        rows.logit_groups
            .get_or_init(|| LogitGroups::prepare(predictor, &rows.events))
            .as_ref()
            .ok_or(Reject::InsufficientRepetition)
    };
    // Only the typed Boolean registration can offer these specializations.
    // Preserve the original pricing tie order for automatic requests.
    #[cfg(alkat_l42_joint)]
    {
        use crate::modeling::regression::logit_groups::{LiveRows, PartialRows};
        use SamplingStrategy::{
            AffineTilesV1, LiveRowsV1, NarrowTilesV1, PartialRowsV1, RepeatedRowsV1,
        };
        let order: &[SamplingStrategy] = if request.ordered_portfolio() {
            &[LiveRowsV1, RepeatedRowsV1, PartialRowsV1, NarrowTilesV1]
        } else {
            &[
                AffineTilesV1,
                NarrowTilesV1,
                RepeatedRowsV1,
                PartialRowsV1,
                LiveRowsV1,
            ]
        };
        for &strategy in order {
            let kernel = match strategy {
                LiveRowsV1 if request.requests_ordered_rule(strategy) => {
                    let ceiling = LogitGroups::replay_bytes(predictor.rows);
                    request.try_live_rows(
                        SamplingRule {
                            kernel: "bernoulli-logit.live-rows.v1",
                            strategy,
                            route: LikelihoodRoute::Ordered,
                            rows: predictor.rows,
                            scratch_bytes: ceiling,
                        },
                        LiveRows::MIN_BYTES,
                        || live_shape(predictor, request),
                        |bytes| {
                            let prepare = || LiveRows::prepare(predictor, &rows.events, bytes);
                            // Never let a small first request constrain a later target.
                            let plan = if bytes == ceiling {
                                rows.live_rows.get_or_init(prepare).clone()
                            } else {
                                prepare()
                            }
                            .ok_or(Reject::InsufficientRepetition)?;
                            let storage = plan.storage();
                            if request.ordered_portfolio()
                                && predictor.rows - storage.2 < predictor.rows.div_ceil(8)
                            {
                                return Err(Reject::InsufficientRepetition);
                            }
                            Ok((
                                plan.bind(predictor.coefficients.clone(), &rows.events),
                                storage,
                            ))
                        },
                    )
                }
                RepeatedRowsV1 if request.requests_ordered_rule(strategy) => request.try_rule(
                    SamplingRule {
                        kernel: "bernoulli-logit.repeated-rows.v1",
                        strategy,
                        route: LikelihoodRoute::Ordered,
                        rows: predictor.rows,
                        scratch_bytes: LogitGroups::replay_bytes(predictor.rows),
                    },
                    || eligible,
                    || Ok(prepared()?.bind_ordered(predictor.coefficients.clone(), &rows.events)),
                ),
                PartialRowsV1 if request.requests_ordered_rule(strategy) => request.try_rule(
                    SamplingRule {
                        kernel: "bernoulli-logit.partial-rows.v1",
                        strategy,
                        route: LikelihoodRoute::Ordered,
                        rows: predictor.rows,
                        scratch_bytes: LogitGroups::replay_bytes(predictor.rows),
                    },
                    || eligible,
                    || {
                        let partial = rows
                            .partial_rows
                            .get_or_init(|| PartialRows::prepare(predictor, &rows.events))
                            .as_ref()
                            .ok_or(Reject::InsufficientRepetition)?;
                        // Without prices, require a material reduction in link work.
                        // Explicit or separately priced requests can test smaller gains.
                        if request.ordered_portfolio()
                            && partial.saved() < predictor.rows.div_ceil(8)
                        {
                            return Err(Reject::InsufficientRepetition);
                        }
                        Ok(partial.bind(predictor.coefficients.clone(), &rows.events))
                    },
                ),
                AffineTilesV1 => request.try_ordered_tiles(
                    predictor,
                    strategy,
                    "bernoulli-logit.affine-tiles.v1",
                    tile_shape(predictor, request),
                ),
                NarrowTilesV1 => request.try_ordered_tiles(
                    predictor,
                    strategy,
                    "bernoulli-logit.narrow-tiles.v1",
                    tile_shape(predictor, request),
                ),
                _ => None,
            };
            if let Some(kernel) = kernel {
                return Some(ordered(kernel));
            }
        }
    }
    let groups = SamplingRule {
        kernel: "bernoulli-logit.groups",
        strategy: SamplingStrategy::Summary,
        route: LikelihoodRoute::Ordered,
        rows: predictor.rows,
        scratch_bytes: 0,
    };
    request
        .try_rule(
            groups,
            || {
                eligible?;
                // Only the absolute budget enters the repeated-sum certificate.
                if request.budget.iter().any(|entry| entry[0] < 1e-8) {
                    return Err(Reject::Budget);
                }
                Ok(())
            },
            || Ok(ordered(prepared()?.bind(predictor.coefficients.clone()))),
        )
        .or_else(|| {
            request.try_rule(
                ordered_rows(predictor, "bernoulli-logit.rows"),
                || link_row_shape(predictor, request),
                || {
                    BernoulliLogitRegression::bind_ordered(predictor, &rows.events)
                        .map(ordered)
                        .ok_or(Reject::Preparation)
                },
            )
        })
}

pub(super) fn prepare_automatic_poisson(
    predictor: &AffinePredictor,
    rows: &AffineRows<PoissonLog>,
    request: LikelihoodSamplingRequest<'_>,
) -> Option<PreparedLikelihoodSampling> {
    #[cfg(alkat_l42_joint)]
    if !request.ordered_portfolio() {
        for (strategy, name) in [
            (
                SamplingStrategy::AffineTilesV1,
                "poisson-log.affine-tiles.v1",
            ),
            (
                SamplingStrategy::NarrowTilesV1,
                "poisson-log.narrow-tiles.v1",
            ),
        ] {
            if let Some(kernel) =
                request.try_ordered_tiles(predictor, strategy, name, tile_shape(predictor, request))
            {
                return Some(ordered(kernel));
            }
        }
    }
    request.try_rule(
        ordered_rows(predictor, "poisson-log.rows"),
        || link_row_shape(predictor, request),
        || {
            PoissonLogRegression::bind_ordered(predictor, &rows.events)
                .map(ordered)
                .ok_or(Reject::Preparation)
        },
    )
}

pub(in crate::modeling) fn normal_budget(
    request: LikelihoodSamplingRequest<'_>,
) -> Result<(), Reject> {
    if request.budget.iter().flatten().any(|&entry| entry < 1e-8) {
        return Err(Reject::Budget);
    }
    Ok(())
}

pub(super) fn prepare_automatic_normal(
    predictor: &AffinePredictor,
    rows: &AffineRows<Normal>,
    request: LikelihoodSamplingRequest<'_>,
) -> Option<PreparedLikelihoodSampling> {
    let p = predictor.coefficients.len();
    let pair = request.likelihood_factors == 2;
    if !pair && let AffineOffset::Grouped { effects, .. } = &predictor.offset {
        #[cfg(alkat_l42_joint)]
        let strategy = if request.requests_ordered_rule(SamplingStrategy::GroupedNormalV1) {
            SamplingStrategy::GroupedNormalV1
        } else {
            SamplingStrategy::Summary
        };
        #[cfg(not(alkat_l42_joint))]
        let strategy = SamplingStrategy::Summary;
        let rule = SamplingRule {
            kernel: "normal.grouped-square-root",
            strategy,
            route: LikelihoodRoute::Ordered,
            rows: predictor.rows,
            scratch_bytes: PreparedGroupedNormal::sampling_scratch_bytes(p, effects.len()),
        };
        return request.try_rule(
            rule,
            || {
                // Only an explicit experiment can request the existing bounded
                // evaluator outside the measured automatic portfolio.
                if strategy == SamplingStrategy::Summary {
                    if (p, effects.len(), predictor.rows) != (2, 4, 8_192)
                        || request.constrained_dimension != 7
                        || request.retained_nodes > 64
                        || request.retained_factors > 5
                    {
                        return Err(Reject::Shape);
                    }
                    if !matches!(rows.scale, Some(LikelihoodScalar::Parameter { .. })) {
                        return Err(Reject::Parameters);
                    }
                }
                if predictor.matrix.is_accelerated() {
                    return Err(Reject::MatrixPolicy);
                }
                normal_budget(request)?;
                if strategy == SamplingStrategy::Summary {
                    reuse(request, 1_024)?;
                }
                Ok(())
            },
            || {
                AffineRows::<Normal>::bind_grouped(predictor, rows)
                    .map(ordered)
                    .ok_or(Reject::Preparation)
            },
        );
    }

    let rule = SamplingRule {
        kernel: "normal.square-root",
        strategy: SamplingStrategy::Summary,
        route: if pair {
            LikelihoodRoute::Pair
        } else {
            LikelihoodRoute::Isolated
        },
        rows: predictor.rows,
        scratch_bytes: 0,
    };
    let root = request.try_rule(
        rule,
        || {
            if pair {
                // The paired cut checks the combined bound at every point.
                if (p, predictor.rows) != (2, 256)
                    || !(3..=4).contains(&request.constrained_dimension)
                    || request.retained_nodes > 64
                    || request.retained_factors > 3
                {
                    return Err(Reject::Shape);
                }
                reuse(request, 1_024)?;
            } else {
                // ELTE 2784647: one call above the largest paired crossover at
                // each measured shape. Do not interpolate to unmeasured shapes.
                let minimum = match (p, predictor.rows) {
                    (2, 256) => 7,
                    (2, 2_048) => 6,
                    (2, 8_192) => 5,
                    (8, 256) => 24,
                    (8, 2_048) => 19,
                    (8, 8_192) => 16,
                    _ => return Err(Reject::Shape),
                };
                if !request.isolated || request.constrained_dimension != p + 1 {
                    return Err(Reject::Boundary);
                }
                normal_budget(request)?;
                reuse(request, minimum)?;
            }
            if !matches!(predictor.offset, AffineOffset::None)
                || !matches!(rows.scale, Some(LikelihoodScalar::Parameter { .. }))
            {
                return Err(Reject::Parameters);
            }
            if predictor.matrix.is_accelerated() {
                return Err(Reject::MatrixPolicy);
            }
            Ok(())
        },
        || {
            let candidate = PreparedReferenceNormal::new(
                predictor,
                &rows.events,
                rows.scale.ok_or(Reject::Parameters)?,
                request.constrained_dimension,
            )
            .ok_or(Reject::Preparation)?;
            Ok(PreparedLikelihoodSampling::Isolated {
                kernel: candidate.bind_bounded_evaluation(),
                replay_safe,
            })
        },
    );
    if pair || root.is_some() {
        return root;
    }
    request.try_rule(
        ordered_rows(predictor, "normal.rows"),
        || {
            normal_budget(request)?;
            ordered_shape(predictor, request)?;
            Ok(())
        },
        || {
            normal_rows::prepare(
                predictor,
                &rows.events,
                rows.scale.ok_or(Reject::Parameters)?,
                request.constrained_dimension,
            )
            .map(ordered)
            .ok_or(Reject::Preparation)
        },
    )
}
