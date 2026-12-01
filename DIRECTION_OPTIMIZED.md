# Predicting the next TX futures close against accuracy-tuned Black 76

## Historical test protocol

The primary comparison counts correct up or down forecasts for the next regular close of the same monthly TX future. The challenger and Black 76 use the same eligible origins, training dates, chronological validation quarters, accuracy objective, four candidate minority fractions (10%, 20%, 35% and 50%), threshold estimator and tie-breaks. Both issue a direction at every eligible origin. The comparator uses the published Black 76 probability and calibration procedure. On the three previously scored periods its calls must reproduce the published accuracy-tuned calls date by date.

January 2009 through December 2011 is reserved for a separate historical test. Its fitting data cover January 2006 through December 2008. The six validation quarters start in July 2007. Only outcomes strictly earlier than each validation quarter may enter its fit. The test inputs start in October 2008 to warm up causal features. The model specification and fitted profiles will be fixed before scoring the reserved period. The previously published 2015–2017, 2020–2022 and 2024–2026 periods are retrospective comparisons for this optimization.

The target uses the origin contract's regular-session last trades. Display the counts of up and down moves called correctly, always-up results, and wins and losses on dates when the two rules disagree. Report a paired 95% circular block-bootstrap interval for the accuracy difference using ten-session blocks, 5,000 resamples and seed 7603. Score and report the reserved period regardless of the sign of its result.
