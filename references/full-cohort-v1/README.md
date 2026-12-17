# Full-cohort results

`fan.json` and `svfap.json` are the original final reports, not modified. They were created with
earlier research code, version 0.8.2.dev1, source SHA256
`3c538d8fdfea26ab12ff1ac1e578987fcecf7d1def5a958eea77dabae3e03bef`. Version 0.8.2.dev1 in this
repository has a different hash. `provenance.json` describes the reports. `metrics.json`, `*-cost.json`,
`*-protocol.json` and `comparison.json` were derived from them.

```bash
sha256sum -c SHA256SUMS
ferrep audit-final fan.json
ferrep audit-final svfap.json
ferrep compare-finals fan.json svfap.json
```

## Results

| Method | RAVDESS UAR | CREMA-D UAR | DFEW UAR | Total time |
|---|---:|---:|---:|---:|
| FAN | 57.29% | 47.81% | 47.83% | 20 h 50 min 12 s |
| SVFAP | 85.42% | 74.12% | 61.13% | 20 h 29 min 00 s |

The test sets have 176, 456 and 2341 clips, all of them were classified. The shared preparation took
40372.56 s and is included in the time of both methods.

Limitations:

- one seed and one split; DFEW fold 1 without actor or movie identities,
- RAVDESS has 4 and CREMA-D 19 test actors,
- the test results had been seen before the final runs,
- the protocols were adapted to the benchmark and differ from those in the original papers.

## Comparing a new method

Another method can be compared with these reports only on the same prepared data and protocols: classes,
splits, seed, preparation and evaluation policy. The numbers of epochs may differ. The data and the cache
are not included. A new preparation may give a different cache identity; then the reports are not
comparable and both methods have to be run on the new data. Do not change hashes to make them match.

```bash
ferrep compare-finals fan.json /runs/my-method/report.json
```

The reports contain the predictions for every clip, the training histories and the hardware, including
the GPU UUID. They contain no images, code, weights, user names or paths.
