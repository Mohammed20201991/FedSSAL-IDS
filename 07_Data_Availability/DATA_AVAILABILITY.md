# Data Availability and Preprocessing Record

## Primary dataset: Edge-IIoTset

The primary experiments use the public Edge-IIoTset file `ML-EdgeIIoT-dataset.csv`.

Observed in the executed pipeline:
- raw rows: 157,800
- exact duplicates removed: 814
- unique rows retained: 156,986
- target: `Attack_type`
- target classes: 15
- retained leakage-resistant features after preprocessing: 31

The preprocessing explicitly excludes direct identifiers and content-bearing or leakage-prone fields, including raw IP addresses, frame timestamps, HTTP content/URI fields, DNS query names, MQTT message/topic content, raw TCP acknowledgement/sequence information, checksums, and `tcp.payload`. The latter was specifically removed after audit because it is content-bearing and contains an extreme encoded value that destabilizes scaling.

Missing numeric values are median-imputed. Constant columns are removed. Winsorization limits (0.1th and 99.9th percentiles) and standardization parameters are estimated from the training partition only.

## External dataset: ToN-IoT network data

The independent replication uses the public ToN-IoT network CSV, expected by the supplied code as `train_test_network.csv`.

Observed in the executed pipeline:
- raw rows: 211,043
- exact duplicates removed: 20,569
- unique rows retained: 190,474
- target: `type`
- target classes: 10
- retained features: 18

Dataset-specific identifier/content fields are excluded. Edge-IIoT preprocessing statistics are never reused on ToN-IoT. Thus the external experiment is an independent protocol replication, not direct cross-feature transfer.

## Why raw datasets are not included in this ZIP

The datasets are public benchmark resources and are comparatively large. To avoid redistributing third-party benchmark data unnecessarily, this package supplies exact filenames, preprocessing rules, experiment code, seeds, and result summaries. Researchers should obtain the datasets from their official/public distribution sources and run the supplied code locally.
