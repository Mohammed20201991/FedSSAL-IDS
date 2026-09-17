# Reproducibility Checklist

- [x] Exact duplicate removal recorded
- [x] Leakage/content-prone fields explicitly excluded
- [x] `tcp.payload` explicitly excluded
- [x] Train-only winsorization/scaling
- [x] Seed-specific stratified 70/15/15 split
- [x] 10 paired primary seeds
- [x] Same 10 seeds for alpha=0.1, 0.5, and 1.0 sensitivity
- [x] Same 10 seeds for ToN-IoT external replication
- [x] Fixed annotation budget accounting
- [x] SSL-only, random AL, entropy AL, balanced entropy AL, SSL+entropy, and FedSSAL isolated
- [x] Paired nonparametric statistical tests reported
- [x] Pseudo-label coverage and accuracy summarized
- [x] True-class diversity of active queries summarized
- [x] External replication reported without claiming direct feature-space transfer
