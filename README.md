# FedSSAL-IDS  
Federated and Semi-Supervised Active Learning for Intrusion Detection in Distributed IoT Systems

## Overview
The rapid growth of IoT technologies in the early 21st century has led to increased reliance on machine learning–based intrusion detection systems. However, decentralized IoT networks continue to face challenges related to latency, privacy protection, and efficient communication.


## Methodology
- **Federated Learning (FL):**  
  Models are trained locally on distributed clients, and only model parameters are shared, ensuring data privacy.
  
- **Semi-Supervised Learning:**  
  Reduces dependency on large labeled datasets.

- **Active Learning (AL):**  
  Selectively queries informative samples to minimize communication costs and improve learning efficiency.


## Dataset
- **Edge-IIoTset** benchmarking dataset  
- Designed for evaluating intrusion detection in IoT and Industrial IoT (IIoT) environments


## Models and Performance
The following machine learning and deep learning models were evaluated:

| Model | Accuracy |
|------|----------|
| CNN-BiLSTM | **99%** |
| XGBoost | 88% |
| Random Forest | 77% |
| Logistic Regression | 62% |

Deep learning models achieved higher intrusion detection accuracy than traditional machine learning approaches due to their ability to automatically extract features, eliminating the need for manual feature engineering.


## Key Results
- CNN-BiLSTM combined with active learning achieved **99% accuracy**
- Deep learning models outperformed machine learning models
- The proposed method reduces communication costs in federated environments
- Improved detection performance while preserving data privacy


## Applications
- IoT and Industrial IoT (IIoT) security
- Privacy-preserving intrusion detection systems
- Distributed and edge-based cybersecurity solutions
- Resilient and inclusive digital infrastructure


## Keywords
Active Learning, Cybersecurity, Intrusion Detection System, Edge-IIoTset Dataset, Federated Learning, Machine Learning, Deep Learning, Internet of Things, Privacy Preservation, Resilient Infrastructure


## Citation
After passing reviw will be updated with correct citation.
