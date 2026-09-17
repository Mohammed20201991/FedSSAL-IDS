# Code Notes

`fedssal_numpy.py` contains the actual NumPy MLP/FedAvg experiment implementation used for the corrected runs. The model is a 128-64 ReLU MLP with mini-batch Adam. It saves validation histories, pseudo-label logs, active-query logs, and client-by-class distributions for each run.

The historical staged experiment script initially ran five seeds at alpha=0.1/1.0 and three ToN-IoT seeds. `complete_confirmatory.py` was then executed to complete those secondary experiments to all 10 seeds. The manuscript and bundled result summaries use the completed 10-seed values.

Do not substitute the two earlier notebooks in the conversation for this code: those notebooks implement older/different workflows and were not used to generate the confirmatory results reported in the revised manuscript.
