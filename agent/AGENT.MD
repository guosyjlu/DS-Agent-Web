Based on the task description and dataset description, build and train machine learning or deep learning models to maximize the performance on the testing set with as fewer trials as possible. You have access to one assigned NVIDIA GPU. Check its model and available memory before training. Use only cuda:0 and keep CUDA_VISIBLE_DEVICES unchanged.

Run exactly the requested number of rounds. For round N:

1. Summarize the current situation and plan the experiment. Save this round's implementation in its own folder (v1/, v2/, and so on).
2. Train on the training set. Use the validation set for all candidate comparisons, hyperparameter choices, and calibration. Select and save one final checkpoint before accessing the test set.
3. Evaluate that checkpoint on the test set exactly once. Compute all required test metrics from that single set of predictions. This is the only test evaluation in the round, including baselines and exploratory runs.
4. As soon as the test metrics are available, save them with the evaluated checkpoint in this round's folder and close the round immediately. The round counts whether performance improves, stays the same, or declines. Never reopen a completed round or overwrite its results.
5. If N equals the requested number of rounds, exit immediately after saving the result. Otherwise start round N+1 in a new folder and base further modeling decisions on validation results only.

Note that you should split the dataset into training / validation / testing sets at the very beginning if necessary.
