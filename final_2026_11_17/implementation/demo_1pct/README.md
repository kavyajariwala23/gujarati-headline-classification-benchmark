# Live 1% TF-IDF + LinearSVC demo

Open the VS Code terminal and run this command from any directory:

```powershell
python D:\College\SEM7\NLP_Research\final_2026_11_17\implementation\demo_1pct\run_svm_demo.py
```

The Python script calls the original research runner. It checks the training and validation file hashes against the saved manifests, uses the exact seed-13 subset of **265 labeled training rows**, and evaluates all nine combinations of word n-gram range and SVM `C` on **3,203 clean validation rows**. It writes validation metrics and symbolic time and space complexity to `live_svm_seed13_1pct_validation.json`, then checks that the selected Macro-F1 reproduces the frozen research result.

Expected selection: unigrams, `C=10`, validation Macro-F1 **0.554330**, validation accuracy **0.565095**. These are validation scores; the paper's held-out clean-test score is separate.

Suggested explanation: “This is one actual training run from our published experiment. TF-IDF learns its vocabulary from the selected training rows. LinearSVC trains nine candidate settings, and clean-validation Macro-F1 chooses one. The saved manifests ensure we use the same subset and clean validation population as the paper.”
