# Sentiment of Vietnamese Student Feedback: do we need deep learning?

CO3117 Machine Learning, HK251 · Code: <https://github.com/WhooDuck1810/CO3117_HK251_BTL_Vietnamese-Feedback-Sentiment>

## Summary

- Eleven models were compared on UIT-VSFC (16,175 sentences, three classes). The main metric is macro-F1, because only 4% of the training sentences are neutral.
- The best classic model, a linear SVM on word n-grams, reaches **0.752**. The best neural model, a BiGRU with attention, reaches **0.764 ± 0.017** over three seeds.
- In paired tests the BiGRU is not reliably better than the SVM. The TextCNN is worse.
- If one classic model must be chosen, I choose the **linear SVM on TF-IDF word n-grams**.
- 113 test sentences are misclassified by every trained model. Many of them carry a label that a reader would dispute, so the corpus itself limits further gains.

## 1. Problem and motivation

Each semester a university collects thousands of free-text comments. Scores show *that* students are unhappy; comments show *why*. Nobody can read every comment in time, so a program that finds the negative ones is useful: staff read those first.

**Input:** one sentence. **Output:** negative, neutral or positive.

Three properties make the task interesting:

1. **Vietnamese.** Words are written as separate syllables, and negation (*không*, *chưa*) flips the meaning of the next word.
2. **Imbalance.** The neutral class is about twelve times smaller than each of the others.
3. **Short text.** The median sentence has 11 tokens.

## 2. Existing solutions

| Approach | Reported on UIT-VSFC | Source |
|---|---|---|
| Maximum entropy on n-grams (the authors' baseline) | F1 about 88% | Nguyen et al., 2018 [1] |
| Bi-LSTM with Word2Vec | F1 92.0% | Nguyen et al., 2019 [2] |
| PhoBERT, fine-tuned (community model) | macro-F1 0.833, accuracy 0.949 | Hugging Face model card [3] |

The first two papers and this report may average F1 differently, so the numbers should not be compared digit by digit. The table does show the order: linear models are strong, recurrent networks add a little, and a language model pretrained on much more Vietnamese text adds the most.

## 3. Approach

**Question.** With only this corpus and no pretrained model, how much does deep learning add?

**Data.** The official split is used: 11,426 training, 1,583 validation and 3,166 test sentences. No sentence appears in both training and test data. The corpus replaces lecturers' names with ids such as `wzjwz208`; I merge all of them into one token `person`, so that no model can learn that a certain lecturer receives good comments.

**Classic models.** Each uses word 1–2-grams, as counts for Naive Bayes and TF-IDF for the rest. Two variants add character 2–5-grams, which tolerate spelling errors.

- *Written from scratch in NumPy:* multinomial Naive Bayes, and softmax regression trained with mini-batch Adam. A unit test checks its gradient against finite differences, and others compare both models with scikit-learn.
- *From scikit-learn:* decision tree, random forest, logistic regression, linear SVM.

**Neural models.** Embeddings start from random values.

- *TextCNN* (Kim, 2014 [4]): convolutions of width 1–4, max pooling, 362 thousand parameters.
- *BiGRU with additive attention:* reads the sentence in both directions and learns which words matter, 339 thousand parameters.

**Fair comparison.** Hyper-parameters, early stopping and the choice of the "best classic model" use validation data only. Every model handles imbalance: class weights in the linear and neural models, class-balanced trees, and a prior option in Naive Bayes. Neural models are trained with three seeds.

## 4. Results

| Model | Validation macro-F1 | Test macro-F1 | Accuracy | Weighted F1 | F1 neg / neu / pos | Fit (s) |
|---|---|---|---|---|---|---|
| Majority class | 0.225 | 0.223 | 0.502 | 0.336 | 0.00 / 0.00 / 0.67 | 0.5 |
| Decision tree | 0.684 | 0.651 | 0.798 | 0.802 | 0.82 / 0.29 / 0.84 | 3.9 |
| Naive Bayes (scratch) | 0.751 | 0.678 | 0.858 | 0.853 | 0.87 / 0.26 / 0.90 | 0.5 |
| Random forest | 0.730 | 0.713 | 0.846 | 0.849 | 0.87 / 0.39 / 0.88 | 5.0 |
| Logistic regression, words | 0.786 | 0.742 | 0.886 | 0.887 | 0.91 / 0.40 / 0.92 | 1.8 |
| Softmax regression (scratch) | 0.777 | 0.746 | 0.888 | 0.889 | 0.91 / 0.41 / 0.92 | 3.7 |
| Logistic regression, words+chars | 0.769 | 0.747 | 0.877 | 0.883 | 0.90 / 0.43 / 0.92 | 4.7 |
| Linear SVM, words+chars | 0.789 | 0.751 | 0.895 | 0.892 | 0.91 / 0.42 / 0.92 | 3.8 |
| **Linear SVM, words** | 0.789 | **0.752** | 0.894 | 0.890 | 0.91 / 0.43 / 0.92 | 0.6 |
| TextCNN (3 seeds) | 0.791 | 0.729 ± 0.017 | 0.877 | 0.874 | 0.90 / 0.38 / 0.91 | 155 |
| **BiGRU + attention (3 seeds)** | 0.803 | **0.764 ± 0.017** | 0.897 | 0.896 | 0.91 / 0.45 / 0.93 | 284 |

Fit times were measured on a laptop CPU while other programs were running. Read them as orders of magnitude.

Accuracy hides the hard part: always answering "positive" is already right half the time, and the best models reach 89 to 90%. The neutral class separates them, with F1 between 0.26 and 0.45.

![Confusion matrices](figures/confusion.png)

## 5. How much does deep learning add?

Each neural run is compared with the linear SVM on the same 3,166 test sentences. The McNemar test uses the sentences that exactly one of the two models gets right. The interval is a 95% paired bootstrap of the macro-F1 difference.

| Run | Only the network is right | Only the SVM is right | McNemar p | Macro-F1 difference |
|---|---|---|---|---|
| BiGRU, seed 0 | 122 | 94 | 0.066 | +0.027 [+0.003, +0.052] |
| BiGRU, seed 1 | 98 | 111 | 0.41 | −0.006 [−0.031, +0.018] |
| BiGRU, seed 2 | 100 | 84 | 0.27 | +0.015 [−0.008, +0.039] |
| TextCNN, seed 0 | 86 | 142 | 0.0003 | −0.031 [−0.057, −0.006] |
| TextCNN, seed 1 | 70 | 146 | < 0.0001 | −0.035 [−0.061, −0.010] |
| TextCNN, seed 2 | 75 | 101 | 0.059 | −0.004 [−0.026, +0.019] |

**The BiGRU adds about 0.01 macro-F1 on average, and one of its three seeds is worse than the SVM.** Changing the random seed moves the score more than changing from the SVM to the BiGRU. That is not evidence of a real advantage.

Why so little?

- **Most of the signal is in single words.** The strongest features of the logistic regression for the negative class are *chưa* (not yet), *cần* (needs), *không* (not) and *khó* (hard); for the positive class *rất* (very), *tốt* (good), *vui* (fun) and *nhiệt tình* (enthusiastic). A linear model needs nothing else.
- **Word pairs already cover short negation.** *không tốt* is one feature.
- **Neural models lack data here.** With random embeddings they must learn word meanings from 11 thousand sentences.

![Learning curve](figures/learning_curve.png)

The learning curve trains the SVM (words+chars) and the TextCNN on random subsets, three per size. They are equal up to about 2,000 sentences, and then the SVM moves ahead. Both still improve at the right edge, so more labelled data would help either. The TextCNN scores 0.737 here and 0.729 in the main table: the subsets change the order of the training data, which acts like another seed.

I expected the BiGRU to win on sentences with *nhưng* ("but"), where order matters. It did not: both models reach 81% accuracy on those 121 sentences. The BiGRU is slightly better on sentences of six words or more, and slightly worse on shorter ones.

**When would deep learning be worth it?** When it brings knowledge from outside the corpus. The PhoBERT result in section 2 suggests a gain of about 0.07 macro-F1. I did not run PhoBERT myself, so this is a pointer for future work and not a finding of this report.

## 6. If one classic model must be chosen

**Linear SVM on TF-IDF word 1–2-grams.**

1. **It is the best classic model on validation data** (0.789) and also on test data.
2. **It fits the shape of the data.** Text gives thousands of sparse features and few examples per feature. A linear boundary with L2 regularisation suits that. Trees split on one rare word at a time, which explains the scores of the decision tree and the random forest.
3. **It is cheap.** It trains in under a second, so it can be retrained every semester.
4. **It can be explained.** Each prediction is a sum of word weights that staff can inspect.

Why not the others? Naive Bayes counts correlated words twice and nearly ignores the neutral class (F1 0.26). Logistic regression is almost equal, and is the better choice when a calibrated probability is needed. Character n-grams cost six times more training time and add nothing measurable.

## 7. Error analysis

Every trained model, 14 in total counting seeds, misclassifies the same 113 test sentences (3.6%). They include 49 of the 167 neutral sentences. I read 45 of them. Three patterns repeat:

- **Disputable labels.** *"hay giải theo cách của mình, chưa giải thích được nhiều thắc mắc của sinh viên"* (does not answer many questions) is labelled positive. *"làm bài giảng sinh động"* (makes lectures lively) is labelled negative.
- **Neutral or mild praise?** *"thầy dạy đủ nội dung bài học"* (covers the whole lesson) is labelled neutral, and all but one of the models say positive.
- **Negative words in praise.** *"giọng nói của thầy truyền cảm, không gây cảm giác buồn ngủ"* (his voice does not make you sleepy) contains *không* and *buồn ngủ*, and every model says negative. This is the pattern that a better model could fix.

The first two patterns suggest that part of the remaining error is label noise. Two annotators labelling a sample again would measure how much.

## 8. Limits

- One corpus from one university. Other schools and other platforms may differ.
- Three seeds show that the variation is large, but measure it only roughly.
- Six paired tests were made without correction for multiple comparisons. The conclusion does not depend on a single p-value.
- The neural models received less tuning than the classic ones: their settings are common defaults, not a grid search.

## 9. Conclusion

For short feedback sentences and a corpus of this size, a linear SVM matches neural networks trained from scratch, at a fraction of the cost. The next steps with the best expected return are a pretrained Vietnamese language model and a second look at the neutral labels.

## References

1. K. V. Nguyen, V. D. Nguyen, P. X.-V. Nguyen, T. T.-H. Truong, N. L.-T. Nguyen. *UIT-VSFC: Vietnamese Students' Feedback Corpus for Sentiment Analysis.* KSE 2018, pp. 19–24. [Dataset page](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback)
2. *Deep Learning versus Traditional Classifiers on Vietnamese Students' Feedback Corpus.* [arXiv:1911.07223](https://arxiv.org/abs/1911.07223)
3. [BaoNhan/phobert-base-UITVSFC-S](https://huggingface.co/BaoNhan/phobert-base-UITVSFC-S), model card.
4. Y. Kim. *Convolutional Neural Networks for Sentence Classification.* EMNLP 2014. [arXiv:1408.5882](https://arxiv.org/abs/1408.5882)
