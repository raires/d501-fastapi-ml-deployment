# Model Card: Census Income Classifier

## Model Details

This project uses a scikit-learn `RandomForestClassifier` to predict the binary income
label in the provided Census Income dataset. It uses 100 trees and a fixed random seed
of 42. Categorical inputs are one-hot encoded, and the salary label is binarized for
training.

## Intended Use

This model is intended for educational demonstration of a tabular classification
workflow, including training, evaluation, slice analysis, and API inference. It is not
intended for employment, lending, insurance, eligibility, or other consequential
decisions about individuals.

## Training Data

The model is trained using `data/census.csv` included with the project starter. The
target column is `salary`; the remaining census attributes are model inputs. Text values
are trimmed before splitting and preprocessing.

## Evaluation Data

The data is split into training and test sets with an 80/20 ratio, stratified by the
`salary` label, using random seed 42. The evaluation script also reports metrics for
individual values of the categorical input features in `slice_output.txt`.

## Metrics

The training script computed precision, recall, and F1 on the held-out test set:

- Precision: 0.7353
- Recall: 0.6378
- F1: 0.6831

## Ethical Considerations

The data contains sensitive and socially meaningful attributes, including race, sex,
and country of origin. Their use can reproduce or amplify historical inequities. The
model's predictions should not be used to make decisions about people.

## Caveats and Recommendations

This is a classroom model trained on the supplied dataset. Its labels and patterns may
reflect the data collection context and historical biases, and performance can vary
across demographic slices. Metrics do not establish fairness, causation, or suitability
for real-world deployment. Review the slice results and limitations before interpreting
any prediction.
