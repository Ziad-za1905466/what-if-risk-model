"""A risk model you can ask "what if?". All people are invented (see make_patients.py).

Run "python what_if.py".
"""
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from make_patients import make_patients

data = make_patients()
X = data.drop(columns=["person_id", "year", "disease_in_10y"])
y = data["disease_in_10y"]

# Most people are in the data three times. So split the people, not the rows:
# the model is never tested on somebody it already knows.
train_ids, test_ids = train_test_split(data["person_id"].unique(), test_size=0.25, random_state=42)
in_test = data["person_id"].isin(test_ids)
X_train, X_test = X[~in_test], X[in_test]
y_train, y_test = y[~in_test], y[in_test]

model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42),
)
model.fit(X_train, y_train)
auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

FIXED = ["age", "male"]
LIMITS = {"sysBP": (80, 220), "cholesterol": (100, 400), "bmi": (14, 60), "cigsPerDay": (0, 60), "bpMedicine": (0, 1)}


def risk(person):
    """Returns the predicted risk for a person, given their data as a Series."""
    return model.predict_proba(person.to_frame().T)[0, 1]


def what_if(person, changes):
    """Returns the predicted risk for a person, given their data as a Series,
    after changing some of their values.
    """
    person = person.copy()
    for feature, value in changes.items():
        if feature in FIXED:
            raise ValueError(f"{feature} is fixed and cannot be changed.")
        if feature not in X.columns:
            raise ValueError(f"{feature} is not a valid feature.")
        low, high = LIMITS.get(feature, (None, None))
        if low is not None and value < low:
            raise ValueError(f"{feature} cannot be lower than {low}.")
        if high is not None and value > high:
            raise ValueError(f"{feature} cannot be higher than {high}.")
        person[feature] = value
    return risk(person)


if __name__ == "__main__":
    print(f"AUC on {len(test_ids)} unseen people: {auc:.2f}")
    high_risk = X_test[model.predict_proba(X_test)[:, 1] > 0.35]
    person = high_risk.query("cigsPerDay >= 20 and bpMedicine == 0 and sysBP >= 140").dropna().iloc[0]
    print(person.to_string())
    print(f"Risk now: {risk(person):.0%}")
    print(f"Blood pressure 20 lower: {what_if(person, {'sysBP': person['sysBP'] - 20}):.0%}")
    print(f"No cigarettes: {what_if(person, {'cigsPerDay': 0}):.0%}")
    print(f"With blood pressure medicine: {what_if(person, {'bpMedicine': 1}):.0%}")
