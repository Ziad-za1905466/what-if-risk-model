# What if? A risk model you can ask questions

A small model that gives a person's risk of heart disease in the next ten years, and a function that answers questions such as "what if this person stopped smoking?"

**All 4,000 people are invented**, so there is no patient data here. It also means that the truth is known, and the model can be checked against it.

## What came out

The model reaches an AUC of 0.74 on 1,000 people it has never seen. This is what it says about one invented smoker of 65:

![Risk now 35%, lower blood pressure 25%, no cigarettes 19%, with medicine 50%](what_if.svg)

| What if | Risk |
|---|---|
| Nothing changes | 35% |
| Blood pressure 20 points lower | 25% |
| No cigarettes | 19% |
| With blood pressure medicine | 50% |

**The last answer is wrong.** In the invented data the medicine lowers the yearly risk by 30%. But doctors give it mostly to people who are already more ill, and how ill they are is not in the data. So the model blames the medicine. A good AUC does not show this mistake. You see it only when you ask "what if" and know how the data came about.

## Three choices in the code

- The **people** are split into training and test, not the visits. Otherwise the model is tested on people it already knows.
- `what_if` works on a copy, refuses to change age or sex, and refuses impossible values.
- Missing values are filled inside the pipeline, so nothing from the test part leaks into the training.

## Run it

    pip install numpy pandas scikit-learn
    python what_if.py

This is a study project and not medical advice.

## How it was made

I made this with an AI assistant. It prepared the invented data (`make_patients.py`), and I completed the model and the what-if function.

Ziad Abdelazim, December 2026
