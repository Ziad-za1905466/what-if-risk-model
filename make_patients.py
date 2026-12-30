"""Makes patients.csv: invented people for the "What if?" demo. No real patients.

Because we invent the people, we know the truth. For example, the blood pressure
medicine really lowers the yearly risk by 30%. Real data never tells you that directly.
"""
import numpy as np
import pandas as pd


def make_patients(n=4000, seed=7, who_gets_medicine="doctor decides"):
    """Invent n people and follow each of them for 15 years.

    who_gets_medicine: "doctor decides", "nobody" or "everybody".
    """
    rng = np.random.default_rng(seed)
    age = rng.uniform(40, 70, n)
    male = rng.integers(0, 2, n)
    hidden = rng.normal(0, 1, n)  # how ill someone really is: the doctor notices it, the data does not show it
    sys_bp = np.clip(128 + 0.5 * (age - 55) + 7 * hidden + rng.normal(0, 13, n), 95, 200)
    cholesterol = rng.normal(215, 35, n)
    bmi = rng.normal(26.5, 3.8, n)
    cigs = np.where(rng.random(n) < 0.35, rng.integers(5, 31, n), 0)
    medicine = np.zeros(n, dtype=int)
    disease_starts = np.full(n, np.inf)  # inf means: never in these 15 years
    visits = []

    for year in range(15):
        # 1. Some people start the medicine. Doctors give it mostly to people who are more ill.
        luck = rng.random(n)
        chance = 1 / (1 + np.exp(-(-4.2 + 0.05 * (sys_bp - 130) + 1.3 * hidden)))
        if who_gets_medicine == "nobody":
            chance = np.zeros(n)
        elif who_gets_medicine == "everybody":
            chance = np.ones(n)
        starts = (medicine == 0) & (luck < chance)
        medicine[starts] = 1
        sys_bp = sys_bp - 12 * starts  # the medicine lowers the blood pressure

        # 2. Everybody who is still healthy visits the doctor in years 0, 2 and 4.
        if year in (0, 2, 4):
            visits.append(pd.DataFrame({
                "person_id": np.arange(n), "year": year, "age": age.round(0), "male": male,
                "sysBP": sys_bp.round(0), "cholesterol": cholesterol.round(0), "bmi": bmi.round(1),
                "cigsPerDay": cigs, "bpMedicine": medicine, "healthy": disease_starts > year}))

        # 3. The true yearly risk. The last part is the medicine: 30% less risk.
        risk = np.exp(-5.25 + 0.06 * (age - 55) + 0.45 * male + 0.016 * (sys_bp - 130)
                      + 0.006 * (cholesterol - 215) + 0.03 * (bmi - 26.5) + 0.035 * cigs
                      + 0.75 * hidden + np.log(0.7) * medicine)
        gets_sick = (disease_starts == np.inf) & (rng.random(n) < 1 - np.exp(-risk))
        disease_starts = np.where(gets_sick, year + rng.random(n), disease_starts)

        # 4. One year later.
        age = age + 1
        sys_bp = sys_bp + rng.normal(0.6, 3, n)
        cigs = np.where((cigs > 0) & (rng.random(n) < 0.05), 0, cigs)  # some people stop smoking

    data = pd.concat(visits)
    data["disease_in_10y"] = (disease_starts[data["person_id"]] <= data["year"] + 10).astype(int)
    data = data[data["healthy"]].drop(columns="healthy")
    data = data.sort_values(["person_id", "year"]).reset_index(drop=True)
    for column in ("cholesterol", "bmi"):  # some measurements are missing, as in real life
        data.loc[rng.random(len(data)) < 0.05, column] = np.nan
    return data


if __name__ == "__main__":
    make_patients().to_csv("patients.csv", index=False)
    print("Saved patients.csv")
