import io
import zipfile
import urllib.request
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

def load_bank_marketing_data():
    try:
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=222)
        df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
        if len(df) != 41188:
            raise ValueError("Fetching full archive version...")
    except Exception:
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank-additional.zip"
        response = urllib.request.urlopen(url)
        with zipfile.ZipFile(io.BytesIO(response.read())) as z:
            with z.open("bank-additional/bank-additional-full.csv") as f:
                df = pd.read_csv(f, sep=";")

    df = df.drop_duplicates().reset_index(drop=True)
    if "duration" in df.columns:
        df = df.drop(columns=["duration"])

    y = (df["y"] == "yes").astype(int)
    X = df.drop(columns=["y"])
    return X, y

def get_train_test_splits():
    X, y = load_bank_marketing_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    return X_train, X_test, y_train, y_test, cv
