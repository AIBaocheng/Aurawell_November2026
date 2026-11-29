import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class TelemetryCleaner(BaseEstimator, TransformerMixin):
    # Notice there is no __init__ method here!
    # If a class doesn't need any special configuration when it is created,
    # we can skip writing __init__. Python will handle the basics for us.

    def fit(self, X, y=None):
        # DEFENSIVE PROGRAMMING: Objects should protect themselves from bad data.
        # Here we use isinstance() to ensure the user actually passed a DataFrame.
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"Expected pandas DataFrame, got {type(X)}")

        # Store input features during fit so sklearn knows about them
        self.feature_names_in_ = X.columns.to_numpy()
        return self

    def transform(self, X):
        # We validate again here, just in case transform is called independently.
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"Expected pandas DataFrame, got {type(X)}")

        X_clean = X.copy()

        # The rest of this method applies specific cleaning rules to specific columns.
        if "steps" in X_clean.columns:
            X_clean["steps"] = X_clean["steps"].abs()

        if "sleep_hours" in X_clean.columns:
            X_clean["sleep_hours"] = X_clean["sleep_hours"].mask(
                X_clean["sleep_hours"] > 24, np.nan
            )

        if "sleep_score" in X_clean.columns:
            X_clean["sleep_score"] = X_clean["sleep_score"].mask(
                X_clean["sleep_score"] > 100, np.nan
            )

        if "heart_rate_avg" in X_clean.columns:
            X_clean["heart_rate_avg"] = X_clean["heart_rate_avg"].mask(
                X_clean["heart_rate_avg"] > 200, np.nan
            )

        if "activity_level" in X_clean.columns:
            # Robust handling: Ensure it's treated as string before string accessor
            # and handles NaNs by keeping them as NaNs.
            X_clean["activity_level"] = (
                X_clean["activity_level"].astype(str).str.strip().str.title()
            )
            # Re-mask NaNs that were converted to 'Nan' or 'None' by astype(str)
            X_clean["activity_level"] = X_clean["activity_level"].replace(
                {"Nan": np.nan, "None": np.nan}
            )

        return X_clean

    def get_feature_names_out(self, input_features=None):
        # Because the cleaner modifies data inside existing columns rather than
        # creating/destroying them, the column names going out are the exact
        # same as the column names coming in.
        if input_features is None:
            return self.feature_names_in_
        return np.array(input_features)
