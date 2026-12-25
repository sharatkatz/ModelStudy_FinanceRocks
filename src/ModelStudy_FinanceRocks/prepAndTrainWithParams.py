#!/usr/bin/python3

"""
 Author: Sharat Sharma
 Date: Nov-25

 WARNING: DO NOT RUN autopep8 ON THIS FILE AS IT WILL BREAK THE FORMATTING OF THE
          PRINT STATEMENTS WHICH ARE INTENDED TO BE IN A SPECIFIC FORMAT.

"""

from optparse import Option
from typing import Dict, List
from asyncio.log import logger
import os
import sys
import logging
import numpy as np  # type: ignore
import json

import statsmodels.api as sm  # type: ignore
import matplotlib.pyplot as plt  # type: ignore
from pprint import pprint
import seaborn as sns  # type: ignore
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import warnings

import pandas as pd  # type: ignore
from typing import Union, Optional
from ModelStudy_FR import setup_temp_plot_directory, PreProcessor  # type: ignore
from sklearn.preprocessing import StandardScaler  # type: ignore

pd.set_option('display.max_columns', None)


class PrepareInDatForModeling:

    fileName, (filePath, plot_dir) = "customer_data.parquet", setup_temp_plot_directory()
    logile = "prepAndTrainWithParams.log"

    if os.path.exists(logile):
        os.remove(logile)

    logging.basicConfig(
        filename=logile,
        filemode='w',
        format="%(asctime)s - %(levelname)s - %(message)s",
        level=logging.INFO)

    logger = logging.getLogger(__name__)

    def __init__(self):
        """
        Initialize the model training pipeline with data preprocessing steps.
        This constructor performs the following operations in sequence:
        1. Initializes a PreProcessor instance to handle data treatment
        2. Loads and treats predictor columns from the input dataset
        3. Applies one-hot encoding to nominal predictor variables
        4. Applies ordinal encoding to ordinal predictors using predefined mappings
        5. Cleans and renames predictor column names for consistency
        6. Applies log transformation to selected predictor variables
        7. Applies log transformation to the outcome variable
        Attributes:
            preprocessor (PreProcessor): Instance of PreProcessor for data treatment operations
            model_predictors_df (pd.DataFrame): DataFrame containing treated predictor columns
            log_transformed_predictors_df (pd.DataFrame): DataFrame with log-transformed predictors
            log_transformed_predictors_and_outcome_df (pd.DataFrame): Final DataFrame with both
                log-transformed predictors and outcome variable
        Side Effects:
            - Logs information about each preprocessing step
            - Modifies column names in-place during the cleaning process
            - Creates transformed versions of the input data
        Notes:
            This initialization assumes that filePath, fileName, plot_dir, and logger
            attributes are defined in the parent class or earlier in the class definition.
        """

        # Initialize PreProcessor to handle data treatment
        self.preprocessor = PreProcessor(
            self.filePath, self.fileName, self.plot_dir)
        self.model_predictors_df = self.preprocessor.treat_predictor_columns()
        self.logger.info(
            "Initial dataset loaded and predictor columns treated.")
        # self.logger.info(self.model_predictors_df.head())

        # One-hot encode nominal predictors
        onehot_encoded_df = self.preprocessor.one_hot_encode_nominal_predictors(
            self.model_predictors_df)
        self.logger.info(
            "One-hot encoding completed. Here are the new columns:")
        self.logger.info(onehot_encoded_df.columns.tolist())
        # self.logger.info(onehot_encoded_df.head())

        # Ordinal encode ordinal predictors using predefined mappings
        label_encoded_df = self.preprocessor.map_ordinal_predictors(
            onehot_encoded_df
        )
        self.logger.info(
            "Ordinal encoding using mappings is completed. Here are the new columns:")
        self.logger.info(label_encoded_df.columns.tolist())
        self.logger.info("\n\n")
        # self.logger.info(label_encoded_df.head())
        with pd.option_context('display.max_rows', None, 'display.max_columns', None):
            self.logger.info(label_encoded_df.dtypes)

        # Clean and rename predictor column names
        cleaned_cols = self.preprocessor.treat_predictor_column_names(
            label_encoded_df.columns.tolist()
        )
        label_encoded_df.columns = cleaned_cols
        label_encoded_df.rename(
            columns=self.preprocessor.tol_2_remaps(),
            inplace=True)
        self.logger.info("Predictor column names cleaned and renamed.")
        self.logger.info(label_encoded_df.columns.tolist())

        # Apply log transformation to selected predictor variables
        self.logger.info("\n\n")
        self.logger.info("Applying log transformation to variables...\n")
        log_transformed_predictors_df = self.preprocessor.log_transform_df(
            label_encoded_df
        )
        self.log_transformed_predictors_df = log_transformed_predictors_df
        # self.logger.info(
        #     "Log transformation completed. Here is the transformed DataFrame preview:")
        # self.logger.info(log_transformed_predictors_df.head())

        # Log-transform the outcome variable
        self.log_transformed_predictors_and_outcome_df = self.preprocessor.log_transform_outcome(
            log_transformed_predictors_df)

        self.logger.info("\n\n")


class ModelTrain(PrepareInDatForModeling, PreProcessor):

    def __init__(
            self,
            model_type: str = "Additive",
            endog: str = "total_revenue"):
        """
        Initialize the model preparation and training class.

        Args:
            model_type (str, optional): Type of model to use. Must be either "Additive" or "Multiplicative".
                Defaults to "Additive".
            endog (str, optional): Name of the endogenous (dependent) variable for GLM modeling.
                Defaults to "total_revenue".

        Attributes:
            model_type (str): The type of model being used.
            additive_type (bool): Flag indicating if the model is additive type. Initialized to False.
            multiplicative_type (bool): Flag indicating if the model is multiplicative type. Initialized to False.
            endog_glm (str): The endogenous variable name for GLM.
            exog_glm (list): List of exogenous (independent) variables for GLM. Initialized as empty list.
            add_constant (bool): Flag indicating whether to add a constant term to the model. Initialized to False.
            addon_usage_columns (list): List of add-on usage column names retrieved from preprocessor.
            usage_metric_columns (list): List of usage metric column names retrieved from preprocessor.
            customer_profile_columns (list): List of customer profile column names retrieved from preprocessor.
        """
        super().__init__()
        self.model_type: str = model_type
        self.additive_type: bool = False
        self.multiplicative_type: bool = False
        self.endog_glm: str = endog
        self.add_constant: bool = False
        self.addon_usage_columns: list = self.preprocessor.get_addon_usage_columns()
        self.usage_metric_columns: list = self.preprocessor.get_usage_metrics_columns()
        self.customer_profile_columns: list = self.preprocessor.get_customer_profile_columns()
        self.reverse_mappings = self.reverse_ordinal_variables_and_category()
        self.discount_column_name = 'discounts_offered'

    def calculate_and_exclude_highly_correlated_vars_from_predictors(
            self,
            corr_matrix: pd.DataFrame,
            threshold: float = 0.9) -> List[str]:
        """Identify and return a list of variable names to exclude based on high correlation.
        This method analyzes the provided correlation matrix to identify pairs of variables
        that exhibit a correlation coefficient above the specified threshold. For each pair,
        one variable is selected for exclusion to mitigate multicollinearity in modeling.
        Args:
            corr_matrix (pd.DataFrame): A DataFrame representing the correlation matrix of variables.
            threshold (float, optional): The correlation coefficient threshold above which variables
                are considered highly correlated. Defaults to 0.9.
        Returns:
            List[str]: A list of variable names identified for exclusion due to high correlation.
        """
        to_exclude = set()
        cols = corr_matrix.columns.tolist()
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                corr_value = float(corr_matrix.iloc[i, j])
                if abs(corr_value) > threshold:
                    var1 = cols[i]
                    var2 = cols[j]
                    # Exclude var2 arbitrarily; could implement more sophisticated logic
                    to_exclude.add(var2)
                    self.logger.info(
                        f"Excluding '{var2}' due to high correlation ({corr_value:.2f}) with '{var1}'")
        return list(to_exclude)

    def exclude_insignificant_vars_from_model(
            self,
            model_results: sm.regression.linear_model.RegressionResultsWrapper,
            alpha: float = 0.05) -> List[str]:
        """Identify and return a list of variable names to exclude based on statistical insignificance.
        This method examines the p-values of coefficients in the provided model results
        to identify variables that are statistically insignificant at the specified alpha level.
        Args:
            model_results (sm.regression.linear_model.RegressionResultsWrapper): Fitted model results
                from which to extract p-values.
            alpha (float, optional): Significance level for determining insignificance. Defaults to 0.05.
        Returns:
            List[str]: A list of variable names identified for exclusion due to insignificance.
        """
        to_exclude = []
        pvalues = model_results.pvalues
        for var, pval in pvalues.items():
            if pval > alpha:
                to_exclude.append(var)
                self.logger.info(
                    f"Excluding '{var}' due to insignificance (p-value: {pval:.4f})")
        return to_exclude

    def setup_OLS(self):
        """Configure and run the OLS modeling pipeline for a logged outcome variable.
        This method sets up and fits a series of Ordinary Least Squares (OLS) regression models
        on log-transformed data, progressively refining the specification by removing counter-intuitive
        and statistically insignificant coefficients.
        Workflow
        --------
        1. Normalizes model_type to "Additive" if None and sets corresponding flags.
        2. Converts the endogenous variable name to its logged counterpart (appends "_logged").
        3. Builds an exogenous feature set from log-transformed predictors by including:
            - package_*, company_type_*, tol_1_eng_*, *_class columns
            - Selected *_logged columns from to_log_transform_columns()
            - Add-on usage columns from addon_usage_columns
        4. Excludes:
            - Revenue-after-discounts *_logged columns
            - High-collinearity proxies (total_records_mean_logged, total_SI_PI_vouchers_mean_logged)
        5. Replaces +/-inf with NaN and drops rows with missing data.
        6. Fits three sequential OLS models:
            - Baseline: Full logged specification
            - Revision 1: Excludes counter-intuitive coefficients (negative add-on effects)
            - Revision 2 (Final): Excludes both counter-intuitive and insignificant coefficients (α=0.05)
        ----------
             Results are stored in self.final_ols_results
        Attributes Modified
        -------------------
        model_type : str
             Set to "Additive" if None.
        additive_type : bool
             Set to True for additive modeling.
        multiplicative_type : bool
             Set to True if model_type starts with "mul".
        endog_glm : str
             Updated to "<original_endog>_logged".
        exog_glm : list of str
             Selected exogenous variable names after inclusion/exclusion rules.
        add_constant : bool
             Set to False (no intercept added).
        final_ols_results : statsmodels.regression.linear_model.RegressionResultsWrapper
             Fitted results from the final refined OLS model.
        ------------
        The instance must have the following attributes:
        - logger : logging.Logger
        - model_type : str or None
        - endog_glm : str (base name before suffixing)
        - addon_usage_columns : iterable of str
        - log_transformed_predictors_df : pandas.DataFrame
        - log_transformed_predictors_and_outcome_df : pandas.DataFrame
        And methods:
        - get_revenue_after_discounts_columns() -> iterable of str
        - to_log_transform_columns() -> iterable of str
        ------------
        - Logs detailed INFO/WARNING messages about variable selection, data filtering,
          model summaries, and coefficient diagnostics
        - Drops rows with NaNs (created by replacing infinities), potentially reducing sample size
        - Writes three OLS model summaries to the logger
        -----
        - No constant term is added (self.add_constant = False by default)
        ------
        AttributeError
             If required attributes or methods are missing.
        KeyError
             If expected columns are not present in the DataFrames.
        ValueError
             If the design matrix is empty, singular, or otherwise invalid for OLS.
        statsmodels.tools.sm_exceptions.MissingDataError
             If data contains unhandled inf or NaN values.
        Examples
        --------
        >>> analyzer = YourClass()
        >>> analyzer.setup_OLS()
        >>> print(analyzer.final_ols_results.summary())

        docs: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html
        """
        self.additive_type = True

        if self.model_type is None:
            self.model_type = "Additive"

        if self.model_type.lower()[:3] == "add":
            self.additive_type = True

        if self.model_type.lower()[:3] == "mul":
            self.multiplicative_type = True

        # set up params to be used for modeling using method described here:
        # https://www.statsmodels.org/stable/glm.html
        self.endog_glm = f"{self.endog_glm}_logged"
        predictor_cols_superset: List[str] = self.log_transformed_predictors_df.columns.tolist()

        # Fit the GLM model
        # Using Gamma family with log link as per README recommendations
        # https://www.statsmodels.org/stable/glm.html
        # Also refer to README.md in the package for detailed reasoning
        # capture statsmodels.tools.sm_exceptions.MissingDataError: exog contains inf or nans
        # pick up exog variables from
        # log_transformed_predictors_and_outcome_df?

        exclude_cols = []
        for colname in self.get_revenue_after_discounts_columns():
            exclude_cols.append(f"{colname}_logged")

        exclude_cols += [
            # 'record_count_salary_mean_logged',
            'total_records_mean_logged',
            'total_SI_PI_vouchers_mean_logged',
            # 'headcount_class'
        ]

        # Select relevant predictor columns based on naming patterns
        package_cols = [
            col for col in predictor_cols_superset if col.lower().startswith("package")]
        company_type_cols = [
            col for col in predictor_cols_superset if col.lower().startswith("company_type_")]
        tol_1_eng_cols = [
            col for col in predictor_cols_superset if col.startswith("tol_1_eng_")]
        tol_2_eng_cols = [
            col for col in predictor_cols_superset if col.lower().startswith("tol_2_eng_")]
        _class_cols = [
            col for col in predictor_cols_superset if col.lower().endswith("_class")]
        logged_cols = [f"{col}_logged" for col in self.to_log_transform_columns(
        ) if col != self.endog_glm]
        add_usage_cols = [
            col for col in predictor_cols_superset if col.lower() in self.addon_usage_columns]

        # Select columns to include in the model
        include_cols = package_cols + company_type_cols + tol_1_eng_cols + \
            _class_cols + logged_cols + add_usage_cols
        self.logger.info(f"Total number of exogenous variables considered for GLM: {len(include_cols)}")
        # Define exogenous variables for GLM by excluding specified columns
        self.exog_glm = [
            col for col in include_cols if col not in exclude_cols
        ]
        exclude_correlated_cols = self.calculate_and_exclude_highly_correlated_vars_from_predictors(
            self.log_transformed_predictors_and_outcome_df[self.exog_glm].corr(), threshold=0.7
        )
        exclude_cols += exclude_correlated_cols
        self.logger.info(
            f"Excluding the following columns from exogenous variables: {exclude_cols}")

        # re-construct exog_glm after excluding highly correlated vars
        self.exog_glm: List[str] = [
            col for col in self.exog_glm if col not in exclude_cols
        ]
        self.logger.info(
            f"Final number of exogenous variables selected for GLM: {len(self.exog_glm)}")

        # Add constant term if additive model
        if self.additive_type:
            self.logger.info("Additive model selected")
            self.add_constant = False
            self.logger.info("Not adding constant term to the model.")
            if self.add_constant:
                self.exog_glm = sm.add_constant(
                    self.exog_glm, has_constant='add')

            self.logger.info(
                "Setting up and fitting GLM with Gamma family and log link function...")
            self.logger.info(
                f"Endogenous variable (outcome): {self.endog_glm}")
            self.logger.info(
                f"Exogenous variables (predictors): {self.exog_glm}")

            # Prepare exogenous and endogenous DataFrames, handling infinite
            # values
            self.logger.info(
                "Preparing exogenous and endogenous DataFrames for GLM...")
            exog_glm_df = self.log_transformed_predictors_and_outcome_df[
                self.exog_glm].replace(
                    [float('inf'), -float('inf')], float('nan')
            )

            # Calculate discounts run for each customer
            self.discounts_offered = pd.DataFrame(
                self.sum_discount_columns(self.preprocessor.customer_data), columns=[self.discount_column_name]
            )
            exog_glm_df =pd.concat(
                [exog_glm_df, self.discounts_offered], axis=1
            )

            endog_glm_df = self.log_transformed_predictors_and_outcome_df[
                self.endog_glm].replace(
                    [float('inf'), -float('inf')], float('nan')
            )
            self.logger.info(
                "Handling missing values by dropping rows with NaNs...")
            mod_dsn = pd.concat(
                [exog_glm_df, endog_glm_df], axis=1
            ).dropna()

            # re-set discounts_offered after dropping NaNs
            self.discounts_offered = mod_dsn[[self.discount_column_name]]

            # Fit OLS model as a starting point
            self.logger.info("Fitting OLS model as a starting point...")
            glm_ols_doublelogged_model = sm.OLS(
                endog=mod_dsn.loc[:, self.endog_glm],
                exog=mod_dsn.loc[:, self.exog_glm],
            )

            ols_results = glm_ols_doublelogged_model.fit()
            self.logger.info("OLS model fitting completed.")
            self.logger.info(ols_results.summary())


            # Identify counter-intuitive coefficients to exclude
            counter_intuitive_coefs = self.exclude_insignificant_vars_from_model(
                ols_results, alpha=0.05
            )
            self.logger.info(f"Counter-intuitive coefficients to exclude: {counter_intuitive_coefs}")

            # exclude counter-intuitive coefficients and re-fit OLS model
            # and re-run model
            self.logger.info(
                "Fitting OLS model excluding counter-intuitive coefficients...")
            glm_ols_doublelogged_model_rev1 = sm.OLS(
                endog=mod_dsn.loc[:, self.endog_glm],
                exog=mod_dsn.loc[:, [_ for _ in self.exog_glm if _ not in counter_intuitive_coefs]],
            )
            refined_ols_results = glm_ols_doublelogged_model_rev1.fit()
            self.logger.info("Refined OLS model fitted.")
            self.logger.info(refined_ols_results.summary())

            insignificant_coefs = []
            self.logger.info(
                "Instantiating final OLS model excluding insignificant coefficients based on alpha=0.05..."
            )
            glm_ols_doublelogged_model_rev2 = sm.OLS(
                endog=mod_dsn.loc[:, self.endog_glm],
                exog=mod_dsn.loc[:, [_ for _ in self.exog_glm if _ not in counter_intuitive_coefs + insignificant_coefs]],
            )
            final_ols_results = glm_ols_doublelogged_model_rev2.fit()
            self.logger.info("Final OLS model fitted.")
            self.logger.info(final_ols_results.summary())
            self.final_ols_results = final_ols_results
            self.mod_dsn = mod_dsn

    def setup_OLS_with_CV(self, cv_folds: int = 5, scoring: str = 'r2', random_state: int = 42):
        """
        Configure and run OLS regression with k-fold cross-validation.

        This method extends the original OLS setup with cross-validation to provide
        more robust performance estimates and prevent overfitting.

        Workflow
        --------
        1. Uses the same data preparation pipeline as setup_OLS()
        2. Performs k-fold cross-validation to estimate model performance
        3. Provides cross-validation scores and stability analysis
        4. Compares training vs validation performance

        Parameters
        ----------
        cv_folds : int, default=5
            Number of cross-validation folds
        scoring : str, default='r2'
            Scoring metric: 'r2', 'neg_mean_squared_error', 'neg_mean_absolute_error'
        random_state : int, default=42
            Random state for reproducible CV splits

        Attributes Modified
        -------------------
        ols_cv_scores : array
            Cross-validation scores for each fold
        ols_cv_mean : float
            Mean cross-validation score
        ols_cv_std : float
            Standard deviation of cross-validation scores
        ols_train_test_gap : float
            Difference between training and validation performance
        feature_stability : pandas.Series
            Frequency of feature selection across CV folds

        Examples
        --------
        >>> analyzer = YourClass()
        >>> analyzer.setup_OLS_with_CV(cv_folds=5)
        >>> print(f"CV R²: {analyzer.ols_cv_mean:.4f} (+/- {analyzer.ols_cv_std * 2:.4f})")
        """
        try:
            # Use existing OLS data preparation
            if not hasattr(self, 'mod_dsn') or not hasattr(self, 'exog_glm'):
                self.logger.info("Running original OLS setup first...")
                self.setup_OLS()

            self.logger.info(f"Setting up OLS with {cv_folds}-fold cross-validation...")

            # Prepare data
            X = self.mod_dsn.loc[:, self.exog_glm]
            y = self.mod_dsn.loc[:, self.endog_glm]

            # Store for reference
            self.X_ols = X
            self.y_ols = y

            # Perform cross-validation
            self._perform_ols_cross_validation(X, y, cv_folds, scoring, random_state)

            # Analyze feature stability across folds
            self._analyze_feature_stability(X, y, cv_folds, random_state)

            # Compare with original OLS results
            self._compare_cv_with_original_ols()

            # Check for overfitting
            self._assess_overfitting()

            return self.ols_cv_mean

        except Exception as e:
            self.logger.error(f"Error in OLS CV setup: {str(e)}")
            raise

    def _perform_ols_cross_validation(self, X, y, cv_folds, scoring, random_state):
        """Perform k-fold cross-validation for OLS."""
        from sklearn.model_selection import cross_val_score, KFold
        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import make_scorer, r2_score, mean_squared_error, mean_absolute_error
        from sklearn.preprocessing import StandardScaler

        # Create scorer based on input
        scorers = {
            'r2': make_scorer(r2_score),
            'neg_mean_squared_error': make_scorer(mean_squared_error, greater_is_better=False),
            'neg_mean_absolute_error': make_scorer(mean_absolute_error, greater_is_better=False)
        }

        scorer = scorers.get(scoring, make_scorer(r2_score))

        # Create OLS model (without intercept since your data likely already has one)
        ols_model = LinearRegression(fit_intercept=False)

        # Perform cross-validation
        kf = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        cv_scores = cross_val_score(ols_model, X, y, cv=kf, scoring=scorer)

        # Store results
        self.ols_cv_scores = cv_scores
        self.ols_cv_mean = cv_scores.mean()
        self.ols_cv_std = cv_scores.std()
        self.cv_folds = cv_folds
        self.scoring_metric = scoring

        # Fit final model on all data for comparison
        self.final_ols_cv_model = ols_model.fit(X, y)
        self.final_ols_cv_predictions = self.final_ols_cv_model.predict(X)

        # Calculate training score
        if scoring == 'r2':
            train_score = r2_score(y, self.final_ols_cv_predictions)
        elif scoring == 'neg_mean_squared_error':
            train_score = -mean_squared_error(y, self.final_ols_cv_predictions)
        else:
            train_score = r2_score(y, self.final_ols_cv_predictions)

        self.ols_train_score = train_score

        self.logger.info("=" * 50)
        self.logger.info("OLS CROSS-VALIDATION RESULTS")
        self.logger.info("=" * 50)
        self.logger.info(f"Scoring metric: {scoring}")
        self.logger.info(f"CV folds: {cv_folds}")
        self.logger.info(f"Cross-validation scores: {cv_scores}")
        self.logger.info(f"Mean CV score: {self.ols_cv_mean:.4f} (+/- {self.ols_cv_std * 2:.4f})")
        self.logger.info(f"Training score: {train_score:.4f}")

        return cv_scores

    def _analyze_feature_stability(self, X, y, cv_folds, random_state):
        """Analyze how consistently features are selected across CV folds."""

        kf = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        feature_importance = pd.DataFrame(index=X.columns)
        fold_r2_scores = []

        for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            # Fit OLS on training fold
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ols_fold = LinearRegression(fit_intercept=False)
                ols_fold.fit(X_train, y_train)

            # Store coefficients
            feature_importance[f'fold_{fold+1}'] = ols_fold.coef_

            # Calculate fold performance
            y_pred = ols_fold.predict(X_test)
            fold_r2 = r2_score(y_test, y_pred)
            fold_r2_scores.append(fold_r2)

        # Calculate feature stability metrics
        feature_importance['mean_coef'] = feature_importance.mean(axis=1)
        feature_importance['std_coef'] = feature_importance.std(axis=1)
        feature_importance['abs_mean_coef'] = feature_importance.iloc[:, :cv_folds].abs().mean(axis=1)
        feature_importance['cv'] = (feature_importance['std_coef'] / feature_importance['mean_coef'].abs()).replace([np.inf, -np.inf], np.nan).fillna(0)

        # Frequency of non-zero coefficients (for comparison with regularized methods)
        feature_importance['non_zero_freq'] = (feature_importance.iloc[:, :cv_folds] != 0).mean(axis=1)

        self.feature_stability = feature_importance
        self.fold_r2_scores = fold_r2_scores

        self.logger.info("\nFEATURE STABILITY ANALYSIS")
        self.logger.info("Most stable features (lowest coefficient of variation):")
        stable_features = feature_importance.nsmallest(10, 'cv')['cv']
        for feature, cv in stable_features.items():
            self.logger.info(f"  {feature}: CV={cv:.4f}")

    def _compare_cv_with_original_ols(self):
        """Compare CV OLS results with original OLS results."""
        if not hasattr(self, 'final_ols_results'):
            self.logger.warning("Original OLS results not available for comparison")
            return

        # Compare coefficients
        original_coefs = pd.Series(self.final_ols_results.params, name='original_ols')
        cv_coefs = pd.Series(self.final_ols_cv_model.coef_, index=self.exog_glm, name='cv_ols')

        comparison = pd.DataFrame({
            'Original_OLS': original_coefs,
            'CV_OLS': cv_coefs,
            'Difference': original_coefs - cv_coefs,
            'Abs_Difference': (original_coefs - cv_coefs).abs()
        })

        self.ols_comparison = comparison

        self.logger.info("\nOLS MODEL COMPARISON")
        self.logger.info(f"Original OLS R²: {self.final_ols_results.rsquared:.4f}")
        self.logger.info(f"CV OLS R²: {r2_score(self.y_ols, self.final_ols_cv_predictions):.4f}")
        self.logger.info(f"Largest coefficient differences:")

        largest_diffs = comparison.nlargest(5, 'Abs_Difference')
        for feature, row in largest_diffs.iterrows():
            self.logger.info(f"  {feature}: {row['Original_OLS']:.6f} vs {row['CV_OLS']:.6f}")

    def _assess_overfitting(self):
        """Assess potential overfitting by comparing train vs validation performance."""
        if not hasattr(self, 'ols_train_score') or not hasattr(self, 'ols_cv_mean'):
            return

        train_cv_gap = self.ols_train_score - self.ols_cv_mean
        self.ols_train_test_gap = train_cv_gap

        self.logger.info("\nOVERFITTING ASSESSMENT")
        self.logger.info(f"Train-CV performance gap: {train_cv_gap:.4f}")

        if abs(train_cv_gap) > 0.1:
            self.logger.warning("Large train-CV gap detected - potential overfitting!")
        elif abs(train_cv_gap) > 0.05:
            self.logger.info("Moderate train-CV gap - model appears reasonably generalizable")
        else:
            self.logger.info("Small train-CV gap - model generalizes well")

    def reverse_ordinal_variables_and_category(self) -> Dict[str, Dict[int, str]]:
        """
        Reverses the ordinal encoding mappings for ordinal predictor variables.
        This method retrieves the original ordinal mappings from the PreProcessor
        class and inverts them to create a reverse mapping from encoded integers
        back to their original categorical labels.

        Returns:
            Dict[str, Dict[int, str]]: A dictionary where each key is an ordinal
            predictor variable name and the value is another dictionary mapping
            encoded integers back to their original categorical labels.
        """
        reverse_mappings: Dict[str, Dict[int, str]] = {}
        original_mappings = self.preprocessor.map_ordinal_variables_and_category_order()

        for var_name, mapping_dict in original_mappings.items():
            for var_level, code in mapping_dict.items():
                if not isinstance(code, int):
                    raise ValueError(
                        f"Expected integer codes in mapping for variable '{var_name}', but got {type(code)}"
                    )
                reverse_ordinal_mapping = {var_name: {int(v): k for k, v in mapping_dict.items()}}
                reverse_mappings.update(reverse_ordinal_mapping)

        return reverse_mappings

    def reverse_ordinal_predictors(self, indf: pd.DataFrame) -> pd.DataFrame:
        """
        Reverse the ordinal encoding of predictor columns back to their original categorical values.

        This method takes a DataFrame with ordinally encoded columns and converts them back
        to their original categorical representations using the stored reverse mappings.

        Parameters
        ----------
        indf : pd.DataFrame
            Input DataFrame containing ordinally encoded predictor columns.

        Returns
        -------
        pd.DataFrame
            A copy of the input DataFrame with specified columns converted back to their
            original categorical values. Columns not found in the DataFrame are skipped
            with a warning message.

        Notes
        -----
        - The method creates a copy of the input DataFrame to avoid modifying the original.
        - For each column in `self.reverse_mappings`, the method attempts to apply the
          reverse mapping.
        - If a column from the mappings is not present in the DataFrame, it is skipped
          and a message is printed.
        - Mapped columns are converted to categorical dtype.
        - Values that don't have a mapping are kept as their original values.

        Examples
        --------
        >>> processor = DataProcessor()
        >>> # Assuming reverse_mappings contains {'size': {0: 'small', 1: 'medium', 2: 'large'}}
        >>> encoded_df = pd.DataFrame({'size': [0, 1, 2, 1]})
        >>> decoded_df = processor.reverse_ordinal_predictors(encoded_df)
        >>> print(decoded_df['size'].tolist())
        ['small', 'medium', 'large', 'medium']
        """
        outdf = indf.copy()
        print("\n\n")
        # dict.keys() is iterable; you can also iterate the dict directly
        for map_col in self.reverse_mappings.keys():
            if map_col not in outdf.columns:
                print(f"Column '{map_col}' not found in data. Skipping.")
                continue
            print(f"Doing the reverse mapping of col -- {map_col}")
            mapping = self.reverse_mappings[map_col]
            # Use Series.map to convert categories -> codes. Keep originals if
            # unmapped.
            outdf[map_col] = outdf[map_col].map(mapping).astype('category')
        return outdf

    def undummify_company_type_labels(
            self,
            indf: pd.DataFrame) -> pd.DataFrame:
        """
        Converts one-hot encoded 'company_type_' columns back to a single categorical column.

        This method identifies all columns in the input DataFrame that start with
        'company_type_', which are assumed to be one-hot encoded representations of
        company types. It then reconstructs a single 'company_type' column by determining
        the original category for each row based on the one-hot encoding.

        Parameters
        ----------
        indf : pd.DataFrame
            Input DataFrame containing one-hot encoded 'company_type_' columns.

        Returns
        -------
        pd.DataFrame
            A copy of the input DataFrame with a new 'company_type' column added,
            representing the original categorical values. The one-hot encoded columns
            are retained in the output DataFrame.
        """
        outdf = indf.copy()
        company_type_cols = [col for col in outdf.columns if col.startswith('company_type_')]
        # Create 'company_type' column by finding the max one-hot encoded column
        outdf['company_type'] = outdf[company_type_cols].idxmax(axis='columns').str.replace('company_type_', '')
        outdf['company_type'] = outdf['company_type'].astype('category')
        # Generate scatter plot of residuals vs. company_type
        # self.logger.info("Generating scatter plot of residuals vs. company_type")
        self.scatter_resid_with_predictors(outdf, 'company_type', self.final_ols_results, resid=None, model_type="OLS")
        return outdf

    def undummify_tol_1_eng_labels(self, indf: pd.DataFrame) -> pd.DataFrame:
        """
        Converts one-hot encoded 'tol_1_eng_' columns back to a single categorical column.

        This method identifies all columns in the input DataFrame that start with
        'tol_1_eng_', which are assumed to be one-hot encoded representations of
        TOL 1 English levels. It then reconstructs a single 'tol_1_eng' column by determining
        the original category for each row based on the one-hot encoding.

        Parameters
        ----------
        indf : pd.DataFrame
            Input DataFrame containing one-hot encoded 'tol_1_eng_' columns.

        Returns
        -------
        pd.DataFrame
            A copy of the input DataFrame with a new 'tol_1_eng' column added,
            representing the original categorical values. The one-hot encoded columns
            are retained in the output DataFrame.
        """
        outdf = indf.copy()
        tol_1_eng_cols = [col for col in outdf.columns if col.startswith('tol_1_eng_')]
        # Create 'tol_1_eng' column by finding the max one-hot encoded column
        outdf['tol_1_eng'] = outdf[tol_1_eng_cols].idxmax(axis='columns').str.replace('tol_1_eng_', '')
        outdf['tol_1_eng'] = outdf['tol_1_eng'].astype('category')
        # Generate scatter plot of residuals vs. tol_1_eng
        # self.logger.info("Generating scatter plot of residuals vs. tol_1_eng")
        self.scatter_resid_with_predictors(outdf, 'tol_1_eng', self.final_ols_results)
        return outdf

    def model_diagnostics(
            self,
            mod_dsn: pd.DataFrame,
            model_results: Union[sm.OLS, sm.GLS],
            model_type: str) -> None:
        """
        Generates diagnostic plots and summary statistics for model residuals by package.
        This method takes the model design DataFrame and the fitted OLS model results,
        computes residuals, and evaluates the mean residual per package. It logs the
        process and saves a bar plot visualizing the mean residuals for each package
        to the specified plot directory.
        Args:
            mod_dsn (pd.DataFrame): The model design DataFrame all the qualified predictors and outcome.
            model_results (sm.OLS): The fitted OLS model results object from statsmodels.
        Returns:
            None
        """

        if model_results is None:
            self.logger.error("Model results object is None. Cannot perform diagnostics.")
            return

        outdf: pd.DataFrame = self.reverse_ordinal_predictors(mod_dsn)
        performance_cols: List[str] = list(self.map_ordinal_variables_and_category_order().keys())
        # make sure the dimensions match
        if outdf.shape[0] != self.discounts_offered.shape[0]:
            self.logger.error(
                "Mismatch in number of rows between model design DataFrame and discounts offered data."
            )
            return
        outdf[self.discount_column_name] = self.discounts_offered

        # Calculate residuals if not present in model_results (e.g. for LASSO)
        residuals = None
        if hasattr(model_results, 'resid'):
            residuals = model_results.resid
        else:
            # For LASSO/RIDGE, we need to calculate residuals manually
            # Note: LASSO model was trained on standardized data
            self.logger.info("Calculating residuals manually for LASSO/RIDGE model...")

            endog_glm_array = mod_dsn.loc[:, self.endog_glm].values

            # Get predictions (using standardized predictors if that's what the model expects)
            exog_glm_array: np.ndarray = mod_dsn.loc[:, self.exog_glm].values
            predictions: np.ndarray = model_results.predict(exog_glm_array)

            self.logger.info("Also check for the shapes of endog_glm_array and predictions")
            self.logger.info(f"Shape of endog_glm_array: {endog_glm_array.shape}")
            self.logger.info(f"Shape of predictions: {predictions.shape}")
            residuals: np.ndarray = endog_glm_array - predictions

        self.logger.info(f"Here is the list of performance cols: {performance_cols}")
        # Generate performance plots for each performance/ordinal variable
        for p_col in performance_cols:
            if p_col not in outdf.columns:
                self.logger.warning(
                    f"Performance column '{p_col}' not found in DataFrame. Skipping model diagnostics.")
                continue
            self.performance_plots(
                outdf,
                model_results,
                p_col,
                resid=residuals,
                model_type=model_type
            )

        for predictor_col in self.exog_glm:
            if predictor_col not in outdf.columns:
                self.logger.warning(
                    f"Predictor column '{predictor_col}' not found in DataFrame. Skipping model diagnostics.")
                continue
            self.scatter_resid_with_predictors(
                outdf,
                predictor_col,
                model_results,
                resid=residuals,
                model_type=model_type
            )

            # Generate joint plots of predictors vs. discounts offered
            self.jointplot_predictors_vs_discounts_offered(
                outdf,
                predictor_col,
                self.discount_column_name
            )

            self.jointplot_preditors_vs_total_revenue(
                outdf,
                predictor_col,
                self.endog_glm
            )

        return

    def jointplot_predictors_vs_discounts_offered(self, indf: pd.DataFrame, predictor_col: str, discount_col: str) -> None:
        """Joint plot of predictor variable vs. discounts offered."""
        plt.figure(figsize=(10, 6))
        sns.jointplot(
            data=indf,
            x=predictor_col,
            y=discount_col,
            kind='scatter',
            height=8,
            marginal_kws=dict(bins=25, fill=True)
        )
        plt.xticks(rotation=45, ha='right') # Rotate labels by 45 degrees, align right
        plt.suptitle(f'Joint Plot of {predictor_col} vs {discount_col}', y=1)
        plot_filename = f"jointplot_{predictor_col}_vs_{discount_col}.png"
        plot_filepath = os.path.join(ModelTrain.plot_dir, plot_filename)
        plt.savefig(plot_filepath)
        self.logger.info(f"Saved joint plot of {predictor_col} vs {discount_col} to {plot_filepath}")
        plt.cla() # clear the current axes
        plt.clf() # clear the current figure
        plt.close() # close the figure window
        return

    def jointplot_preditors_vs_total_revenue(self, indf: pd.DataFrame, predictor_col: str, total_revenue_col: str) -> None:
        """Joint plot of predictor variable vs. total revenue."""
        plt.figure(figsize=(10, 6))
        sns.jointplot(
            data=indf,
            x=predictor_col,
            y=total_revenue_col,
            kind='scatter',
            height=8,
            marginal_kws=dict(bins=25, fill=True)
        )
        plt.xticks(rotation=45, ha='right') # Rotate labels by 45 degrees, align right
        plt.suptitle(f'Joint Plot of {predictor_col} vs {total_revenue_col}', y=1)
        plot_filename = f"jointplot_{predictor_col}_vs_{total_revenue_col}.png"
        plot_filepath = os.path.join(ModelTrain.plot_dir, plot_filename)
        plt.savefig(plot_filepath)
        self.logger.info(f"Saved joint plot of {predictor_col} vs {total_revenue_col} to {plot_filepath}")
        plt.cla() # clear the current axes
        plt.clf() # clear the current figure
        plt.close() # close the figure window
        return

    def performance_plots(
            self,
            indf: pd.DataFrame,
            model_results: Union[sm.OLS, sm.GLS],
            performance_var: str,
            resid: Union[np.ndarray, pd.Series],
            model_type: str
        ) -> None:
        """
        Generates and saves a bar plot of mean residuals by a specified performance variable.

        This function computes the residuals from the provided model results and
        groups them by the specified performance variable. It then creates a bar plot
        showing the mean residuals for each category of the performance variable.

        Parameters
        ----------
        indf : pd.DataFrame
            Input DataFrame containing the data used for modeling.
        model_results : sm.OLS
            Fitted OLS model results object from statsmodels.
        performance_var : str
            The name of the column in `indf` to group by for performance evaluation.
        resid : Union[np.ndarray, pd.Series]
            Pre-calculated residuals. If None, tries to access model_results.resid.

        Returns
        -------
        None
            The function saves the plot to a file and does not return any value.
        """
        # Calculate residuals
        indf = indf.copy()
        self.logger.info("Find class of residuals with model type {}".format(model_type))
        self.logger.info(type(resid))

        if resid is not None:
            indf['Residuals'] = resid
        else:
            indf['Residuals'] = model_results.resid

        # Group by performance variable and calculate mean residuals
        package_performance: pd.DataFrame = indf.groupby([performance_var], observed=True)['Residuals'].agg(
            ['mean', 'count']).sort_values(by='mean', ascending=False)

        self.logger.info(f"Mean residuals by {performance_var}:\n{package_performance}")
        # Create bar plot
        plt.figure(figsize=(10, 6))
        package_performance['mean'].plot(kind='bar', color='blue')
        plt.title(f'Mean Residuals by {performance_var}')
        plt.xlabel(performance_var)
        plt.ylabel('Mean Residuals')
        plt.xticks(rotation=45)
        plt.tight_layout()

        # Save plot to file
        plot_filename = f"{model_type}_mean_residuals_by_{performance_var}.png"
        plot_filepath = os.path.join(ModelTrain.plot_dir, plot_filename)
        plt.savefig(plot_filepath, dpi=300)
        self.logger.info(f"Saved {model_type} mean residuals plot for {performance_var} to {plot_filepath}")
        plt.cla() # clear the current axes
        plt.clf() # clear the current figure
        plt.close() # close the figure window

    def scatter_resid_with_predictors(
            self,
            indf: pd.DataFrame,
            predictor_col: str,
            model_results: sm.OLS,
            resid: Optional[np.ndarray],
            model_type: str
        ) -> None:
        """
        Generates and saves a scatter plot of residuals against a specified predictor variable.

        This function computes the residuals from the provided model results and
        creates a scatter plot showing the relationship between the residuals and
        the specified predictor variable.

        Parameters
        ----------
        indf : pd.DataFrame
            Input DataFrame containing the data used for modeling.
        predictor_col : str
            The name of the predictor column in `indf` to plot against residuals.
        model_results : sm.OLS
            Fitted OLS model results object from statsmodels
        resid : Optional[np.ndarray]
            Pre-calculated residuals. If None, tries to access model_results.resid.

        Returns
        -------
        None
            The function saves the plot to a file and does not return any value.
        """
        # Calculate residuals
        indf = indf.copy()
        if resid is not None:
            indf['Residuals'] = resid
        else:
            indf['Residuals'] = model_results.resid

        # Create scatter plot
        # self.logger.info(f"Generating scatter plot of residuals vs. {predictor_col}")
        plt.figure(figsize=(10, 6))
        plt.scatter(indf[predictor_col], indf['Residuals'], alpha=0.5)
        plt.xticks(rotation=45, ha='right') # Rotate labels by 45 degrees, align right
        plt.title(f'Residuals vs {predictor_col}')
        plt.xlabel(predictor_col)
        plt.ylabel('Residuals')
        plt.axhline(0, color='red', linestyle='--')
        plt.tight_layout()

        # Save plot to file
        plot_filename = f"{model_type}_residuals_vs_{predictor_col}.png"
        plot_filepath = os.path.join(ModelTrain.plot_dir, plot_filename)
        plt.savefig(plot_filepath, dpi=300)
        self.logger.info(f"Saved {model_type} residuals scatter plot for {predictor_col} to {plot_filepath}")
        plt.cla() # clear the current axes
        plt.clf() # clear the current figure
        plt.close() # close the figure window

    def ols_comprehensive_diagnostics(self, cv_folds: int = 5):
        """
        Run comprehensive OLS diagnostics with cross-validation.
        """
        # Basic OLS with CV
        self.setup_OLS_with_CV(cv_folds=cv_folds)

        # check if self has attribute final_ols_cv_predictions
        if not hasattr(self, 'final_ols_cv_predictions'):
            self.logger.error("final_ols_cv_predictions attribute not found. Please run setup_OLS_with_CV first.")
            return

        # make a 'Predicted' column in self.mod_dsn after checking 
        # for shape alignment between mod_dsn and self.final_ols_cv_predictions
        if self.mod_dsn.shape[0] == self.final_ols_cv_predictions.shape[0]:
            self.mod_dsn['Predicted'] = self.final_ols_cv_predictions
        else:
            self.logger.error(
                "Shape mismatch between mod_dsn and final_ols_cv_predictions. Please run setup_OLS_with_CV first."
                )
            raise ValueError(
                "Shape mismatch between mod_dsn and final_ols_cv_predictions. Please run setup_OLS_with_CV first."
                )

        # Additional diagnostics
        self._check_multicollinearity()
        self._check_homoscedasticity()
        self._check_normality()
        self._calculate_vif()

        # Performance summary
        self._generate_ols_performance_report()

    # check for multicollinearity
    def _check_multicollinearity(self):
        """Check for multicollinearity using Variance Inflation Factor (VIF)."""
        self.logger.info("\nMULTICOLLINEARITY CHECK")
        self._calculate_vif()

    # check for homoscedasticity
    def _check_homoscedasticity(self):
        """Check for homoscedasticity using residual plots."""
        self.logger.info("\nHOMOSCEDASTICITY CHECK")
        self.scatter_resid_with_predictors(
            self.mod_dsn,
            'Predicted',
            self.final_ols_results,
            self.final_ols_results.resid,
            model_type="OLS"
        )

    # check for normality
    def _check_normality(self):
        """Check for normality using residual plots."""
        self.logger.info("\nNORMALITY CHECK")
        self.scatter_resid_with_predictors(
            self.mod_dsn,
            'Predicted',
            self.final_ols_results,
            self.final_ols_results.resid,
            model_type="OLS"
        )

    def _calculate_vif(self):
        """Calculate Variance Inflation Factor for multicollinearity check."""
        from statsmodels.stats.outliers_influence import variance_inflation_factor

        X: pd.DataFrame = self.mod_dsn.loc[:, self.exog_glm]

        vif_data: pd.DataFrame = pd.DataFrame()
        vif_data["Feature"]: pd.Series = X.columns
        vif_data["VIF"]: pd.Series = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]

        self.vif_scores: pd.DataFrame = vif_data.sort_values('VIF', ascending=False)

        self.logger.info("\nVARIANCE INFLATION FACTORS (VIF)")
        high_vif: pd.DataFrame = self.vif_scores[self.vif_scores['VIF'] > 10]
        if not high_vif.empty:
            self.logger.warning("High VIF detected (potential multicollinearity):")
            for _, row in high_vif.iterrows():
                self.logger.warning(f"  {row['Feature']}: VIF = {row['VIF']:.2f}")

    def _generate_ols_performance_report(self):
        """Generate comprehensive performance report."""
        self.logger.info("\n" + "=" * 60)
        self.logger.info("COMPREHENSIVE OLS PERFORMANCE REPORT")
        self.logger.info("=" * 60)

        if hasattr(self, 'ols_cv_mean'):
            self.logger.info(f"Cross-Validation R²: {self.ols_cv_mean:.4f} (±{self.ols_cv_std * 2:.4f})")

        if hasattr(self, 'final_ols_results'):
            self.logger.info(f"Training R²: {self.final_ols_results.rsquared:.4f}")
            self.logger.info(f"Adjusted R²: {self.final_ols_results.rsquared_adj:.4f}")
            self.logger.info(f"F-statistic: {self.final_ols_results.fvalue:.2f}")
            self.logger.info(f"F-statistic p-value: {self.final_ols_results.f_pvalue:.4f}")

        if hasattr(self, 'ols_train_test_gap'):
            status = "⚠️ POTENTIAL OVERFITTING" if self.ols_train_test_gap > 0.1 else "✓ GOOD GENERALIZATION"
            self.logger.info(f"Train-CV Gap: {self.ols_train_test_gap:.4f} {status}")

    def find_highest_revenue_generating_companies(self, top_n: int = 20):
        """
        Find the highest revenue generating companies using multiple strategies.
        
        This method implements several analytical approaches to identify high-value customers:
        1. Direct revenue ranking
        2. Revenue by customer segment
        3. High-value feature adopters
        4. High-activity users
        5. Model-predicted high-value companies
        
        Parameters
        ----------
        top_n : int, default=20
            Number of top companies to display in each analysis
            
        Returns
        -------
        dict
            Dictionary containing DataFrames for each analysis strategy
        """
        self.logger.info("\n" + "=" * 80)
        self.logger.info("HIGHEST REVENUE GENERATING COMPANIES - COMPREHENSIVE ANALYSIS")
        self.logger.info("=" * 80)
        
        # Get the original customer data with all revenue columns
        customer_data = self.preprocessor.customer_data.copy()
        
        # ========================================================================
        # STRATEGY 1: DIRECT REVENUE RANKING
        # ========================================================================
        self.logger.info("\n" + "-" * 80)
        self.logger.info("STRATEGY 1: DIRECT REVENUE RANKING")
        self.logger.info("-" * 80)
        
        # Get all discounted revenue columns
        revenue_cols = [col for col in customer_data.columns 
                       if col.startswith('line_total_discounted_vat_0_rev_')]
        
        # Calculate total revenue per company
        customer_data['total_revenue'] = customer_data[revenue_cols].sum(axis=1)
        
        # Calculate revenue breakdown
        customer_data['revenue_package'] = customer_data.get('line_total_discounted_vat_0_rev_package', 0)
        customer_data['revenue_vouchers'] = customer_data.get('line_total_discounted_vat_0_rev_ex_vouchers', 0)
        customer_data['revenue_employees'] = customer_data.get('line_total_discounted_vat_0_rev_ex_employees', 0)
        customer_data['revenue_integrations'] = customer_data.get('line_total_discounted_vat_0_rev_integrations', 0)
        customer_data['revenue_mobile'] = customer_data.get('line_total_discounted_vat_0_rev_mobile', 0)
        customer_data['revenue_addon'] = customer_data.get('line_total_discounted_vat_0_rev_addon', 0)
        
        # Get top N companies by revenue
        top_revenue_companies = customer_data.nlargest(top_n, 'total_revenue')[[
            'id', 'package', 'company_type_label', 'tol_1_eng', 
            'headcount_class', 'revenue_class',
            'total_revenue', 'revenue_package', 'revenue_vouchers', 
            'revenue_employees', 'revenue_integrations', 'revenue_mobile', 'revenue_addon'
        ]]
        
        self.logger.info(f"\nTop {top_n} Companies by Total Revenue:")
        self.logger.info(f"\n{top_revenue_companies.to_string()}")
        
        # Summary statistics
        self.logger.info(f"\nRevenue Summary Statistics:")
        self.logger.info(f"Total Revenue (All Companies): €{customer_data['total_revenue'].sum():,.2f}")
        self.logger.info(f"Mean Revenue: €{customer_data['total_revenue'].mean():,.2f}")
        self.logger.info(f"Median Revenue: €{customer_data['total_revenue'].median():,.2f}")
        self.logger.info(f"Top {top_n} Companies Revenue: €{top_revenue_companies['total_revenue'].sum():,.2f}")
        self.logger.info(f"Top {top_n} Revenue Contribution: {(top_revenue_companies['total_revenue'].sum() / customer_data['total_revenue'].sum() * 100):.2f}%")
        
        # ========================================================================
        # STRATEGY 2: REVENUE BY CUSTOMER SEGMENT
        # ========================================================================
        self.logger.info("\n" + "-" * 80)
        self.logger.info("STRATEGY 2: REVENUE BY CUSTOMER SEGMENT")
        self.logger.info("-" * 80)
        
        # Analyze by package
        package_analysis = customer_data.groupby('package').agg({
            'total_revenue': ['sum', 'mean', 'median', 'count']
        }).round(2)
        package_analysis.columns = ['Total_Revenue', 'Avg_Revenue', 'Median_Revenue', 'Company_Count']
        package_analysis = package_analysis.sort_values('Total_Revenue', ascending=False)
        
        self.logger.info("\nRevenue by Package:")
        self.logger.info(f"\n{package_analysis.to_string()}")
        
        # Analyze by company type
        if 'company_type_label' in customer_data.columns:
            company_type_analysis = customer_data.groupby('company_type_label').agg({
                'total_revenue': ['sum', 'mean', 'median', 'count']
            }).round(2)
            company_type_analysis.columns = ['Total_Revenue', 'Avg_Revenue', 'Median_Revenue', 'Company_Count']
            company_type_analysis = company_type_analysis.sort_values('Total_Revenue', ascending=False)
            
            self.logger.info("\nRevenue by Company Type:")
            self.logger.info(f"\n{company_type_analysis.to_string()}")
        
        # Analyze by industry (tol_1_eng)
        if 'tol_1_eng' in customer_data.columns:
            industry_analysis = customer_data.groupby('tol_1_eng').agg({
                'total_revenue': ['sum', 'mean', 'median', 'count']
            }).round(2)
            industry_analysis.columns = ['Total_Revenue', 'Avg_Revenue', 'Median_Revenue', 'Company_Count']
            industry_analysis = industry_analysis.sort_values('Total_Revenue', ascending=False).head(10)
            
            self.logger.info("\nTop 10 Industries by Revenue:")
            self.logger.info(f"\n{industry_analysis.to_string()}")
        
        # Analyze by size class
        if 'headcount_class' in customer_data.columns:
            size_analysis = customer_data.groupby('headcount_class').agg({
                'total_revenue': ['sum', 'mean', 'median', 'count']
            }).round(2)
            size_analysis.columns = ['Total_Revenue', 'Avg_Revenue', 'Median_Revenue', 'Company_Count']
            size_analysis = size_analysis.sort_values('Total_Revenue', ascending=False)
            
            self.logger.info("\nRevenue by Headcount Class:")
            self.logger.info(f"\n{size_analysis.to_string()}")
        
        # ========================================================================
        # STRATEGY 3: HIGH-VALUE FEATURE ADOPTERS
        # ========================================================================
        self.logger.info("\n" + "-" * 80)
        self.logger.info("STRATEGY 3: HIGH-VALUE FEATURE ADOPTERS")
        self.logger.info("-" * 80)
        
        # Get add-on columns
        addon_cols = [col for col in customer_data.columns if col.startswith('add_')]
        
        if addon_cols:
            # Calculate feature adoption score
            customer_data['addon_count'] = customer_data[addon_cols].sum(axis=1)
            
            # Analyze revenue by addon adoption
            addon_analysis = customer_data.groupby('addon_count').agg({
                'total_revenue': ['sum', 'mean', 'median', 'count']
            }).round(2)
            addon_analysis.columns = ['Total_Revenue', 'Avg_Revenue', 'Median_Revenue', 'Company_Count']
            
            self.logger.info("\nRevenue by Number of Add-ons Adopted:")
            self.logger.info(f"\n{addon_analysis.to_string()}")
            
            # Find companies with high adoption AND high revenue
            high_adopters = customer_data[customer_data['addon_count'] >= 3].nlargest(top_n, 'total_revenue')[[
                'id', 'package', 'addon_count', 'total_revenue'
            ] + addon_cols]
            
            self.logger.info(f"\nTop {top_n} High-Feature-Adoption Companies:")
            self.logger.info(f"\n{high_adopters.to_string()}")
        
        # ========================================================================
        # STRATEGY 4: HIGH-ACTIVITY USERS
        # ========================================================================
        self.logger.info("\n" + "-" * 80)
        self.logger.info("STRATEGY 4: HIGH-ACTIVITY USERS")
        self.logger.info("-" * 80)
        
        # Calculate usage intensity metrics
        usage_metrics = {}
        
        if 'total_records_sum' in customer_data.columns:
            customer_data['revenue_per_voucher'] = customer_data['total_revenue'] / (customer_data['total_records_sum'] + 1)
            usage_metrics['total_records_sum'] = 'Total Vouchers'
        
        if 'total_SI_PI_vouchers_sum' in customer_data.columns:
            customer_data['revenue_per_invoice'] = customer_data['total_revenue'] / (customer_data['total_SI_PI_vouchers_sum'] + 1)
            usage_metrics['total_SI_PI_vouchers_sum'] = 'Total Invoices'
        
        if 'record_count_salary_mean' in customer_data.columns:
            customer_data['revenue_per_employee'] = customer_data['total_revenue'] / (customer_data['record_count_salary_mean'] + 1)
            usage_metrics['record_count_salary_mean'] = 'Avg Employees'
        
        # Find high-activity companies
        for metric_col, metric_name in usage_metrics.items():
            if metric_col in customer_data.columns:
                top_activity = customer_data.nlargest(top_n, metric_col)[[
                    'id', 'package', metric_col, 'total_revenue'
                ]]
                
                self.logger.info(f"\nTop {top_n} Companies by {metric_name}:")
                self.logger.info(f"\n{top_activity.to_string()}")
        
        # ========================================================================
        # STRATEGY 5: MODEL-PREDICTED HIGH-VALUE COMPANIES
        # ========================================================================
        self.logger.info("\n" + "-" * 80)
        self.logger.info("STRATEGY 5: MODEL-PREDICTED HIGH-VALUE COMPANIES")
        self.logger.info("-" * 80)
        
        if hasattr(self, 'final_ols_results') and hasattr(self, 'mod_dsn'):
            # DIAGNOSTIC: Log shapes and features for debugging
            self.logger.info("\n=== PREDICTION DIAGNOSTICS ===")
            self.logger.info(f"Model was trained with {len(self.final_ols_results.params)} parameters")
            self.logger.info(f"Model parameter names: {list(self.final_ols_results.params.index)}")
            self.logger.info(f"self.exog_glm has {len(self.exog_glm)} features")
            self.logger.info(f"mod_dsn has {len(self.mod_dsn.columns)} columns")
            self.logger.info(f"mod_dsn columns: {list(self.mod_dsn.columns)}")
            
            # Get the actual features used in the trained model
            model_features = list(self.final_ols_results.params.index)
            
            # Check which features from exog_glm are in mod_dsn
            available_features = [col for col in self.exog_glm if col in self.mod_dsn.columns]
            missing_features = [col for col in self.exog_glm if col not in self.mod_dsn.columns]
            
            if missing_features:
                self.logger.warning(f"WARNING: {len(missing_features)} features in exog_glm are missing from mod_dsn:")
                self.logger.warning(f"Missing features: {missing_features}")
            
            # Check if model features match available features
            model_feature_set = set(model_features)
            available_feature_set = set(available_features)
            
            if model_feature_set != available_feature_set:
                self.logger.warning("WARNING: Mismatch between model features and available features")
                extra_in_model = model_feature_set - available_feature_set
                extra_in_data = available_feature_set - model_feature_set
                
                if extra_in_model:
                    self.logger.warning(f"Features in model but not in data: {extra_in_model}")
                if extra_in_data:
                    self.logger.warning(f"Features in data but not in model: {extra_in_data}")
            
            # Use the intersection of model features and available columns
            # This ensures we only use features that both exist in mod_dsn AND were used in training
            prediction_features = [col for col in model_features if col in self.mod_dsn.columns]
            
            self.logger.info(f"\nUsing {len(prediction_features)} features for prediction")
            self.logger.info(f"Prediction features: {prediction_features}")
            
            # Get predictions using the correct feature set
            try:
                # Extract the data with only the features the model was trained on
                X_pred = self.mod_dsn[prediction_features]
                
                self.logger.info(f"\nPrediction data shape: {X_pred.shape}")
                self.logger.info(f"Expected shape: ({len(self.mod_dsn)}, {len(model_features)})")
                
                # Make predictions
                predictions = self.final_ols_results.predict(X_pred)
                
                self.logger.info("✓ Predictions successful!")
                
            except ValueError as e:
                self.logger.error(f"ValueError during prediction: {e}")
                self.logger.error(f"X_pred shape: {X_pred.shape}")
                self.logger.error(f"Model expects {len(model_features)} features")
                self.logger.error(f"Provided {X_pred.shape[1]} features")
                
                # Log detailed mismatch information
                self.logger.error("\n=== DETAILED MISMATCH ANALYSIS ===")
                self.logger.error(f"Model features ({len(model_features)}): {model_features}")
                self.logger.error(f"Prediction features ({len(prediction_features)}): {prediction_features}")
                
                # Skip this strategy if prediction fails
                self.logger.warning("⚠️ Skipping Strategy 5 due to prediction error")
                predictions = None
            
            # Only proceed if predictions were successful
            if predictions is not None:
                # Create analysis DataFrame
                prediction_analysis = pd.DataFrame({
                    'predicted_log_revenue': predictions,
                    'actual_log_revenue': self.mod_dsn[self.endog_glm],
                    'residual': self.mod_dsn[self.endog_glm] - predictions
                })
                
                # Convert back from log scale
                prediction_analysis['predicted_revenue'] = np.exp(prediction_analysis['predicted_log_revenue'])
                prediction_analysis['actual_revenue'] = np.exp(prediction_analysis['actual_log_revenue'])
                
                # Top predicted revenue companies
                top_predicted = prediction_analysis.nlargest(top_n, 'predicted_revenue')
                self.logger.info(f"\nTop {top_n} Companies by Predicted Revenue:")
                self.logger.info(f"\n{top_predicted[['predicted_revenue', 'actual_revenue', 'residual']].to_string()}")
                
                # Over-performers (positive residuals)
                over_performers = prediction_analysis.nlargest(top_n, 'residual')
                self.logger.info(f"\nTop {top_n} Over-Performing Companies (Actual > Predicted):")
                self.logger.info(f"\n{over_performers[['predicted_revenue', 'actual_revenue', 'residual']].to_string()}")
                
                # Under-performers (negative residuals) - potential churn risk
                under_performers = prediction_analysis.nsmallest(top_n, 'residual')
                self.logger.info(f"\nTop {top_n} Under-Performing Companies (Actual < Predicted) - CHURN RISK:")
                self.logger.info(f"\n{under_performers[['predicted_revenue', 'actual_revenue', 'residual']].to_string()}")
        else:
            self.logger.warning("⚠️ Skipping Strategy 5: Model results or design matrix not available")
        
        # ========================================================================
        # SUMMARY AND RECOMMENDATIONS
        # ========================================================================
        self.logger.info("\n" + "=" * 80)
        self.logger.info("SUMMARY AND KEY INSIGHTS")
        self.logger.info("=" * 80)
        
        self.logger.info("\n✓ Analysis Complete - Multiple strategies applied to identify high-value customers")
        self.logger.info(f"✓ Total companies analyzed: {len(customer_data)}")
        self.logger.info(f"✓ Total revenue: €{customer_data['total_revenue'].sum():,.2f}")
        
        # Store results for later use
        self.revenue_analysis_results = {
            'top_revenue_companies': top_revenue_companies,
            'package_analysis': package_analysis,
            'customer_data_with_metrics': customer_data
        }
        
        return self.revenue_analysis_results


if __name__ == "__main__":
    import traceback
    try:
        _ = PrepareInDatForModeling()
        # set up code for OLS with CV and with comprehensive diagnostics
        model_trainer = ModelTrain()
        model_trainer.setup_OLS_with_CV()
        model_trainer.ols_comprehensive_diagnostics()
        model_trainer.model_diagnostics(
            model_trainer.mod_dsn,
            model_trainer.final_ols_results,
            model_type="OLS"
        )

        # exclude top two features with highest VIF and re-run final model  
        top_two_features: pd.DataFrame = model_trainer.vif_scores.head(2)
        model_trainer.logger.info("\nTOP TWO FEATURES")
        model_trainer.logger.info(top_two_features)

        # remove top two features from model_trainer.exog_glm and re-run final model
        model_trainer.exog_glm: list = [col for col in model_trainer.exog_glm if col not in top_two_features.index]
        model_trainer.setup_OLS_with_CV()
        model_trainer.ols_comprehensive_diagnostics()
        model_trainer.model_diagnostics(
            model_trainer.mod_dsn,
            model_trainer.final_ols_results,
            model_type="OLS"
        )

        # log final model summary
        model_trainer.logger.info(model_trainer.final_ols_results.summary())

        # Find highest revenue generating companies using multiple strategies
        model_trainer.logger.info("\n\n" + "=" * 80)
        model_trainer.logger.info("RUNNING REVENUE ANALYSIS")
        model_trainer.logger.info("=" * 80)
        revenue_results = model_trainer.find_highest_revenue_generating_companies(top_n=20)
        
    except Exception as e:
        model_trainer.logger.error(f"Error in main: {e}")
        traceback.print_exc()
        sys.exit(1)
