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

    def setup_LASSO_CV(self, alpha: float = 0.01, cv_folds: int = 5, selection_method: str = "l1"):
        """
        Configure and run LASSO regression with cross-validation for optimal regularization.

        This method sets up and fits LASSO (Least Absolute Shrinkage and Selection Operator)
        regression models with the same data preparation as OLS, but with L1 regularization
        to handle multicollinearity and perform feature selection automatically.

        Workflow
        --------
        1. Uses the same data preparation pipeline as setup_OLS()
        2. Performs k-fold cross-validation to find optimal alpha (regularization strength)
        3. Fits final LASSO model with optimal alpha
        4. Provides feature importance analysis and coefficient interpretation

        Parameters
        ----------
        alpha : float, default=0.01
            Regularization strength (if using fixed alpha instead of CV)
        cv_folds : int, default=5
            Number of cross-validation folds for optimal alpha selection
        selection_method : str, default="l1"
            "l1" (LASSO) or "l1_cvxopt_cp" (alternative solver)

        Attributes Modified
        -------------------
        lasso_cv_results : statsmodels.regression.linear_model.RegressionResults
            Results from cross-validated LASSO
        final_lasso_results : statsmodels.regression.linear_model.RegressionResults
            Final LASSO model with optimal alpha
        lasso_coefficients : pandas.Series
            Selected coefficients with non-zero values
        optimal_alpha : float
            Best alpha value from cross-validation

        Examples
        --------
        >>> analyzer = YourClass()
        >>> analyzer.setup_LASSO()
        """
        try:
            # Reuse the same data preparation as OLS
            if not hasattr(self, 'mod_dsn') or not hasattr(self, 'exog_glm'):
                self.logger.info("Running OLS setup first to prepare data...")
                self.setup_OLS()

            self.logger.info("Setting up LASSO regression with cross-validation...")

            # Prepare data (same as OLS)
            X = self.mod_dsn.loc[:, self.exog_glm]
            y = self.mod_dsn.loc[:, self.endog_glm]

            # Standardize features for LASSO (important for regularization)
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            self.lasso_scaler = scaler  # Store for future predictions

            # Method 1: Cross-validated LASSO to find optimal alpha
            self.logger.info(f"Performing {cv_folds}-fold cross-validation for optimal alpha...")

            # Using statsmodels' OLS with L1 regularization
            lasso_cv_model = sm.OLS(y, X_scaled)

            # Perform cross-validation to find optimal alpha
            alphas = np.logspace(-4, 0, 50)  # Range of alpha values to test
            cv_scores = []

            for alpha_val in alphas:
                # Use k-fold cross-validation
                from sklearn.model_selection import KFold
                kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
                fold_scores = []

                for train_idx, test_idx in kf.split(X_scaled):
                    X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
                    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

                    # Fit LASSO on training fold
                    # provide selection method based on if it is OLS or LASSO
                    ols_selection_method = "cv"
                    lasso_fold = lasso_cv_model.fit_regularized(
                        alpha=alpha_val,
                        L1_wt=1.0,  # Pure LASSO (L1 regularization)
                        # method=ols_selection_method
                    )

                    # Predict on test fold and calculate score
                    y_pred = lasso_fold.predict(X_test)
                    mse = ((y_test - y_pred) ** 2).mean()
                    fold_scores.append(mse)

                cv_scores.append(np.mean(fold_scores))

            # Find optimal alpha (minimize MSE)
            optimal_alpha = alphas[np.argmin(cv_scores)]
            self.optimal_alpha = optimal_alpha
            self.logger.info(f"Optimal alpha from CV: {optimal_alpha:.6f}")

            # Method 2: Alternative using sklearn for CV (simpler approach)
            # the selection method in LassoCV is "cv" by default
            try:
                from sklearn.linear_model import LassoCV
                lassocv_selection_method = "cv"
                lasso_cv = LassoCV(
                    alphas=alphas,
                    cv=cv_folds,
                    random_state=42,
                    max_iter=10000,
                    # selection=lassocv_selection_method
                )
                lasso_cv.fit(X_scaled, y)
                optimal_alpha = lasso_cv.alpha_
                self.optimal_alpha = optimal_alpha
                self.logger.info(f"Optimal alpha from LassoCV: {optimal_alpha:.6f}")
            except ImportError:
                self.logger.warning("sklearn not available, using manual CV results")

            # Fit final LASSO model with optimal alpha using statsmodels
            self.logger.info("Fitting final LASSO model with optimal alpha...")
            self.final_lasso_results = lasso_cv_model.fit_regularized(
                alpha=optimal_alpha,
                L1_wt=1.0,  # Pure LASSO
                # method=selection_method
            )

            # Extract coefficients and create results summary
            lasso_coefs = pd.Series(
                self.final_lasso_results.params,
                index=self.exog_glm,
                name='LASSO_Coefficients'
            )

            # Identify selected features (non-zero coefficients)
            selected_features = lasso_coefs[lasso_coefs != 0]
            self.lasso_coefficients = selected_features

            self.logger.info(f"LASSO selected {len(selected_features)} features out of {len(self.exog_glm)}")
            self.logger.info("Selected features with non-zero coefficients:")
            for feature, coef in selected_features.items():
                self.logger.info(f"  {feature}: {coef:.6f}")

            # Compare with OLS results
            if hasattr(self, 'final_ols_results'):
                self._compare_lasso_ols_results()

            return self.final_lasso_results

        except Exception as e:
            self.logger.error(f"Error in LASSO setup: {str(e)}")
            raise

    def _compare_lasso_ols_results(self):
        """Compare LASSO and OLS results for model interpretation."""
        self.logger.info("Comparing LASSO and OLS results...")

        # Get OLS coefficients
        ols_coefs = pd.Series(
            self.final_ols_results.params,
            index=self.exog_glm,
            name='OLS_Coefficients'
        )

        # Get LASSO coefficients (already stored)
        lasso_coefs = self.lasso_coefficients.reindex(ols_coefs.index).fillna(0)

        # Create comparison DataFrame
        comparison_df = pd.DataFrame({
            'OLS_Coefficient': ols_coefs,
            'LASSO_Coefficient': lasso_coefs,
            'Difference': ols_coefs - lasso_coefs,
            'Selected_by_LASSO': lasso_coefs != 0
        })

        self.logger.info("Coefficient comparison (LASSO vs OLS):")
        self.logger.info(f"\n{comparison_df.to_string()}")

        # Log key differences
        n_selected = comparison_df['Selected_by_LASSO'].sum()
        n_total = len(comparison_df)
        self.logger.info(f"LASSO selected {n_selected}/{n_total} features ({n_selected/n_total*100:.1f}%)")

        # Identify features where LASSO and OLS disagree on sign
        sign_disagreements = comparison_df[
            (comparison_df['OLS_Coefficient'] * comparison_df['LASSO_Coefficient'] < 0) &
            (comparison_df['Selected_by_LASSO'])
        ]

        if not sign_disagreements.empty:
            self.logger.warning("Sign disagreements between OLS and LASSO:")
            self.logger.warning(f"\n{sign_disagreements[['OLS_Coefficient', 'LASSO_Coefficient']].to_string()}")

    def predict_lasso(self, new_data: pd.DataFrame = None):
        """
        Make predictions using the fitted LASSO model.

        Parameters
        ----------
        new_data : pd.DataFrame, optional
            New data for predictions. If None, uses training data.

        Returns
        -------
        pandas.Series
            Predicted values
        """
        if not hasattr(self, 'final_lasso_results'):
            raise ValueError("LASSO model not fitted. Call setup_LASSO() first.")

        if new_data is None:
            X = self.mod_dsn.loc[:, self.exog_glm]
        else:
            # Ensure all required columns are present
            missing_cols = set(self.exog_glm) - set(new_data.columns)
            if missing_cols:
                raise ValueError(f"Missing columns in new_data: {missing_cols}")
            X = new_data[self.exog_glm]

        # Scale features using the same scaler
        X_scaled = self.lasso_scaler.transform(X)

        # Make predictions
        predictions = self.final_lasso_results.predict(X_scaled)

        return pd.Series(predictions, index=X.index)

    def get_lasso_feature_importance(self, top_n: int = 10):
        """
        Get feature importance from LASSO model.

        Parameters
        ----------
        top_n : int, default=10
            Number of top features to return

        Returns
        -------
        pandas.Series
            Feature importance (absolute coefficient values)
        """
        if not hasattr(self, 'lasso_coefficients'):
            raise ValueError("LASSO model not fitted. Call setup_LASSO() first.")

        # Feature importance based on absolute coefficient values
        importance = self.lasso_coefficients.abs().sort_values(ascending=False)

        self.logger.info(f"Top {top_n} most important features by LASSO:")
        for feature, imp in importance.head(top_n).items():
            self.logger.info(f"  {feature}: {imp:.6f}")

        return importance.head(top_n)

    def setup_RIDGE(self):
        """
        Set up and fit a Ridge regression model for feature selection and revenue prediction.
        This method performs the following steps:
        1. Configures model as additive type and sets model_type to "RIDGE"
        2. Prepares predictor variables by:
            - Selecting relevant feature columns (packages, company types, industries, etc.)
            - Excluding specified columns (revenue columns, total records, vouchers)
            - Removing highly correlated variables (threshold=0.7)
        3. Prepares data by:
            - Replacing infinite values with NaN
            - Adding discount columns to predictors
            - Concatenating exogenous and endogenous variables
            - Dropping rows with missing values
        4. Standardizes the endogenous (outcome) variable
        5. Fits Ridge regression using elastic_net method with:
            - alpha=0.1 (penalty weight)
            - L1_wt=0.0 (pure Ridge, no Lasso component)
        6. Logs model parameters and non-zero coefficients
        The Ridge model is used for feature selection by penalizing large coefficients,
        which helps identify the most important predictors while handling multicollinearity.
        Attributes Set:
             additive_type (bool): Set to True to indicate additive model type
             model_type (str): Set to "RIDGE"
             exog_glm (List[str]): Final list of exogenous variable column names
             discounts_offered (pd.DataFrame): DataFrame containing discount column values
             final_ridge_results (sm.OLSResults): Fitted Ridge regression results
             mod_dsn (pd.DataFrame): Final modeling dataset with all variables
        Raises:
             Any exceptions from statsmodels OLS fitting or data preparation steps
        Notes:
             - Endogenous variable is standardized before fitting
             - Exogenous variables are NOT standardized
             - Uses elastic_net method with L1_wt=0.0 for pure Ridge regularization
             - RegularizedResults object has limited diagnostic methods compared to standard OLS
        """
        self.logger.info("Setting up Ridge model...")
        self.logger.info("Marking model as additive and setting model_type if unset...")
        self.additive_type = True
        self.model_type = "RIDGE"

        self.logger.info("Setting up Ridge model for feature selection.")
        self.logger.info("\n\n")

        # Reuse setup logic from setup_OLS to define endog and exog variables
        # This ensures consistency in data preparation
        self.additive_type = True
        if self.model_type is None:
            self.model_type = "Additive"

        # from OLS model self.endog_glm string name has already been appended with _logged
        predictor_cols_superset: List[str] = self.log_transformed_predictors_df.columns.tolist()

        exclude_cols: List[str] = []
        for colname in self.get_revenue_after_discounts_columns():
            exclude_cols.append(f"{colname}_logged")

        exclude_cols += [
            'total_records_mean_logged',
            'total_SI_PI_vouchers_mean_logged',
        ]

        # Select relevant predictor columns based on naming patterns
        # Package columns
        package_cols: List[str] = [
            col for col in predictor_cols_superset if col.lower().startswith("package")]
        # Company type columns
        company_type_cols: List[str] = [
            col for col in predictor_cols_superset if col.lower().startswith("company_type_")]
        # Level 1 Industry columns
        tol_1_eng_cols: List[str] = [
            col for col in predictor_cols_superset if col.startswith("tol_1_eng_")]
        # Level 2 Industry columns
        tol_2_eng_cols: List[str] = [
            col for col in predictor_cols_superset if col.lower().startswith("tol_2_eng_")]
        # Class columns
        _class_cols: List[str] = [
            col for col in predictor_cols_superset if col.lower().endswith("_class")]
        # Logged columns
        logged_cols: List[str] = [f"{col}_logged" for col in self.to_log_transform_columns(
        ) if col != self.endog_glm]
        # Addon usage columns
        add_usage_cols: List[str] = [
            col for col in predictor_cols_superset if col.lower() in self.addon_usage_columns]

        # Select columns to include in the model
        include_cols: List[str] = package_cols + company_type_cols + tol_1_eng_cols + \
            _class_cols + logged_cols + add_usage_cols

        # Exclude columns
        self.exog_glm: List[str] = [
            col for col in include_cols if col not in exclude_cols
        ]


        # Exclude highly correlated variables
        exog_subset: pd.DataFrame = self.log_transformed_predictors_and_outcome_df[self.exog_glm]
        exclude_correlated_cols: List[str] = self.calculate_and_exclude_highly_correlated_vars_from_predictors(
            exog_subset.corr(), threshold=0.7
        )
        exclude_cols += exclude_correlated_cols
        self.exog_glm: List[str] = [
            col for col in self.exog_glm if col not in exclude_cols
        ]

        self.logger.info(
            f"Final number of exogenous variables selected for Ridge: {len(self.exog_glm)}")

        # Prepare DataFrames
        exog_glm_df: pd.DataFrame = self.log_transformed_predictors_and_outcome_df[
            self.exog_glm].replace(
                [float('inf'), -float('inf')], float('nan')
        )

        # Add discounts offered
        discount_series: pd.Series = self.sum_discount_columns(self.preprocessor.customer_data)
        self.discounts_offered: pd.DataFrame = discount_series.to_frame(name=self.discount_column_name)
        exog_glm_df: pd.DataFrame = pd.concat(
            [exog_glm_df, self.discounts_offered], axis=1
        )

        endog_glm_df: pd.DataFrame = self.log_transformed_predictors_and_outcome_df[
            self.endog_glm].replace(
                [float('inf'), -float('inf')], float('nan')
        )

        mod_dsn: pd.DataFrame = pd.concat(
             [exog_glm_df, endog_glm_df], axis=1
         ).dropna()

        # Update discounts_offered to match dropped rows
        self.discounts_offered: pd.DataFrame = mod_dsn[[self.discount_column_name]]

        # Fit Ridge model
        # We use fit_regularized with L1_wt=0.0 for Ridge
        # alpha is the penalty weight.
        self.logger.info("Fitting Ridge model...")

        # standardize endogenous variable for ridge
        endog_glm_array: np.ndarray = mod_dsn.loc[:, self.endog_glm].values.reshape(-1, 1)
        endog_glm_array = StandardScaler().fit_transform(endog_glm_array)

        # do not standardize self.exog_glm for lasso as outcome variable is never standardized
        exog_glm_array: np.ndarray = mod_dsn.loc[:, self.exog_glm].values

        ridge_model = sm.OLS(
            endog=endog_glm_array,
            exog=exog_glm_array,
        )

        ridge_results: sm.OLSResults = ridge_model.fit_regularized(method='elastic_net', alpha=0.1, L1_wt=0.0)
        self.logger.info("Ridge model fitting completed.")

        # RegularizedResults doesn't have a summary() method.
        # We can log the params.
        self.logger.info("Ridge model parameters:")
        self.logger.info(ridge_results.params)

        # Filter for non-zero coefficients
        non_zero_params = ridge_results.params[ridge_results.params != 0]
        self.logger.info(f"Non-zero parameters: {non_zero_params}")

        self.logger.info("\n\n")
        self.logger.info("Ridge model diagnostics completed.")
        self.logger.info("\n\n")
        self.final_ridge_results = ridge_results
        self.mod_dsn = mod_dsn

    def setup_LASSO(self):
        """
        Configure and fit a LASSO (L1-penalized) linear regression model for feature
        selection on the prepared, log-transformed revenue modeling dataset.
        High-level workflow:
          1. Marks the model as additive and sets model_type if unset.
          2. Appends '_logged' to the endogenous (target) variable name and builds an
             initial superset of candidate predictors from the log-transformed frame.
          3. Excludes:
             - Logged versions of revenue-after-discounts columns.
             - Predefined aggregate columns (e.g., total_records_mean_logged).
             - Subsequently, highly correlated predictors above a specified threshold.
          4. Selects predictors based on naming conventions (package_, company_type_,
             tol_1_eng_, *_class, usage addon columns, plus logged transforms).
          5. Adds a discounts_offered column (computed externally) to the design matrix.
          6. Cleans infinities -> NaN and drops rows with any missing values.
          7. Standardizes ONLY the endogenous variable (note: atypical; usually
             predictors are standardized for LASSO) and leaves predictors as-is.
          8. Fits an OLS model with statsmodels using fit_regularized(method='elastic_net',
             alpha=0.1, L1_wt=1.0) to perform pure LASSO shrinkage.
          9. Logs final coefficient vector and filters non-zero coefficients for
             downstream feature interpretation.
         10. Persists fitted results and modeling dataset on instance attributes.
        Important implementation notes:
          - self.endog_glm is mutated: initially a string naming the column; later
            reassigned to a NumPy ndarray of standardized target values. This dual
            use can be error-prone if other methods expect a string. Consider storing
            the original name separately (e.g., self.endog_glm_name).
          - self.exog_glm likewise transitions from a list of column names to the
            NumPy design matrix. Similar caution applies.
          - Highly correlated predictors are removed using a pairwise Pearson
            correlation matrix and a hard threshold (0.7). This is performed prior
            to regularization, which can help stability but may also remove variables
            LASSO would have handled.
          - Infinite values in predictors/target are converted to NaN and rows with
            any NaN are dropped (complete-case analysis), which may bias if data are
            not MCAR.
          - alpha is hard-coded to 0.1; no cross-validation is performed. Model
            sparsity and selected features may be sensitive to this choice.
            This may require cross-validation to select alpha.
          - L1_wt=1.0 sets a pure LASSO penalty (no ridge component). To allow
            elastic net mixing, adjust L1_wt in (0,1).
          - Discounts offered are appended after initial predictor filtering; ensure
            discount_column_name is present and unique to avoid accidental overwrites.
        Side effects / attributes set or modified:
          - self.additive_type: bool flag set True.
          - self.model_type: set to "Additive" if previously None.
          - self.endog_glm: overwritten with ndarray of standardized target values.
          - self.exog_glm: overwritten with ndarray of selected predictors.
          - self.discounts_offered: DataFrame aligned to rows kept after dropna.
          - self.final_lasso_results: statsmodels.regularized.RegressionResults object.
          - self.mod_dsn: Final modeling DataFrame (predictors + target) after cleaning.
          - Logging: detailed progress, counts, parameters, and non-zero coefficients.
        Logging outputs include:
          - Initial and final predictor counts.
          - Parameters vector after regularized fitting.
          - Non-zero coefficients (selected features).
        Assumptions:
          - self.log_transformed_predictors_df and
            self.log_transformed_predictors_and_outcome_df exist and contain all
            referenced columns.
          - self.to_log_transform_columns() returns original (pre-suffix) column names.
          - self.get_revenue_after_discounts_columns() returns columns requiring exclusion.
          - self.sum_discount_columns(self.preprocessor.customer_data) returns a
            1D array-like compatible with DataFrame construction.
          - self.discount_column_name is defined.
        Potential improvements:
          - Introduce cross-validation (e.g., coordinate descent via sklearn) to
            select alpha.
          - Preserve original variable names separate from transformed arrays.
          - Standardize predictors for more conventional LASSO behavior.
          - Store feature importances (non-zero coefficients) in a dedicated attribute.
          - Parameterize correlation threshold and alpha externally.
        Returns:
          None. Results are stored on instance attributes.
        Raises:
          AttributeError: If required preprocessing attributes or column name lists
            are missing.
          KeyError: If expected columns are absent in the underlying DataFrames.
        """
        self.logger.info("Setting up LASSO model for feature selection.")
        self.logger.info("\n\n")

        # Reuse setup logic from setup_OLS to define endog and exog variables
        # This ensures consistency in data preparation
        self.additive_type = True
        if self.model_type is None:
            self.model_type = "Additive"

        # from OLS model self.endog_glm string name has already been appended with _logged
        predictor_cols_superset: List[str] = self.log_transformed_predictors_df.columns.tolist()

        exclude_cols: List[str] = []
        for colname in self.get_revenue_after_discounts_columns():
            exclude_cols.append(f"{colname}_logged")

        exclude_cols += [
            'total_records_mean_logged',
            'total_SI_PI_vouchers_mean_logged',
        ]

        # Select relevant predictor columns based on naming patterns
        # Package columns
        package_cols: List[str] = [
            col for col in predictor_cols_superset if col.lower().startswith("package")]
        # Company type columns
        company_type_cols: List[str] = [
            col for col in predictor_cols_superset if col.lower().startswith("company_type_")]
        # Level 1 Industry columns
        tol_1_eng_cols: List[str] = [
            col for col in predictor_cols_superset if col.startswith("tol_1_eng_")]
        # Level 2 Industry columns
        tol_2_eng_cols: List[str] = [
            col for col in predictor_cols_superset if col.lower().startswith("tol_2_eng_")]
        # Class columns
        _class_cols: List[str] = [
            col for col in predictor_cols_superset if col.lower().endswith("_class")]
        # Logged columns
        logged_cols: List[str] = [f"{col}_logged" for col in self.to_log_transform_columns(
        ) if col != self.endog_glm]
        # Addon usage columns
        add_usage_cols: List[str] = [
            col for col in predictor_cols_superset if col.lower() in self.addon_usage_columns]

        # Select columns to include in the model
        include_cols: List[str] = package_cols + company_type_cols + tol_1_eng_cols + \
            _class_cols + logged_cols + add_usage_cols

        # Exclude columns
        self.exog_glm: List[str] = [
            col for col in include_cols if col not in exclude_cols
        ]


        # Exclude highly correlated variables
        exog_subset: pd.DataFrame = self.log_transformed_predictors_and_outcome_df[self.exog_glm]
        exclude_correlated_cols: List[str] = self.calculate_and_exclude_highly_correlated_vars_from_predictors(
            exog_subset.corr(), threshold=0.7
        )
        exclude_cols += exclude_correlated_cols
        self.exog_glm: List[str] = [
            col for col in self.exog_glm if col not in exclude_cols
        ]

        self.logger.info(
            f"Final number of exogenous variables selected for LASSO: {len(self.exog_glm)}")

        # Prepare DataFrames
        exog_glm_df: pd.DataFrame = self.log_transformed_predictors_and_outcome_df[
            self.exog_glm].replace(
                [float('inf'), -float('inf')], float('nan')
        )

        # Add discounts offered
        self.discounts_offered: pd.DataFrame = pd.DataFrame(
            self.sum_discount_columns(self.preprocessor.customer_data), columns=[self.discount_column_name]
        )
        exog_glm_df: pd.DataFrame = pd.concat(
            [exog_glm_df, self.discounts_offered], axis=1
        )

        endog_glm_df: pd.DataFrame = self.log_transformed_predictors_and_outcome_df[
            self.endog_glm].replace(
                [float('inf'), -float('inf')], float('nan')
        )

        mod_dsn: pd.DataFrame = pd.concat(
            [exog_glm_df, endog_glm_df], axis=1
        ).dropna()

        # Update discounts_offered to match dropped rows
        self.discounts_offered: pd.DataFrame = mod_dsn[[self.discount_column_name]]

        # Fit LASSO model
        # We use fit_regularized with L1_wt=1.0 for Lasso
        # alpha is the penalty weight.
        self.logger.info("Fitting LASSO model...")

        # standardize endogenous variable for lasso
        endog_glm_array: np.ndarray = mod_dsn.loc[:, self.endog_glm].values.reshape(-1, 1)
        endog_glm_array = StandardScaler().fit_transform(endog_glm_array)

        # do not standardize self.exog_glm for lasso as outcome variable is never standardized
        exog_glm_array: np.ndarray = mod_dsn.loc[:, self.exog_glm].values

        lasso_model = sm.OLS(
            endog=endog_glm_array,
            exog=exog_glm_array,
        )

        lasso_results: sm.OLSResults = lasso_model.fit_regularized(method='elastic_net', alpha=0.1, L1_wt=1.0)
        self.logger.info("LASSO model fitting completed.")

        # RegularizedResults doesn't have a summary() method.
        # We can log the params.
        self.logger.info("LASSO model parameters:")
        self.logger.info(lasso_results.params)

        # Filter for non-zero coefficients
        non_zero_params = lasso_results.params[lasso_results.params != 0]
        self.logger.info(f"Non-zero parameters: {non_zero_params}")

        self.logger.info("\n\n")
        self.logger.info("LASSO model diagnostics completed.")
        self.logger.info("\n\n")
        self.final_lasso_results = lasso_results
        self.mod_dsn = mod_dsn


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

        X = self.mod_dsn.loc[:, self.exog_glm]

        vif_data = pd.DataFrame()
        vif_data["Feature"] = X.columns
        vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]

        self.vif_scores = vif_data.sort_values('VIF', ascending=False)

        self.logger.info("\nVARIANCE INFLATION FACTORS (VIF)")
        high_vif = self.vif_scores[self.vif_scores['VIF'] > 10]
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
        
    except Exception as e:
        logger.error(f"Error in main: {e}")
        traceback.print_exc()
        sys.exit(1)
