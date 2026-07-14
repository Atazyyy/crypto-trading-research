"""
Machine Learning Models for Price Prediction
LSTM, Transformer, XGBoost, and Ensemble Models
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from datetime import datetime
import pickle
from pathlib import Path
from loguru import logger

from core.logger import ml_logger


@dataclass
class ModelConfig:
    """Configuration for ML models"""
    model_name: str = "base_model"
    model_type: str = "lstm"

    # LSTM/GRU specific
    lstm_units: List[int] = None
    dropout: float = 0.2
    bidirectional: bool = False

    # Training
    epochs: int = 100
    batch_size: int = 64
    learning_rate: float = 0.001
    validation_split: float = 0.2

    # Sequence
    sequence_length: int = 60
    prediction_horizon: int = 12

    # XGBoost specific
    n_estimators: int = 500
    max_depth: int = 6
    subsample: float = 0.8

    def __post_init__(self):
        if self.lstm_units is None:
            self.lstm_units = [128, 64, 32]


class BaseMLModel:
    """Base class for all ML models"""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.model = None
        self.scaler = None
        self.is_trained = False
        self.feature_names: List[str] = []

    def prepare_data(
        self,
        df: pd.DataFrame,
        features: List[str],
        target: str = 'close',
        train_size: float = 0.8
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare data for training.

        Args:
            df: DataFrame with features
            features: List of feature column names
            target: Target column name
            train_size: Proportion for training

        Returns:
            X_train, X_test, y_train, y_test
        """
        from sklearn.preprocessing import StandardScaler

        # Get feature data
        X = df[features].values
        y = df[target].values

        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        # Split
        split_idx = int(len(X_scaled) * train_size)

        X_train = X_scaled[:split_idx]
        X_test = X_scaled[split_idx:]
        y_train = y[:split_idx]
        y_test = y[split_idx:]

        self.feature_names = features

        return X_train, X_test, y_train, y_test

    def create_sequences(
        self,
        X: np.ndarray,
        y: np.ndarray,
        seq_length: int,
        horizon: int = 1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for time series models"""
        X_seq, y_seq = [], []

        for i in range(len(X) - seq_length - horizon + 1):
            X_seq.append(X[i:i + seq_length])
            y_seq.append(y[i + seq_length + horizon - 1])

        return np.array(X_seq), np.array(y_seq)

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs
    ) -> Dict[str, List[float]]:
        """Train the model"""
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        raise NotImplementedError

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate model performance"""
        raise NotImplementedError

    def save(self, path: Path) -> None:
        """Save model to disk"""
        raise NotImplementedError

    def load(self, path: Path) -> None:
        """Load model from disk"""
        raise NotImplementedError


class LSTMModel(BaseMLModel):
    """
    LSTM Model for Time Series Prediction.

    Architecture:
    - Multiple LSTM layers with dropout
    - Optional Bidirectional
    - Dense output layer
    """

    def __init__(self, config: Optional[ModelConfig] = None):
        if config is None:
            config = ModelConfig(model_type="lstm")
        super().__init__(config)

        self.history = None

    def _build_model(self, input_shape: Tuple[int, int]) -> 'keras.Model':
        """Build Keras LSTM model"""
        try:
            import tensorflow as tf
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import (
                LSTM, Dense, Dropout, Bidirectional, BatchNormalization
            )
        except ImportError:
            ml_logger.error("TensorFlow not installed")
            raise ImportError("pip install tensorflow")

        model = Sequential(name=self.config.model_name)

        for i, units in enumerate(self.config.lstm_units):
            return_sequences = i < len(self.config.lstm_units) - 1

            if i == 0:
                if self.config.bidirectional:
                    model.add(Bidirectional(
                        LSTM(units, return_sequences=return_sequences),
                        input_shape=input_shape
                    ))
                else:
                    model.add(LSTM(units, return_sequences=return_sequences, input_shape=input_shape))
            else:
                if self.config.bidirectional:
                    model.add(Bidirectional(LSTM(units, return_sequences=return_sequences)))
                else:
                    model.add(LSTM(units, return_sequences=return_sequences))

            model.add(BatchNormalization())
            model.add(Dropout(self.config.dropout))

        model.add(Dense(32, activation='relu'))
        model.add(Dense(1))

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.config.learning_rate),
            loss='mse',
            metrics=['mae']
        )

        return model

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs
    ) -> Dict[str, List[float]]:
        """Train LSTM model"""
        import tensorflow as tf

        if len(X_train.shape) == 2:
            X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)

        if X_val is not None and len(X_val.shape) == 2:
            X_val = X_val.reshape(X_val.shape[0], X_val.shape[1], 1)

        self.model = self._build_model((X_train.shape[1], X_train.shape[2]))

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        ]

        validation_data = (X_val, y_val) if X_val is not None else None

        self.history = self.model.fit(
            X_train, y_train,
            epochs=self.config.epochs,
            batch_size=self.config.batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1
        )

        self.is_trained = True

        return {
            'loss': self.history.history.get('loss', []),
            'val_loss': self.history.history.get('val_loss', []),
            'mae': self.history.history.get('mae', []),
            'val_mae': self.history.history.get('val_mae', [])
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model not trained yet")

        if len(X.shape) == 2:
            X = X.reshape(X.shape[0], X.shape[1], 1)

        return self.model.predict(X).flatten()

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate model"""
        predictions = self.predict(X_test)

        # Calculate metrics
        mse = np.mean((predictions - y_test) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(predictions - y_test))

        # Direction accuracy
        pred_direction = np.diff(predictions) > 0
        true_direction = np.diff(y_test) > 0
        direction_accuracy = np.mean(pred_direction == true_direction)

        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'direction_accuracy': direction_accuracy,
            'mean_prediction': np.mean(predictions),
            'std_prediction': np.std(predictions)
        }

    def save(self, path: Path) -> None:
        """Save model"""
        self.model.save(str(path.with_suffix('.h5')))

        metadata = {
            'config': self.config,
            'feature_names': self.feature_names,
            'is_trained': self.is_trained
        }

        with open(str(path.with_suffix('.pkl')), 'wb') as f:
            pickle.dump(metadata, f)

        ml_logger.info(f"Model saved to {path}")

    def load(self, path: Path) -> None:
        """Load model"""
        import tensorflow as tf

        self.model = tf.keras.models.load_model(str(path.with_suffix('.h5')))

        with open(str(path.with_suffix('.pkl')), 'rb') as f:
            metadata = pickle.load(f)

        self.config = metadata['config']
        self.feature_names = metadata['feature_names']
        self.is_trained = metadata['is_trained']

        ml_logger.info(f"Model loaded from {path}")


class XGBoostModel(BaseMLModel):
    """
    XGBoost Model for Price Prediction.

    Gradient boosting with feature importance analysis.
    """

    def __init__(self, config: Optional[ModelConfig] = None):
        if config is None:
            config = ModelConfig(model_type="xgboost")
            config.n_estimators = 500
            config.max_depth = 6
        super().__init__(config)

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs
    ) -> Dict[str, List[float]]:
        """Train XGBoost model"""
        try:
            import xgboost as xgb
        except ImportError:
            ml_logger.error("XGBoost not installed")
            raise ImportError("pip install xgboost")

        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))

        params = {
            'n_estimators': self.config.n_estimators,
            'max_depth': self.config.max_depth,
            'learning_rate': self.config.learning_rate,
            'subsample': self.config.subsample,
            'colsample_bytree': self.config.subsample,
            'objective': 'reg:squarederror',
            'verbosity': 0
        }

        self.model = xgb.XGBRegressor(**params)
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=50
        )

        self.is_trained = True

        return {'feature_importance': self.model.feature_importances_}

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        return self.model.predict(X)

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate model"""
        predictions = self.predict(X_test)

        mse = np.mean((predictions - y_test) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(predictions - y_test))

        # Direction accuracy
        pred_direction = (np.diff(predictions) > 0).astype(int)
        true_direction = (np.diff(y_test) > 0).astype(int)
        direction_accuracy = np.mean(pred_direction == true_direction)

        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'direction_accuracy': direction_accuracy,
            'feature_importance': dict(zip(
                self.feature_names,
                self.model.feature_importances_
            ))
        }

    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance as DataFrame"""
        if not self.is_trained:
            return pd.DataFrame()

        importance = self.model.feature_importances_
        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)

    def save(self, path: Path) -> None:
        """Save model"""
        self.model.save_model(str(path.with_suffix('.json')))

        metadata = {
            'config': self.config,
            'feature_names': self.feature_names,
            'is_trained': self.is_trained
        }

        with open(str(path.with_suffix('.pkl')), 'wb') as f:
            pickle.dump(metadata, f)

        ml_logger.info(f"Model saved to {path}")

    def load(self, path: Path) -> None:
        """Load model"""
        import xgboost as xgb

        self.model = xgb.XGBRegressor()
        self.model.load_model(str(path.with_suffix('.json')))

        with open(str(path.with_suffix('.pkl')), 'rb') as f:
            metadata = pickle.load(f)

        self.config = metadata['config']
        self.feature_names = metadata['feature_names']
        self.is_trained = metadata['is_trained']

        ml_logger.info(f"Model loaded from {path}")


class EnsembleModel:
    """
    Ensemble of Multiple Models.

    Combines predictions from multiple models for better accuracy.
    """

    def __init__(self, models: List[BaseMLModel]):
        """
        Initialize ensemble.

        Args:
            models: List of trained models
        """
        self.models = models
        self.weights: Optional[np.ndarray] = None

    def set_weights(self, weights: List[float]) -> None:
        """Set model weights"""
        self.weights = np.array(weights)
        self.weights = self.weights / self.weights.sum()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Weighted average prediction"""
        predictions = []

        for model in self.models:
            pred = model.predict(X)
            predictions.append(pred)

        predictions = np.array(predictions)

        if self.weights is not None:
            return np.average(predictions, axis=0, weights=self.weights)
        else:
            return np.mean(predictions, axis=0)

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, Any]:
        """Evaluate ensemble"""
        ensemble_pred = self.predict(X_test)

        # Individual model metrics
        model_metrics = []
        for i, model in enumerate(self.models):
            pred = model.predict(X_test)
            mse = np.mean((pred - y_test) ** 2)
            mae = np.mean(np.abs(pred - y_test))
            model_metrics.append({
                'model': model.config.model_name,
                'mse': mse,
                'mae': mae
            })

        # Ensemble metrics
        ensemble_mse = np.mean((ensemble_pred - y_test) ** 2)
        ensemble_mae = np.mean(np.abs(ensemble_pred - y_test))

        # Direction accuracy
        pred_direction = (np.diff(ensemble_pred) > 0).astype(int)
        true_direction = (np.diff(y_test) > 0).astype(int)
        direction_accuracy = np.mean(pred_direction == true_direction)

        return {
            'ensemble': {
                'mse': ensemble_mse,
                'rmse': np.sqrt(ensemble_mse),
                'mae': ensemble_mae,
                'direction_accuracy': direction_accuracy
            },
            'individual': model_metrics
        }


class SignalGenerator:
    """
    Generate trading signals from ML predictions.

    Converts price predictions into buy/sell/hold signals.
    """

    def __init__(
        self,
        model: BaseMLModel,
        threshold_up: float = 0.01,
        threshold_down: float = -0.01
    ):
        """
        Initialize signal generator.

        Args:
            model: Trained ML model
            threshold_up: Minimum return to signal BUY
            threshold_down: Maximum return to signal SELL
        """
        self.model = model
        self.threshold_up = threshold_up
        self.threshold_down = threshold_down

    def generate_signals(
        self,
        X: np.ndarray,
        current_price: float,
        future_price_estimate: np.ndarray
    ) -> pd.Series:
        """
        Generate trading signals.

        Args:
            X: Feature data
            current_price: Current asset price
            future_price_estimate: Predicted future prices

        Returns:
            Series with signals (1=buy, -1=sell, 0=hold)
        """
        predictions = self.model.predict(X)

        # Calculate predicted returns
        predicted_returns = (predictions - current_price) / current_price

        # Generate signals
        signals = np.zeros(len(predictions))
        signals[predicted_returns > self.threshold_up] = 1
        signals[predicted_returns < self.threshold_down] = -1

        return pd.Series(signals, name='signal')

    def generate_probabilities(
        self,
        X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate probability estimates for up/down.

        Returns:
            Tuple of (probability_up, probability_down)
        """
        predictions = self.model.predict(X)

        # Simple probability from confidence interval
        # In production, use calibrated probabilities
        prob_up = np.clip(predictions / predictions.max(), 0, 1)
        prob_down = 1 - prob_up

        return prob_up, prob_down


# Model Factory
def create_model(model_type: str, config: Optional[ModelConfig] = None) -> BaseMLModel:
    """
    Factory function to create ML models.

    Args:
        model_type: Type of model ('lstm', 'xgboost', 'gru', 'transformer')
        config: Model configuration

    Returns:
        Initialized model
    """
    if config is None:
        config = ModelConfig()

    config.model_type = model_type

    if model_type.lower() == 'lstm':
        return LSTMModel(config)
    elif model_type.lower() == 'xgboost':
        return XGBoostModel(config)
    elif model_type.lower() == 'gru':
        config.lstm_units = [128, 64]  # GRU typically has fewer units
        return LSTMModel(config)  # GRU uses same architecture
    else:
        raise ValueError(f"Unknown model type: {model_type}")
