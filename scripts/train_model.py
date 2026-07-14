"""
ML Model Training Script
Train and evaluate machine learning models for price prediction
"""

import sys
import argparse
import json
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
from loguru import logger

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ml.models.lstm import LSTMModel, XGBoostModel, EnsembleModel, SignalGenerator, ModelConfig
from data.storage.database import Database
from data.features.technical import FeatureGenerator, TechnicalIndicators


def prepare_ml_data(
    symbol: str,
    timeframe: str,
    features: list = None,
    target_horizon: int = 12,
    train_size: float = 0.8
) -> dict:
    """
    Prepare data for ML training.

    Args:
        symbol: Trading pair symbol
        timeframe: Timeframe
        features: List of features to use
        target_horizon: Prediction horizon (periods ahead)
        train_size: Training set proportion

    Returns:
        Dict with train/test data
    """
    logger.info(f"Preparing ML data for {symbol} {timeframe}")

    # Load data from database
    db = Database()
    df = db.get_ohlcv(symbol, timeframe)

    if df.empty:
        logger.error("No data found. Run download_data.py first.")
        return {}

    logger.info(f"Loaded {len(df)} candles")

    # Generate features
    feature_gen = FeatureGenerator(df)
    features_df = feature_gen.generate_all_features()

    # Define features to use
    if features is None:
        features = [
            'close', 'volume', 'high', 'low', 'open',
            'sma_20', 'sma_50', 'ema_12', 'ema_26',
            'rsi_14', 'macd', 'macd_signal', 'macd_hist',
            'bb_upper', 'bb_lower', 'atr_14',
            'stoch_k', 'stoch_d',
            'returns', 'volume_ratio'
        ]

    # Filter available features
    features = [f for f in features if f in features_df.columns]

    # Generate target (future returns)
    target = feature_gen.generate_target(horizon=target_horizon, mode='regression')

    # Align
    features_df = features_df[features]
    features_df = features_df.iloc[:-target_horizon]
    target = target.iloc[:-target_horizon]

    # Split
    split_idx = int(len(features_df) * train_size)

    X_train = features_df.iloc[:split_idx].values
    X_test = features_df.iloc[split_idx:].values
    y_train = target.iloc[:split_idx].values
    y_test = target.iloc[split_idx:].values

    logger.info(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    logger.info(f"Features: {len(features)}")

    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'feature_names': features,
        'data': df,
        'split_idx': split_idx
    }


def train_model(
    model_type: str,
    data: dict,
    epochs: int = 100,
    batch_size: int = 64
) -> object:
    """
    Train ML model.

    Args:
        model_type: Type of model ('lstm', 'xgboost')
        data: Training data dict
        epochs: Training epochs
        batch_size: Batch size

    Returns:
        Trained model
    """
    logger.info(f"Training {model_type} model...")

    if model_type.lower() == 'lstm':
        config = ModelConfig(
            model_name=f"lstm_{model_type}_{datetime.now().strftime('%Y%m%d')}",
            model_type='lstm',
            epochs=epochs,
            batch_size=batch_size,
            lstm_units=[128, 64, 32],
            dropout=0.2
        )

        model = LSTMModel(config)

        # Prepare sequences for LSTM
        X_train_seq, y_train_seq = model.create_sequences(
            data['X_train'], data['y_train'],
            seq_length=60, horizon=1
        )

        X_val = X_train_seq[-100:]
        y_val = y_train_seq[-100:]
        X_train = X_train_seq[:-100]
        y_train = y_train_seq[:-100]

        history = model.train(
            X_train, y_train,
            X_val, y_val
        )

    elif model_type.lower() == 'xgboost':
        config = ModelConfig(
            model_name=f"xgboost_{model_type}_{datetime.now().strftime('%Y%m%d')}",
            model_type='xgboost',
            n_estimators=500,
            max_depth=6
        )

        model = XGBoostModel(config)

        history = model.train(
            data['X_train'], data['y_train'],
            data['X_test'], data['y_test']
        )

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    logger.info(f"Training complete!")

    return model


def evaluate_model(model, data: dict) -> dict:
    """Evaluate trained model"""
    logger.info("Evaluating model...")

    metrics = model.evaluate(data['X_test'], data['y_test'])

    logger.info(f"\n{'='*60}")
    logger.info("MODEL EVALUATION RESULTS")
    logger.info(f"{'='*60}")
    logger.info(f"MSE: {metrics['mse']:.6f}")
    logger.info(f"RMSE: {metrics['rmse']:.6f}")
    logger.info(f"MAE: {metrics['mae']:.6f}")
    logger.info(f"Direction Accuracy: {metrics['direction_accuracy']*100:.2f}%")
    logger.info(f"{'='*60}")

    if 'feature_importance' in metrics:
        logger.info("\nTop 10 Feature Importance:")
        if isinstance(metrics['feature_importance'], dict):
            sorted_features = sorted(
                metrics['feature_importance'].items(),
                key=lambda x: x[1],
                reverse=True
            )
            for feat, imp in sorted_features[:10]:
                logger.info(f"  {feat}: {imp:.4f}")

    return metrics


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Train ML models for trading')

    parser.add_argument(
        '--symbol', '-s',
        type=str,
        default='BTCUSDT',
        help='Trading pair symbol (default: BTCUSDT)'
    )

    parser.add_argument(
        '--timeframe', '-t',
        type=str,
        default='1h',
        help='Timeframe (default: 1h)'
    )

    parser.add_argument(
        '--model', '-m',
        type=str,
        choices=['lstm', 'xgboost', 'ensemble'],
        default='xgboost',
        help='Model type (default: xgboost)'
    )

    parser.add_argument(
        '--epochs', '-e',
        type=int,
        default=100,
        help='Training epochs for LSTM (default: 100)'
    )

    parser.add_argument(
        '--batch-size', '-b',
        type=int,
        default=64,
        help='Batch size (default: 64)'
    )

    parser.add_argument(
        '--horizon', '-H',
        type=int,
        default=12,
        help='Prediction horizon in periods (default: 12)'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        help='Output path for trained model'
    )

    parser.add_argument(
        '--evaluate',
        action='store_true',
        help='Evaluate model after training'
    )

    args = parser.parse_args()

    # Prepare data
    data = prepare_ml_data(
        symbol=args.symbol,
        timeframe=args.timeframe,
        target_horizon=args.horizon
    )

    if not data:
        return

    # Train model
    if args.model == 'ensemble':
        # Train both and create ensemble
        logger.info("Training ensemble model...")

        lstm_config = ModelConfig(model_type='lstm', epochs=args.epochs, batch_size=args.batch_size)
        lstm_model = LSTMModel(lstm_config)

        # Prepare sequences
        lstm = LSTMModel(ModelConfig(model_type='lstm'))
        X_train_seq, y_train_seq = lstm.create_sequences(
            data['X_train'], data['y_train'],
            seq_length=60, horizon=1
        )
        X_val = X_train_seq[-100:]
        y_val = y_train_seq[-100:]
        X_train = X_train_seq[:-100]
        y_train = y_train_seq[:-100]

        lstm_model.train(X_train, y_train, X_val, y_val)

        xgb_model = XGBoostModel(ModelConfig(model_type='xgboost'))
        xgb_model.train(data['X_train'], data['y_train'])

        model = EnsembleModel([lstm_model, xgb_model])
        model.set_weights([0.4, 0.6])  # Weight LSTM less due to sequence format

    else:
        model = train_model(
            model_type=args.model,
            data=data,
            epochs=args.epochs,
            batch_size=args.batch_size
        )

    # Evaluate
    if args.evaluate:
        metrics = evaluate_model(model, data)

    # Save model
    if args.output:
        output_path = Path(args.output)
        model.save(output_path)
        logger.info(f"Model saved to {args.output}")

        # Save metrics
        if args.evaluate:
            metrics_path = output_path.with_suffix('.metrics.json')
            with open(metrics_path, 'w') as f:
                json.dump(metrics, f, indent=2, default=str)
            logger.info(f"Metrics saved to {metrics_path}")


if __name__ == '__main__':
    main()
