"""
Dashboard Application - Plotly Dash
Real-time monitoring and analytics dashboard
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import dash
from dash import dcc, html, callback, Output, Input, State
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Try to import optional dependencies
try:
    import dash_bootstrap_components as dbc
    BOOTSTRAP_AVAILABLE = True
except ImportError:
    BOOTSTRAP_AVAILABLE = False
    # Create dummy module for type checking
    class DBCDummy:
        pass
    dbc = DBCDummy()
    print("dash_bootstrap_components not available, using basic styling")

# Initialize Dash app
app = dash.Dash(__name__)

# Basic CSS styling
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        <title>Crypto Trading Research Dashboard</title>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
            body {
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                background: #0d1117;
                color: #c9d1d9;
                margin: 0;
                padding: 20px;
            }
            .header {
                background: linear-gradient(135deg, #161b22 0%, #21262d 100%);
                padding: 20px;
                border-radius: 12px;
                margin-bottom: 20px;
                border: 1px solid #30363d;
            }
            .card {
                background: #161b22;
                border-radius: 12px;
                padding: 20px;
                margin-bottom: 20px;
                border: 1px solid #30363d;
            }
            .metric {
                text-align: center;
                padding: 15px;
            }
            .metric-value {
                font-size: 2em;
                font-weight: bold;
                margin: 10px 0;
            }
            .metric-label {
                color: #8b949e;
                font-size: 0.9em;
                text-transform: uppercase;
            }
            .positive { color: #3fb950; }
            .negative { color: #f85149; }
            .neutral { color: #c9d1d9; }
            .controls {
                display: flex;
                gap: 15px;
                flex-wrap: wrap;
                margin-bottom: 20px;
            }
            select, input {
                background: #21262d;
                border: 1px solid #30363d;
                color: #c9d1d9;
                padding: 10px 15px;
                border-radius: 8px;
                font-size: 14px;
            }
            .chart-container {
                background: #161b22;
                border-radius: 12px;
                padding: 20px;
                border: 1px solid #30363d;
                margin-bottom: 20px;
            }
            table {
                width: 100%;
                border-collapse: collapse;
            }
            th {
                background: #21262d;
                padding: 12px;
                text-align: left;
                border-bottom: 2px solid #30363d;
            }
            td {
                padding: 10px 12px;
                border-bottom: 1px solid #21262d;
            }
            tr:hover {
                background: #21262d;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        {%config%}
        {%scripts%}
        {%renderer%}
    </body>
</html>
'''


# ============================================================================
# DATA GENERATION
# ============================================================================

def generate_sample_data(symbol='BTCUSDT', days=365):
    """Generate sample data for dashboard"""
    dates = pd.date_range(end=datetime.now(), periods=days, freq='D')

    np.random.seed(42)
    base_price = 80000 if 'BTC' in symbol else 2000
    returns = np.random.randn(days) * 0.03
    prices = base_price * np.exp(np.cumsum(returns))

    df = pd.DataFrame({
        'timestamp': dates,
        'open': prices * (1 + np.random.randn(days) * 0.01),
        'high': prices * (1 + np.abs(np.random.randn(days)) * 0.02),
        'low': prices * (1 - np.abs(np.random.randn(days)) * 0.02),
        'close': prices,
        'volume': np.random.randint(1000000, 10000000, days)
    })

    return df


def get_strategy_results(symbol='BTCUSDT'):
    """Get sample backtest results based on symbol"""
    # Generate pseudo-random but consistent results based on symbol
    np.random.seed(hash(symbol) % 2**32)

    strategies = [
        {'Strategy': 'BB(20,2.0)', 'Return': np.random.uniform(0.5, 2.0), 'Sharpe': np.random.uniform(0.8, 1.5), 'Sortino': np.random.uniform(1.0, 2.0), 'MaxDD': -np.random.uniform(8, 15), 'WinRate': np.random.uniform(55, 75), 'Trades': np.random.randint(5, 50)},
        {'Strategy': 'MACD(12,26,9)', 'Return': np.random.uniform(-0.5, 1.5), 'Sharpe': np.random.uniform(0.5, 1.2), 'Sortino': np.random.uniform(0.8, 1.5), 'MaxDD': -np.random.uniform(10, 20), 'WinRate': np.random.uniform(45, 60), 'Trades': np.random.randint(20, 100)},
        {'Strategy': 'MA(20,50)', 'Return': np.random.uniform(0.0, 1.0), 'Sharpe': np.random.uniform(0.3, 0.8), 'Sortino': np.random.uniform(0.5, 1.0), 'MaxDD': -np.random.uniform(8, 12), 'WinRate': np.random.uniform(50, 65), 'Trades': np.random.randint(10, 40)},
        {'Strategy': 'RSI(14)', 'Return': np.random.uniform(-0.2, 0.8), 'Sharpe': np.random.uniform(0.2, 0.7), 'Sortino': np.random.uniform(0.3, 0.9), 'MaxDD': -np.random.uniform(5, 10), 'WinRate': np.random.uniform(48, 58), 'Trades': np.random.randint(30, 80)},
        {'Strategy': 'Combined', 'Return': np.random.uniform(0.8, 1.8), 'Sharpe': np.random.uniform(1.0, 2.0), 'Sortino': np.random.uniform(1.2, 2.5), 'MaxDD': -np.random.uniform(6, 12), 'WinRate': np.random.uniform(55, 70), 'Trades': np.random.randint(15, 60)},
    ]

    return pd.DataFrame(strategies)


# ============================================================================
# LAYOUT
# ============================================================================

app.layout = html.Div([
    # Header
    html.Div([
        html.H1('Crypto Trading Research Dashboard', style={'margin': '0'}),
        html.P('Strategy Backtesting & Analytics Platform', style={'color': '#8b949e', 'margin': '5px 0 0 0'})
    ], className='header'),

    # Controls
    html.Div([
        html.Div([
            html.Label('Symbol', style={'display': 'block', 'margin-bottom': '5px'}),
            dcc.Dropdown(
                id='symbol-selector',
                options=[
                    {'label': 'BTCUSDT (Bitcoin)', 'value': 'BTCUSDT'},
                    {'label': 'ETHUSDT (Ethereum)', 'value': 'ETHUSDT'},
                    {'label': 'SOLUSDT (Solana)', 'value': 'SOLUSDT'},
                    {'label': 'DOGEUSDT (Dogecoin)', 'value': 'DOGEUSDT'},
                    {'label': 'BNBUSDT (BNB)', 'value': 'BNBUSDT'}
                ],
                value='BTCUSDT',
                style={'width': '180px'}
            )
        ]),

        html.Div([
            html.Label('Timeframe', style={'display': 'block', 'margin-bottom': '5px'}),
            dcc.Dropdown(
                id='timeframe-selector',
                options=[
                    {'label': '1 Hour', 'value': '1h'},
                    {'label': '4 Hours', 'value': '4h'},
                    {'label': '1 Day', 'value': '1d'}
                ],
                value='1d',
                style={'width': '150px'}
            )
        ]),

        html.Div([
            html.Label('Date Range', style={'display': 'block', 'margin-bottom': '5px'}),
            dcc.DatePickerRange(
                id='date-range',
                start_date=datetime.now() - timedelta(days=365),
                end_date=datetime.now(),
                style={'background': '#21262d'}
            )
        ]),

        html.Div([
            html.Label('Strategy', style={'display': 'block', 'margin-bottom': '5px'}),
            dcc.Dropdown(
                id='strategy-selector',
                options=[
                    {'label': 'All Strategies', 'value': 'all'},
                    {'label': 'MA Crossover', 'value': 'ma'},
                    {'label': 'RSI', 'value': 'rsi'},
                    {'label': 'MACD', 'value': 'macd'},
                    {'label': 'Bollinger Bands', 'value': 'bb'}
                ],
                value='all',
                style={'width': '180px'}
            )
        ]),

        html.Button('Refresh', id='refresh-btn', n_clicks=0,
                   style={'background': '#238636', 'color': 'white', 'border': 'none',
                          'padding': '10px 20px', 'border-radius': '8px', 'cursor': 'pointer'})
    ], className='controls'),

    # Metrics Cards
    html.Div(id='metrics-container', children=[
        html.Div([
            html.Div('Total Return', className='metric-label'),
            html.Div('+1.0%', id='metric-return', className='metric-value positive'),
        ], className='card metric'),

        html.Div([
            html.Div('Sharpe Ratio', className='metric-label'),
            html.Div('0.02', id='metric-sharpe', className='metric-value neutral'),
        ], className='card metric'),

        html.Div([
            html.Div('Max Drawdown', className='metric-label'),
            html.Div('-9.5%', id='metric-dd', className='metric-value negative'),
        ], className='card metric'),

        html.Div([
            html.Div('Win Rate', className='metric-label'),
            html.Div('67%', id='metric-winrate', className='metric-value positive'),
        ], className='card metric'),
    ], style={'display': 'flex', 'gap': '20px', 'flex-wrap': 'wrap'}),

    # Price Chart
    html.Div([
        html.H3('Price Chart', style={'margin': '0 0 15px 0'}),
        dcc.Graph(id='price-chart', style={'height': '400px'})
    ], className='chart-container'),

    # Strategy Comparison
    html.Div([
        html.H3('Strategy Comparison', style={'margin': '0 0 15px 0'}),
        dcc.Graph(id='comparison-chart', style={'height': '300px'})
    ], className='chart-container'),

    # Strategy Results Table
    html.Div([
        html.H3('Strategy Results', style={'margin': '0 0 15px 0'}),
        html.Div(id='results-table')
    ], className='chart-container'),

    # Footer
    html.Div([
        html.P('Crypto Trading Research Platform - For Research Purposes Only',
               style={'text-align': 'center', 'color': '#8b949e', 'font-size': '12px'}),
        html.P('NOT FINANCIAL ADVICE. Trading involves risk of loss.',
               style={'text-align': 'center', 'color': '#f85149', 'font-size': '11px'})
    ]),

    # Store for data
    dcc.Store(id='data-store', data={}),
    dcc.Interval(id='auto-refresh', interval=60000, n_intervals=0)
])


# ============================================================================
# CALLBACKS
# ============================================================================

@app.callback(
    [Output('price-chart', 'figure'),
     Output('comparison-chart', 'figure'),
     Output('results-table', 'children'),
     Output('metric-return', 'children'),
     Output('metric-sharpe', 'children'),
     Output('metric-dd', 'children'),
     Output('metric-winrate', 'children')],
    [Input('refresh-btn', 'n_clicks'),
     Input('symbol-selector', 'value'),
     Input('timeframe-selector', 'value')]
)
def update_dashboard(n_clicks, symbol, timeframe):
    """Update dashboard with new data"""

    # Load or generate data
    # Try to load from data directory (sibling to dashboard folder)
    data_dir = Path(__file__).parent.parent / 'data'
    csv_path = data_dir / f"{symbol}_{timeframe}.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path, parse_dates=['timestamp'])
        df = df.set_index('timestamp')
    else:
        df = generate_sample_data(symbol, 365)

    # Price Chart
    fig_price = go.Figure()

    # Candlestick
    fig_price.add_trace(go.Candlestick(
        x=df.index,
        open=df['open'],
        high=df['high'],
        low=df['low'],
        close=df['close'],
        increasing_line_color='#3fb950',
        decreasing_line_color='#f85149',
        name='Price'
    ))

    # Moving averages
    df['sma20'] = df['close'].rolling(20).mean()
    df['sma50'] = df['close'].rolling(50).mean()

    fig_price.add_trace(go.Scatter(
        x=df.index, y=df['sma20'], name='SMA 20',
        line=dict(color='#58a6ff', width=1)
    ))

    fig_price.add_trace(go.Scatter(
        x=df.index, y=df['sma50'], name='SMA 50',
        line=dict(color='#f0883e', width=1)
    ))

    fig_price.update_layout(
        template='plotly_dark',
        xaxis_rangeslider_visible=False,
        height=400,
        margin=dict(l=50, r=20, t=30, b=30),
        legend=dict(orientation='h', y=1.02, x=0)
    )

    # Strategy Comparison Chart
    results = get_strategy_results(symbol)

    fig_compare = go.Figure()

    colors = ['#3fb950' if r > 0 else '#f85149' for r in results['Return']]

    fig_compare.add_trace(go.Bar(
        x=results['Strategy'],
        y=results['Return'],
        marker_color=colors,
        text=results['Return'].apply(lambda x: f'{x:.1f}%'),
        textposition='outside'
    ))

    fig_compare.update_layout(
        template='plotly_dark',
        height=300,
        margin=dict(l=50, r=20, t=30, b=50),
        yaxis_title='Return (%)'
    )

    # Results Table
    table = html.Table([
        html.Thead(html.Tr([
            html.Th('Strategy'),
            html.Th('Return'),
            html.Th('Sharpe'),
            html.Th('Sortino'),
            html.Th('Max DD'),
            html.Th('Win Rate'),
            html.Th('Trades')
        ])),
        html.Tbody([
            html.Tr([
                html.Td(row['Strategy']),
                html.Td(f"{row['Return']:.1f}%",
                        style={'color': '#3fb950' if row['Return'] > 0 else '#f85149'}),
                html.Td(f"{row['Sharpe']:.2f}"),
                html.Td(f"{row['Sortino']:.2f}"),
                html.Td(f"{row['MaxDD']:.1f}%",
                        style={'color': '#f85149'}),
                html.Td(f"{row['WinRate']:.0f}%"),
                html.Td(str(row['Trades']))
            ]) for _, row in results.iterrows()
        ])
    ])

    # Metrics
    best = results.iloc[0]
    return_ = f"{best['Return']:+.1f}%"
    sharpe = f"{best['Sharpe']:.2f}"
    dd = f"{best['MaxDD']:.1f}%"
    winrate = f"{best['WinRate']:.0f}%"

    # Color based on values
    return_class = 'positive' if best['Return'] > 0 else 'negative'
    dd_class = 'negative'

    return (
        fig_price,
        fig_compare,
        table,
        html.Span(return_, className=f'metric-value {return_class}'),
        html.Span(sharpe, className='metric-value neutral'),
        html.Span(dd, className=f'metric-value {dd_class}'),
        html.Span(winrate, className='metric-value positive')
    )


# ============================================================================
# RUN
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*60)
    print("  CRYPTO TRADING RESEARCH DASHBOARD")
    print("="*60)
    print("\n  Opening dashboard at: http://127.0.0.1:8050")
    print("  Press Ctrl+C to stop\n")
    app.run(debug=False, port=8050)
