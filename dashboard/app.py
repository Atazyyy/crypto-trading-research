"""
Dashboard Application - Plotly Dash
Real-time monitoring and analytics dashboard
"""

import dash
from dash import dcc, html, callback, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import time
from loguru import logger

from core.config import config
from core.logger import logger as app_logger

# Initialize Dash app
app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.DARKLY,
        "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css"
    ],
    title="Crypto Trading Research Dashboard"
)

# Suppress callbacks exceptions
app.config.suppress_callback_exceptions = True


# =============================================================================
# LAYOUT COMPONENTS
# =============================================================================

def header_component():
    """Dashboard header"""
    return dbc.Navbar(
        dbc.Container([
            dbc.NavbarBrand([
                html.I(className="fas fa-chart-line me-2"),
                "Crypto Trading Research Dashboard"
            ], className="ms-2 fs-4 fw-bold"),

            dbc.Nav([
                dbc.NavLink("Overview", href="#", id="nav-overview", active=True),
                dbc.NavLink("Backtest", href="#", id="nav-backtest"),
                dbc.NavLink("Live Trading", href="#", id="nav-live"),
                dbc.NavLink("Research", href="#", id="nav-research"),
            ], className="ms-auto", navbar=True)
        ]),
        color="dark",
        dark=True,
        className="mb-4"
    )


def symbol_selector():
    """Symbol selection dropdown"""
    return dbc.Row([
        dbc.Col([
            dbc.Label("Symbol"),
            dcc.Dropdown(
                id='symbol-selector',
                options=[
                    {'label': 'BTC/USDT', 'value': 'BTCUSDT'},
                    {'label': 'ETH/USDT', 'value': 'ETHUSDT'},
                    {'label': 'BNB/USDT', 'value': 'BNBUSDT'},
                    {'label': 'SOL/USDT', 'value': 'SOLUSDT'},
                    {'label': 'DOGE/USDT', 'value': 'DOGEUSDT'},
                ],
                value='BTCUSDT',
                clearable=False,
                className="mb-3"
            )
        ], width=3),

        dbc.Col([
            dbc.Label("Timeframe"),
            dcc.Dropdown(
                id='timeframe-selector',
                options=[
                    {'label': '1 Minute', 'value': '1m'},
                    {'label': '5 Minutes', 'value': '5m'},
                    {'label': '15 Minutes', 'value': '15m'},
                    {'label': '1 Hour', 'value': '1h'},
                    {'label': '4 Hours', 'value': '4h'},
                    {'label': '1 Day', 'value': '1d'},
                ],
                value='1h',
                clearable=False,
                className="mb-3"
            )
        ], width=3),

        dbc.Col([
            dbc.Label("Strategy"),
            dcc.Dropdown(
                id='strategy-selector',
                options=[
                    {'label': 'MA Crossover', 'value': 'ma_crossover'},
                    {'label': 'RSI', 'value': 'rsi'},
                    {'label': 'MACD', 'value': 'macd'},
                    {'label': 'Bollinger Bands', 'value': 'bollinger'},
                    {'label': 'Ensemble', 'value': 'ensemble'},
                ],
                value='ma_crossover',
                clearable=False,
                className="mb-3"
            )
        ], width=3),

        dbc.Col([
            dbc.Label("Date Range"),
            dcc.DatePickerRange(
                id='date-range',
                start_date=datetime.now() - timedelta(days=90),
                end_date=datetime.now(),
                className="mb-3"
            )
        ], width=3)
    ], className="mb-4")


def metrics_cards():
    """Performance metrics cards"""
    return dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H6("Total Return", className="text-muted mb-1"),
                    html.H3(id='metric-return', children="0.00%", className="text-success mb-0")
                ])
            ], className="h-100")
        ], width=3),

        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H6("Sharpe Ratio", className="text-muted mb-1"),
                    html.H3(id='metric-sharpe', children="0.00", className="mb-0")
                ])
            ], className="h-100")
        ], width=3),

        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H6("Max Drawdown", className="text-muted mb-1"),
                    html.H3(id='metric-drawdown', children="0.00%", className="text-danger mb-0")
                ])
            ], className="h-100")
        ], width=3),

        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H6("Win Rate", className="text-muted mb-1"),
                    html.H3(id='metric-winrate', children="0.00%", className="text-info mb-0")
                ])
            ], className="h-100")
        ], width=3)
    ], className="mb-4")


def price_chart():
    """Main price chart with candlesticks"""
    return dcc.Graph(
        id='price-chart',
        config={
            'displayModeBar': True,
            'scrollZoom': True,
            'responsive': True
        },
        style={'height': '500px'}
    )


def equity_chart():
    """Equity curve chart"""
    return dcc.Graph(
        id='equity-chart',
        config={
            'displayModeBar': False,
            'responsive': True
        },
        style={'height': '300px'}
    )


def trades_table():
    """Recent trades table"""
    return dbc.Card([
        dbc.CardHeader("Recent Trades"),
        dbc.CardBody([
            html.Div(
                id='trades-table',
                children=[
                    dbc.Table([
                        html.Thead(
                            html.Tr([
                                html.Th("Time"),
                                html.Th("Side"),
                                html.Th("Entry"),
                                html.Th("Exit"),
                                html.Th("PnL"),
                                html.Th("Status")
                            ])
                        ),
                        html.Tbody(id='trades-tbody')
                    ], bordered=True, hover=True, responsive=True)
                ]
            )
        ])
    ], className="mb-4")


def strategy_comparison():
    """Strategy comparison chart"""
    return dbc.Card([
        dbc.CardHeader("Strategy Comparison"),
        dbc.CardBody([
            dcc.Graph(
                id='comparison-chart',
                config={'displayModeBar': False}
            )
        ])
    ])


def trades_distribution():
    """Win/Loss distribution chart"""
    return dbc.Card([
        dbc.CardHeader("Trade Distribution"),
        dbc.CardBody([
            dcc.Graph(
                id='distribution-chart',
                config={'displayModeBar': False}
            )
        ])
    ])


def correlation_matrix():
    """Feature correlation matrix"""
    return dbc.Card([
        dbc.CardHeader("Feature Correlation"),
        dbc.CardBody([
            dcc.Graph(
                id='correlation-chart',
                config={'displayModeBar': False}
            )
        ])
    ])


def control_buttons():
    """Control buttons for backtesting"""
    return dbc.Row([
        dbc.Col([
            dbc.Button(
                [html.I(className="fas fa-play me-2"), "Run Backtest"],
                id='btn-run-backtest',
                color="success",
                className="me-2"
            )
        ], width="auto"),

        dbc.Col([
            dbc.Button(
                [html.I(className="fas fa-sync me-2"), "Refresh Data"],
                id='btn-refresh',
                color="primary",
                className="me-2"
            )
        ], width="auto"),

        dbc.Col([
            dbc.Button(
                [html.I(className="fas fa-download me-2"), "Export Results"],
                id='btn-export',
                color="secondary"
            )
        ], width="auto"),

        dbc.Col([
            dcc.Loading(
                id="loading",
                type="circle",
                children=html.Div(id="loading-output")
            )
        ], width="auto")
    ], className="mb-4")


def signal_indicator():
    """Current signal indicator"""
    return dbc.Card([
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.H6("Current Signal", className="text-muted mb-2"),
                    html.H2(
                        id='signal-value',
                        children="HOLD",
                        className="text-warning mb-0"
                    )
                ], width=4),

                dbc.Col([
                    html.H6("Confidence", className="text-muted mb-2"),
                    dbc.Progress(
                        id='signal-confidence',
                        value=50,
                        color="success",
                        className="mb-0",
                        style={"height": "20px"}
                    )
                ], width=4),

                dbc.Col([
                    html.H6("Position", className="text-muted mb-2"),
                    html.H4(
                        id='position-value',
                        children="FLAT",
                        className="mb-0"
                    )
                ], width=4)
            ])
        ])
    ], className="mb-4")


# =============================================================================
# MAIN LAYOUT
# =============================================================================

app.layout = dbc.Container([
    header_component(),

    dbc.Container([
        symbol_selector(),
        signal_indicator(),
        metrics_cards(),
        control_buttons(),

        dbc.Tabs([
            dbc.Tab([
                dbc.Row([
                    dbc.Col([price_chart()], width=8),
                    dbc.Col([
                        strategy_comparison(),
                        html.Br(),
                        trades_distribution()
                    ], width=4)
                ], className="mb-4")
            ], label="Charts & Analysis"),

            dbc.Tab([
                dbc.Row([
                    dbc.Col([
                        dbc.Card([
                            dbc.CardHeader("Backtest Settings"),
                            dbc.CardBody([
                                dbc.Row([
                                    dbc.Col([
                                        dbc.Label("Initial Capital"),
                                        dbc.Input(
                                            id='initial-capital',
                                            type="number",
                                            value=10000
                                        )
                                    ], width=6),

                                    dbc.Col([
                                        dbc.Label("Commission %"),
                                        dbc.Input(
                                            id='commission',
                                            type="number",
                                            value=0.1,
                                            step=0.01
                                        )
                                    ], width=6)
                                ]),

                                dbc.Row([
                                    dbc.Col([
                                        dbc.Label("Slippage %"),
                                        dbc.Input(
                                            id='slippage',
                                            type="number",
                                            value=0.05,
                                            step=0.01
                                        )
                                    ], width=6),

                                    dbc.Col([
                                        dbc.Label("Leverage"),
                                        dbc.Input(
                                            id='leverage',
                                            type="number",
                                            value=1,
                                            min=1,
                                            max=100
                                        )
                                    ], width=6)
                                ])
                            ])
                        ])
                    ], width=4),

                    dbc.Col([
                        dbc.Card([
                            dbc.CardHeader("Strategy Parameters"),
                            dbc.CardBody([
                                html.Div(id='strategy-params')
                            ])
                        ])
                    ], width=8)
                ]),

                html.Br(),

                dbc.Row([
                    dbc.Col([equity_chart()], width=12)
                ])
            ], label="Backtest Configuration"),

            dbc.Tab([
                dbc.Row([
                    dbc.Col([trades_table()], width=12)
                ])
            ], label="Trade History"),

            dbc.Tab([
                dbc.Row([
                    dbc.Col([correlation_matrix()], width=12)
                ])
            ], label="Feature Analysis")
        ])
    ]),

    # Hidden components
    dcc.Interval(
        id='auto-refresh',
        interval=30 * 1000,  # Refresh every 30 seconds
        n_intervals=0
    ),

    dcc.Store(id='backtest-results', data={}),
    dcc.Store(id='current-data', data={})

], fluid=True)


# =============================================================================
# CALLBACKS
# =============================================================================

@app.callback(
    [Output('price-chart', 'figure'),
     Output('metrics-cards', 'children')],
    [Input('symbol-selector', 'value'),
     Input('timeframe-selector', 'value'),
     Input('date-range', 'start_date'),
     Input('date-range', 'end_date'),
     Input('btn-refresh', 'n_clicks')]
)
def update_price_chart(symbol, timeframe, start_date, end_date, n_clicks):
    """Update price chart with candlesticks"""

    # Generate sample data for demonstration
    # In production, fetch from database or API
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    n = len(dates)

    np.random.seed(42)
    base_price = 30000 if 'BTC' in symbol else 2000
    returns = np.random.randn(n) * 0.02
    prices = base_price * np.exp(np.cumsum(returns))

    # Generate OHLCV
    data = pd.DataFrame({
        'timestamp': dates,
        'open': prices * (1 + np.random.randn(n) * 0.005),
        'high': prices * (1 + np.abs(np.random.randn(n)) * 0.01),
        'low': prices * (1 - np.abs(np.random.randn(n)) * 0.01),
        'close': prices,
        'volume': np.random.randint(1000, 10000, n)
    })

    # Create candlestick chart
    fig = go.Figure(data=[
        go.Candlestick(
            x=data['timestamp'],
            open=data['open'],
            high=data['high'],
            low=data['low'],
            close=data['close'],
            increasing_line_color='#26a69a',
            decreasing_line_color='#ef5350',
            name='Price'
        )
    ])

    # Add volume bars
    fig.add_trace(
        go.Bar(
            x=data['timestamp'],
            y=data['volume'],
            marker_color='rgba(100, 100, 100, 0.3)',
            name='Volume',
            yaxis='y2'
        )
    )

    fig.update_layout(
        title=f'{symbol} Price Chart ({timeframe})',
        yaxis_title='Price (USD)',
        xaxis_rangeslider_visible=False,
        template='plotly_dark',
        yaxis2=dict(
            title='Volume',
            overlaying='y',
            side='right',
            showgrid=False
        ),
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='right',
            x=1
        )
    )

    return fig


@app.callback(
    [Output('metric-return', 'children'),
     Output('metric-sharpe', 'children'),
     Output('metric-drawdown', 'children'),
     Output('metric-winrate', 'children')],
    [Input('btn-run-backtest', 'n_clicks')]
)
def update_metrics(n_clicks):
    """Update performance metrics"""

    # Sample metrics - in production calculate from backtest
    total_return = np.random.uniform(-20, 50)
    sharpe = np.random.uniform(0.5, 3.0)
    drawdown = np.random.uniform(5, 25)
    winrate = np.random.uniform(40, 70)

    return [
        f"{total_return:.2f}%",
        f"{sharpe:.2f}",
        f"-{drawdown:.2f}%",
        f"{winrate:.1f}%"
    ]


@app.callback(
    Output('equity-chart', 'figure'),
    [Input('btn-run-backtest', 'n_clicks'),
     Input('initial-capital', 'value')]
)
def update_equity_chart(n_clicks, initial_capital):
    """Update equity curve chart"""

    # Sample equity curve
    days = 90
    dates = pd.date_range(end=datetime.now(), periods=days, freq='D')

    np.random.seed(42)
    equity = initial_capital * (1 + np.cumsum(np.random.randn(days) * 0.02))

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=dates,
        y=equity,
        mode='lines',
        fill='tozeroy',
        fillcolor='rgba(38, 166, 154, 0.2)',
        line_color='#26a69a',
        name='Equity'
    ))

    # Add benchmark
    benchmark = initial_capital * (1 + np.cumsum(np.random.randn(days) * 0.015))
    fig.add_trace(go.Scatter(
        x=dates,
        y=benchmark,
        mode='lines',
        line=dict(color='gray', dash='dash'),
        name='Buy & Hold'
    ))

    fig.update_layout(
        title='Equity Curve',
        xaxis_title='Date',
        yaxis_title='Equity (USD)',
        template='plotly_dark',
        hovermode='x unified'
    )

    return fig


@app.callback(
    [Output('signal-value', 'children'),
     Output('signal-confidence', 'value'),
     Output('signal-confidence', 'color')],
    [Input('auto-refresh', 'n_intervals')]
)
def update_signal(n_intervals):
    """Update current signal indicator"""

    # Simulated signal - in production use actual model
    signals = ['BUY', 'SELL', 'HOLD', 'STRONG BUY', 'STRONG SELL']
    colors = ['success', 'danger', 'warning', 'success', 'danger']

    idx = np.random.randint(0, len(signals))
    confidence = np.random.uniform(50, 99)

    return signals[idx], confidence, colors[idx]


@app.callback(
    Output('trades-tbody', 'children'),
    [Input('btn-run-backtest', 'n_clicks')]
)
def update_trades_table(n_clicks):
    """Update trades table"""

    # Sample trades
    trades = []
    for i in range(10):
        side = np.random.choice(['LONG', 'SHORT'])
        pnl = np.random.uniform(-100, 200)
        color = 'success' if pnl > 0 else 'danger'

        trades.append(html.Tr([
            html.Td(datetime.now().strftime('%Y-%m-%d %H:%M')),
            html.Td(side),
            html.Td(f"${np.random.uniform(30000, 35000):.2f}"),
            html.Td(f"${np.random.uniform(30000, 35000):.2f}"),
            html.Td(f"${pnl:.2f}", className=f'text-{color}'),
            html.Td([
                html.Span(
                    "Closed" if abs(pnl) > 10 else "Open",
                    className=f"badge bg-{'success' if abs(pnl) > 10 else 'warning'}"
                )
            ])
        ]))

    return trades


# =============================================================================
# RUN APP
# =============================================================================

def run_dashboard(debug: bool = False, port: int = 8050):
    """Run the dashboard server"""
    logger.info(f"Starting dashboard on port {port}")
    app.run_server(debug=debug, port=port, host='0.0.0.0')


if __name__ == '__main__':
    run_dashboard(debug=True)
