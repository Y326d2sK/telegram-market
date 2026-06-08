import logging
import asyncio
from datetime import datetime
import pandas as pd
import ta
import ccxt.pro as ccxtpro  # For WebSockets (Microprice)
import ccxt.async_support as ccxtasync  # For REST data
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Application, CommandHandler, ContextTypes, CallbackQueryHandler

# Configure logging
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', level=logging.INFO
)
logger = logging.getLogger(__name__)

# Configurable Credentials & Constants
TELEGRAM_BOT_TOKEN = "YOUR_TELEGRAM_BOT_TOKEN"
DEFAULT_SYMBOL = "BTC/USDT"


# --- 1. STATEFUL PAPER TRADING ENGINE ---
class PaperWallet:
    def __init__(self, initial_usdt: float = 10000.0):
        self.balances = {"USDT": initial_usdt}
        self.trade_history = []
        self.is_hft_active = False
        self.target_symbol = DEFAULT_SYMBOL

    def get_balance(self, asset: str) -> float:
        return self.balances.get(asset, 0.0)

    def execute_market_order(self, side: str, symbol: str, price: float, usdt_allocation: float = 1000.0):
        """Simulates immediate high-frequency order fills with basic slippage adjustment."""
        base, quote = symbol.split('/')
        
        if side == "BUY":
            # Apply 0.05% synthetic high-frequency slippage/fee
            fill_price = price * 1.0005 
            if self.balances.get(quote, 0) >= usdt_allocation:
                amount_to_buy = usdt_allocation / fill_price
                self.balances[quote] -= usdt_allocation
                self.balances[base] = self.balances.get(base, 0.0) + amount_to_buy
                
                trade = {"timestamp": datetime.utcnow(), "side": "BUY", "price": fill_price, "amount": amount_to_buy, "cost": usdt_allocation}
                self.trade_history.append(trade)
                return trade
        
        elif side == "SELL":
            fill_price = price * 0.9995
            base_balance = self.balances.get(base, 0.0)
            if base_balance > 0.0001:  # Check if asset exists to sell
                usdt_received = base_balance * fill_price
                self.balances[quote] = self.balances.get(quote, 0.0) + usdt_received
                self.balances[base] = 0.0
                
                trade = {"timestamp": datetime.utcnow(), "side": "SELL", "price": fill_price, "amount": base_balance, "cost": usdt_received}
                self.trade_history.append(trade)
                return trade
        return None


# Global tracking database for user portfolios
user_wallets = {}


# --- 2. MULTI-STRATEGY QUANT CORE ---
class CryptoAnalyzer:
    def __init__(self):
        # Using CCXT Pro for sub-second WebSocket order book data
        self.exchange_ws = ccxtpro.binance({'enableRateLimit': True})
        self.exchange_rest = ccxtasync.binance({'enableRateLimit': True})

    async def get_microprice(self, symbol: str) -> dict:
        """
        Calculates the real-time order book Microprice & Imbalance.
        Microprice = (Bid_Price * Ask_Size + Ask_Price * Bid_Size) / (Bid_Size + Ask_Size)
        """
        try:
            # Fetch the top of the order book via WebSocket/REST
            order_book = await self.exchange_ws.watch_order_book(symbol, limit=5)
            
            if not order_book['bids'] or not order_book['asks']:
                return {"mid_price": 0, "microprice": None, "imbalance": 0, "spread": 0}

            bid_p, bid_s = order_book['bids'][0][0], order_book['bids'][0][1]
            ask_p, ask_s = order_book['asks'][0][0], order_book['asks'][0][1]

            # Calculate metrics
            denominator = bid_s + ask_s
            microprice = ((bid_p * ask_s) + (ask_p * bid_s)) / denominator if denominator > 0 else bid_p
            imbalance = (bid_s - ask_s) / denominator if denominator > 0 else 0

            return {
                "mid_price": (bid_p + ask_p) / 2,
                "microprice": microprice,
                "imbalance": imbalance,
                "spread": ask_p - bid_p
            }
        except Exception as e:
            logger.error(f"Error calculating microprice: {e}")
            # Fallback to standard ticker if WS fails
            ticker = await self.exchange_rest.fetch_ticker(symbol)
            return {"mid_price": ticker['last'], "microprice": ticker['last'], "imbalance": 0, "spread": 0}

    async def fetch_candles(self, symbol: str, timeframe: str, limit: int = 100) -> pd.DataFrame:
        """Fetches historical candlestick data and formats it into a Pandas DataFrame."""
        ohlcv = await self.exchange_rest.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        return df

    def apply_strategies(self, df: pd.DataFrame) -> dict:
        """
        Multi-strategy execution on historical timeframes.
        Strategy 1: EMA Cross (Trend)
        Strategy 2: RSI Overbought/Oversold (Mean Reversion)
        """
        if len(df) < 30:
            return {"trend": "Neutral", "rsi_signal": "Neutral", "close": 0}

        # Calculate Indicators
        df['ema_fast'] = ta.trend.ema_indicator(df['close'], window=9)
        df['ema_slow'] = ta.trend.ema_indicator(df['close'], window=21)
        df['rsi'] = ta.momentum.rsi(df['close'], window=14)

        last_row = df.iloc[-1]

        # Strategy 1: Trend Prediction via EMA
        if last_row['ema_fast'] > last_row['ema_slow']:
            trend = "🐂 Bullish (EMA Cross)"
        elif last_row['ema_fast'] < last_row['ema_slow']:
            trend = "🐻 Bearish (EMA Cross)"
        else:
            trend = "🤷 Neutral"

        # Strategy 2: RSI Prediction
        if last_row['rsi'] < 30:
            rsi_sig = "🟢 Buy (Oversold)"
        elif last_row['rsi'] > 70:
            rsi_sig = "🔴 Sell (Overbought)"
        else:
            rsi_sig = f"Neutral ({last_row['rsi']:.1f})"

        return {
            "trend": trend,
            "rsi_signal": rsi_sig,
            "close": last_row['close']
        }

    async def evaluate_hft_signals(self, symbol: str) -> str:
        """
        Matrix Strategy Aggregator: Evaluates Microprice Imbalance (Instant),
        1-Minute Candlesticks (Scalping Momentum), and 15-Minute Candlesticks (Trend Filter).
        """
        try:
            # 1. High-frequency Order Book Imbalance Metric
            mp = await self.get_microprice(symbol)
            
            # 2. Multi-Timeframe Data Ingestion
            df_1m = await self.fetch_candles(symbol, '1m', limit=50)
            df_15m = await self.fetch_candles(symbol, '15m', limit=50)

            # Short-Term Momentum Processing
            df_1m['rsi'] = ta.momentum.rsi(df_1m['close'], window=7)
            # Higher-Timeframe Trend Tracking
            df_15m['ema_fast'] = ta.trend.ema_indicator(df_15m['close'], window=9)
            df_15m['ema_slow'] = ta.trend.ema_indicator(df_15m['close'], window=21)

            last_rsi = df_1m['rsi'].iloc[-1]
            macro_bullish = df_15m['ema_fast'].iloc[-1] > df_15m['ema_slow'].iloc[-1]
            
            # 3. Decision Matrix (HFT Confluence Rule)
            # Buy Engine: Order book skewed heavily to bids, 1m oversold bounce, filtered by 15m macro upward trend
            if mp['imbalance'] > 0.4 and last_rsi < 35 and macro_bullish:
                return "BUY"
            # Sell Engine: Order book skewed to asks, 1m overbought exhaustion, or macro breakdown
            elif mp['imbalance'] < -0.4 and last_rsi > 65:
                return "SELL"
            elif not macro_bullish and mp['imbalance'] < -0.2:
                return "SELL"
                
            return "HOLD"
        except Exception as e:
            logger.error(f"Error evaluating metrics: {e}")
            return "HOLD"

    async def fetch_onchain_data(self, asset: str) -> dict:
        """
        Fetches mock On-Chain Data. 
        In production, substitute this with queries to Glassnode, IntoTheBlock, or Dune APIs.
        """
        return {
            "net_flow_24h": "-1,420 BTC (Exchange Outflow / Accumulation)",
            "active_addresses_change": "+4.2% (Network Growth)",
            "mvrv_z_score": "1.85 (Fair Value Zone)"
        }

    async def close(self):
        await self.exchange_ws.close()
        await self.exchange_rest.close()


# Instantiate Global Shared Quant Core Analyzer
analyzer = CryptoAnalyzer()


# --- 3. TELEGRAM BOT HANDLERS & COMMANDS ---

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Greets users and provides menu options."""
    await update.message.reply_text(
        "👋 **Welcome to the Quantum Quant Forecasting & Trading Bot!**\n\n"
        "🤖 **Available Frameworks:**\n"
        "📈 `/forecast <symbol>` - Run multi-timeframe analytical predictions & order book metrics.\n"
        "💳 `/papertrading` - Initialize stateful algorithmic paper executions via High-Frequency engine metrics.\n\n"
        "_*Example:* `/forecast ETH/USDT` (Default targets: BTC/USDT)_",
        parse_mode="Markdown"
    )


async def forecast(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Asynchronously generates analytics snapshots across orderbook, momentum, and macro vectors."""
    symbol = DEFAULT_SYMBOL
    if context.args:
        symbol = context.args[0].upper()
        if "/" not in symbol and len(symbol) <= 5:
            symbol = f"{symbol}/USDT"

    status_message = await update.message.reply_text(f"🔍 Analyzing `{symbol}` across multiple dimensions... Please wait.", parse_mode="Markdown")

    try:
        # 1. Fetch Real-time Orderbook Microprice
        mp_data = await analyzer.get_microprice(symbol)
        
        # 2. Fetch Multi-Timeframe Strategy Predictors
        df_15m = await analyzer.fetch_candles(symbol, timeframe='15m')
        strat_15m = analyzer.apply_strategies(df_15m)

        df_4h = await analyzer.fetch_candles(symbol, timeframe='4h')
        strat_4h = analyzer.apply_strategies(df_4h)

        # 3. Fetch Asset On-Chain Data
        base_asset = symbol.split('/')[0]
        onchain = await analyzer.fetch_onchain_data(base_asset)

        # Build Response Interface
        msg = (
            f"📊 **ANALYSIS REPORT: {symbol}**\n"
            f"🕒 _Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC_\n"
            f"----------------------------------------\n\n"
            
            f"⚡ **⚡ MOMENTARY ORDER BOOK (MICROPRICE)**\n"
            f"• **Mid-Price:** `{mp_data.get('mid_price', 0):,.2f}`\n"
            f"• **Microprice:** `{mp_data.get('microprice', 0):,.2f}`\n"
            f"• **Book Imbalance:** `{mp_data.get('imbalance', 0):+.4f}`\n"
            f"• **Spread:** `{mp_data.get('spread', 0):.2f}`\n"
            f"_(Microprice filters out temporary bid/ask volume walls to project micro-trends)_\n\n"
            
            f"📈 **🕒 MULTI-TIMEFRAME PREDICTIONS & STRATEGIES**\n"
            f"**[15-Minute Horizon (Scalping)]**\n"
            f"• Trend Indicator: {strat_15m['trend']}\n"
            f"• Momentum (RSI): {strat_15m['rsi_signal']}\n\n"
            
            f"**[4-Hour Horizon (Swing)]**\n"
            f"• Trend Indicator: {strat_4h['trend']}\n"
            f"• Momentum (RSI): {strat_4h['rsi_signal']}\n"
            f"----------------------------------------\n\n"
            
            f"⛓️ **🌐 ON-CHAIN METRICS ({base_asset})**\n"
            f"• **Exchange Netflow (24h):** `{onchain['net_flow_24h']}`\n"
            f"• **Active Addresses:** `{onchain['active_addresses_change']}`\n"
            f"• **MVRV Z-Score:** `{onchain['mvrv_z_score']}`\n\n"
            
            f"💡 *Disclaimer: Forecasts are algorithmic interpretations of data and do not constitute financial advice.*"
        )

        await status_message.edit_text(msg, parse_mode="Markdown")

    except Exception as e:
        logger.error(f"Error handling forecast command: {e}")
        await status_message.edit_text(f"❌ An error occurred while parsing data for `{symbol}`. Ensure the asset syntax matches `BASE/QUOTE` format (e.g., BTC/USDT).", parse_mode="Markdown")


async def papertrading(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Draws portfolio execution panel inside the chat workspace."""
    user_id = update.effective_user.id
    
    if user_id not in user_wallets:
        user_wallets[user_id] = PaperWallet(initial_usdt=10000.0)
    
    wallet = user_wallets[user_id]
    base, quote = wallet.target_symbol.split('/')
    
    # Check current market valuation
    ticker = await analyzer.exchange_rest.fetch_ticker(wallet.target_symbol)
    current_price = ticker['last']
    total_equity = wallet.get_balance(quote) + (wallet.get_balance(base) * current_price)

    msg = (
        f"💳 **QUANT PAPER TRADING ACCOUNT**\n\n"
        f"⚙️ **Status:** {'🟢 Engine Execution Active' if wallet.is_hft_active else '🔴 Engine Powered Down'}\n"
        f"🎯 **Target Pair:** `{wallet.target_symbol}`\n\n"
        f"💰 **Balances:**\n"
        f"• Wallet {quote}: `{wallet.get_balance(quote):,.2f} USDT`\n"
        f"• Wallet {base}: `{wallet.get_balance(base):.4f} {base}`\n"
        f"💵 **Total Portfolio Equity:** `{total_equity:,.2f} USDT`\n\n"
        f"⚡ _The automation schema uses sub-second microprice imbalance tracking backed by multi-timeframe RSI and EMA systems._"
    )

    keyboard = [
        [
            InlineKeyboardButton("▶️ Start HFT Engine", callback_data="start_hft"),
            InlineKeyboardButton("⏸️ Stop HFT Engine", callback_data="stop_hft")
        ],
        [
            InlineKeyboardButton("🔄 Reset ($10,000 USDT)", callback_data="reset_wallet"),
            InlineKeyboardButton("📜 Execution Logs", callback_data="view_history")
        ]
    ]
    
    await update.message.reply_text(msg, reply_markup=InlineKeyboardMarkup(keyboard), parse_mode="Markdown")


async def handle_buttons(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Processes interactive callback navigation trees."""
    query = update.callback_query
    await query.answer()
    user_id = query.from_user.id
    
    if user_id not in user_wallets:
        user_wallets[user_id] = PaperWallet()
    wallet = user_wallets[user_id]

    if query.data == "start_hft":
        if not wallet.is_hft_active:
            wallet.is_hft_active = True
            # Spawn the dedicated high frequency loop background worker task
            asyncio.create_task(hft_execution_worker(user_id, context))
            await query.edit_message_text("🟢 **HFT Algorithmic Engine Initialized.** Scanning order book state and multi-timeframe structures...", parse_mode="Markdown")
    
    elif query.data == "stop_hft":
        wallet.is_hft_active = False
        await query.edit_message_text("⏸️ **HFT Engine Deactivated.** All active orders halted.", parse_mode="Markdown")
        
    elif query.data == "reset_wallet":
        user_wallets[user_id] = PaperWallet(initial_usdt=10000.0)
        await query.edit_message_text("🔄 **Portfolio Reset Successfully.** Wallet re-collateralized with `10,000.00 USDT`.", parse_mode="Markdown")
        
    elif query.data == "view_history":
        if not wallet.trade_history:
            await query.edit_message_text("📜 No trades executed in this session yet.", parse_mode="Markdown")
            return
        
        history_lines = []
        for t in wallet.trade_history[-5:]:  # Show last 5 logs
            history_lines.append(f"• `{t['side']}` {t['amount']:.4f} at `{t['price']:,.2f}`")
        
        log_msg = "📜 **LAST 5 HFT EXECUTIONS:**\n\n" + "\n".join(history_lines)
        await query.edit_message_text(log_msg, parse_mode="Markdown")


# --- 4. HIGH-FREQUENCY BACKGROUND EXECUTION ENGINE ---
async def hft_execution_worker(user_id: int, context: ContextTypes.DEFAULT_TYPE):
    """
    Independent asynchronous execution loop iterating continuously 
    to scan orderbook velocities and execute structural paper matching.
    """
    wallet = user_wallets.get(user_id)
    if not wallet:
        return

    while wallet.is_hft_active:
        try:
            symbol = wallet.target_symbol
            # 1. Fetch signal compilation matrix
            signal = await analyzer.evaluate_hft_signals(symbol)
            
            # 2. Extract current pricing via microprice structure
            mp_data = await analyzer.get_microprice(symbol)
            execution_price = mp_data['microprice']

            if not execution_price:
                await asyncio.sleep(3)
                continue

            if signal == "BUY" and wallet.get_balance("USDT") >= 1000:
                trade = wallet.execute_market_order("BUY", symbol, execution_price, usdt_allocation=2000)
                if trade:
                    await context.bot.send_message(
                        chat_id=user_id,
                        text=f"🤖 **HFT AUTOMATION FILL: BUY**\n• Asset: `{symbol}`\n• Price: `{trade['price']:,.2f}`\n• Amount: `{trade['amount']:.5f}`\n• Reason: `Orderbook Bid Aggression + 1M Oversold + 15M Bullish Structural Trend`",
                        parse_mode="Markdown"
                    )

            elif signal == "SELL" and wallet.get_balance(symbol.split('/')[0]) > 0.0001:
                trade = wallet.execute_market_order("SELL", symbol, execution_price)
                if trade:
                    await context.bot.send_message(
                        chat_id=user_id,
                        text=f"🤖 **HFT AUTOMATION FILL: SELL**\n• Asset: `{symbol}`\n• Price: `{trade['price']:,.2f}`\n• Received: `{trade['cost']:,.2f} USDT`\n• Reason: `Ask book dominance or shorter momentum decay exhaustion.`",
                        parse_mode="Markdown"
                    )

        except Exception as e:
            logger.error(f"Critical anomaly within HFT background loop: {e}")
        
        # High Frequency Iteration Loop Cadence Delay (scan every 3 seconds)
        await asyncio.sleep(3)


# --- 5. APPLICATION RUNTIME MATRIX ---
def main():
    """Initializes and runs the consolidated Telegram Bot ecosystem."""
    if TELEGRAM_BOT_TOKEN == "YOUR_TELEGRAM_BOT_TOKEN":
        print("Error: Update the TELEGRAM_BOT_TOKEN parameter value string before executing.")
        return

    # Build bot application instance context framework
    application = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    # Route Command Request Endpoints
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("forecast", forecast))
    application.add_handler(CommandHandler("papertrading", papertrading))
    
    # Handle Callback Queries from inline button selections
    application.add_handler(CallbackQueryHandler(handle_buttons))

    print("🤖 Quantum Quant Framework System Core Engine Online.")
    print("Press Ctrl+C to terminate application execution loops.")
    
    # Execute loop pooling engine
    application.run_polling()


if __name__ == "__main__":
    main()
