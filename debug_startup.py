
import asyncio
import logging
import sys
import os

# Setup basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("debug_startup")

try:
    from strategy_engine import StrategyEngine
    from data_handler import DataHandler
    import queue
except ImportError as e:
    logger.error(f"Import error: {e}")
    sys.exit(1)

async def test_startup():
    logger.info("Testing StrategyEngine startup...")
    
    # Mock queues
    gui_queues = {
        "volatile": queue.Queue(),
        "focus": queue.Queue(),
        "log": queue.Queue(),
        "db_signal_queue": queue.Queue(),
        "tracker_start_queue": queue.Queue(),
        "db_update_queue": queue.Queue(),
        "perf_update_queue": queue.Queue(),
        "tracker_gui_update": queue.Queue(),
        "telegram_queue": queue.Queue()
    }
    
    raw_ticker_queue = asyncio.Queue()
    kline_queue = asyncio.Queue()
    depth_queue = asyncio.Queue()
    agg_trade_queue = asyncio.Queue()
    new_signal_db_queue = asyncio.Queue()
    
    # Mock DataHandler
    data_handler = DataHandler(raw_ticker_queue, kline_queue, depth_queue, agg_trade_queue)
    
    # Initialize StrategyEngine
    engine = StrategyEngine(
        data_handler=data_handler,
        raw_ticker_queue=raw_ticker_queue,
        kline_queue=kline_queue,
        depth_queue=depth_queue,
        gui_queues=gui_queues,
        new_signal_db_queue=new_signal_db_queue
    )
    
    logger.info("StrategyEngine created. Initializing...")
    try:
        # This is where we expect it to crash if config is bad
        success = await engine.initialize()
        if success:
            logger.info("✅ StrategyEngine initialized successfully!")
        else:
            logger.error("❌ StrategyEngine initialization failed (returned False).")
            
    except Exception as e:
        logger.exception(f"❌ CRASH during initialization: {e}")

if __name__ == "__main__":
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(test_startup())
