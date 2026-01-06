# ============================================================
# NEXUS PRO - Desktop Dashboard (Tkinter)
# ============================================================
# Native desktop GUI for Nexus Pro
# Modern UI with CustomTkinter
# ============================================================

import customtkinter as ctk
import threading
import time
import queue
from datetime import datetime
import asyncio
from typing import Dict, List
import sys

# Add current path to sys.path to ensure imports work
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import NexusPro
from config import settings

# Global Styles
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("dark-blue")

import logging

class QueueHandler(logging.Handler):
    def __init__(self, log_queue):
        super().__init__()
        self.log_queue = log_queue

    def emit(self, record):
        msg = self.format(record)
        self.log_queue.put(msg)

class NexusDashboard(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        # Setup Logging to Queue
        self.log_queue = queue.Queue()
        self.queue_handler = QueueHandler(self.log_queue)
        self.queue_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s', datefmt='%H:%M:%S'))
        
        # Root logger setup
        root_logger = logging.getLogger()
        root_logger.addHandler(self.queue_handler)
        root_logger.setLevel(logging.INFO)

        self.title("NEXUS PRO | AI Trading Bot")
        self.geometry("1100x700")
        
        # Grid layout
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        
        # --- Sidebar (Controls) ---
        self.sidebar = ctk.CTkFrame(self, width=200, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        
        self.logo_label = ctk.CTkLabel(self.sidebar, text="NEXUS PRO\nTrading Bot", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))
        
        self.status_label = ctk.CTkLabel(self.sidebar, text="STATUS: OFFLINE", text_color="red")
        self.status_label.grid(row=1, column=0, padx=20, pady=10)
        
        self.start_btn = ctk.CTkButton(self.sidebar, text="START BOT", command=self.start_bot, fg_color="green", hover_color="darkgreen")
        self.start_btn.grid(row=2, column=0, padx=20, pady=10)
        
        self.stop_btn = ctk.CTkButton(self.sidebar, text="STOP BOT", command=self.stop_bot, fg_color="red", hover_color="darkred", state="disabled")
        self.stop_btn.grid(row=3, column=0, padx=20, pady=10)
        
        # Stats in sidebar
        self.stats_frame = ctk.CTkFrame(self.sidebar)
        self.stats_frame.grid(row=4, column=0, padx=10, pady=20, sticky="ew")
        
        self.stats_labels = {}
        for i, key in enumerate(["Signals", "Trades", "Win Rate", "PnL"]):
            lbl = ctk.CTkLabel(self.stats_frame, text=f"{key}: 0")
            lbl.pack(pady=5)
            self.stats_labels[key] = lbl

        # --- Main Area ---
        self.main_frame = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)
        self.main_frame.grid_rowconfigure(1, weight=1)
        self.main_frame.grid_columnconfigure(0, weight=1)

        # 1. Signals Feed
        self.feed_label = ctk.CTkLabel(self.main_frame, text="Real-time Signal Feed", font=ctk.CTkFont(size=16, weight="bold"))
        self.feed_label.grid(row=0, column=0, sticky="w", pady=(0, 10))
        
        self.signals_scroll = ctk.CTkScrollableFrame(self.main_frame, label_text="Latest Signals")
        self.signals_scroll.grid(row=1, column=0, sticky="nsew")
        
        # 2. Log Console
        self.log_label = ctk.CTkLabel(self.main_frame, text="System Logs", font=ctk.CTkFont(size=16, weight="bold"))
        self.log_label.grid(row=2, column=0, sticky="w", pady=(20, 10))
        
        self.log_box = ctk.CTkTextbox(self.main_frame, height=150)
        self.log_box.grid(row=3, column=0, sticky="ew")
        self.log_box.configure(state="disabled")
        
        # Bot Threading
        self.bot_thread = None
        self.bot = None
        self.loop = None
        
        # Update Loop
        self.after(100, self.update_ui)

    def log(self, message):
        """Add message to log queue"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_queue.put(f"[{timestamp}] {message}")

    def update_ui(self):
        """Process specific GUI updates"""
        # Logs
        while not self.log_queue.empty():
            msg = self.log_queue.get()
            self.log_box.configure(state="normal")
            self.log_box.insert("end", msg + "\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")
            
        # Stats polling (if bot running)
        if self.bot and self.bot._running:
            try:
                stats = self.bot.risk_manager.get_daily_stats()
                self.stats_labels["Signals"].configure(text=f"Signals: {self.bot.signals_today}")
                self.stats_labels["Trades"].configure(text=f"Trades: {stats['trades']}")
                self.stats_labels["Win Rate"].configure(text=f"Win Rate: {stats['win_rate']*100:.1f}%")
                self.stats_labels["PnL"].configure(text=f"PnL: {stats['pnl']:.2f} USDT")
                
                # Check paused status
                status_text = "STATUS: PAUSED (RISK)" if stats['is_paused'] else "STATUS: ONLINE"
                color = "orange" if stats['is_paused'] else "green"
                self.status_label.configure(text=status_text, text_color=color)
            except Exception:
                pass
            
        self.after(500, self.update_ui)

    def start_bot(self):
        if self.bot_thread and self.bot_thread.is_alive():
            return
            
        self.log("Starting Nexus Pro engine...")
        self.start_btn.configure(state="disabled", fg_color="gray")
        self.stop_btn.configure(state="normal", fg_color="red")
        self.status_label.configure(text="STATUS: STARTING...", text_color="yellow")
        
        self.bot_thread = threading.Thread(target=self._run_bot_process, daemon=True)
        self.bot_thread.start()
        
    def stop_bot(self):
        if self.bot:
            self.log("Stopping bot...")
            self.bot._running = False
            asyncio.run_coroutine_threadsafe(self.bot.stop(), self.loop)
            
            self.status_label.configure(text="STATUS: STOPPING...", text_color="orange")
            self.start_btn.configure(state="normal", fg_color="green")
            self.stop_btn.configure(state="disabled", fg_color="gray")

    def _run_bot_process(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        
        self.bot = NexusPro()
        
        try:
            self.loop.run_until_complete(self.bot.start())
        except Exception as e:
            self.log(f"Bot crash: {e}")
        finally:
            # self.loop.close()
            self.log("Bot stopped.")

if __name__ == "__main__":
    app = NexusDashboard()
    app.mainloop()
