import tkinter as tk
from tkinter import ttk, messagebox
import json
import os

CONFIG_PATH = "config.json"

class FilterEditorWindow:
    def __init__(self, parent):
        self.window = tk.Toplevel(parent)
        self.window.title("Filtre Ayarları")
        self.window.geometry("400x500")
        self.window.resizable(False, False)
        
        # Stil
        style = ttk.Style()
        style.configure("TCheckbutton", font=("Segoe UI", 10))
        style.configure("TLabel", font=("Segoe UI", 10))
        
        self.config_data = {}
        self.check_vars = {}
        
        self._create_ui()
        self._load_config()

    def _create_ui(self):
        # Başlık
        header_frame = tk.Frame(self.window, bg="#2c3e50", height=60)
        header_frame.pack(fill="x")
        
        lbl_title = tk.Label(header_frame, text="🛡️ Aktif Filtreler", 
                             font=("Segoe UI", 14, "bold"), bg="#2c3e50", fg="white")
        lbl_title.pack(pady=15)
        
        # Açıklama
        lbl_desc = tk.Label(self.window, text="Hangi güvenlik önlemleri aktif olsun?", 
                            font=("Segoe UI", 9), fg="gray")
        lbl_desc.pack(pady=10)
        
        # Filtre Listesi (Scrollable)
        self.frame_filters = tk.Frame(self.window)
        self.frame_filters.pack(fill="both", expand=True, padx=20, pady=5)
        
        # Butonlar
        btn_frame = tk.Frame(self.window)
        btn_frame.pack(fill="x", pady=20, padx=20)
        
        btn_save = tk.Button(btn_frame, text="💾 KAYDET", command=self._save_config,
                             bg="#27ae60", fg="white", font=("Segoe UI", 10, "bold"),
                             height=2, relief="flat", cursor="hand2")
        btn_save.pack(fill="x")

    def _load_config(self):
        try:
            if os.path.exists(CONFIG_PATH):
                with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
                    self.config_data = json.load(f)
                
                enabled_features = self.config_data.get("enabled_features", {})
                
                # Mevcut checkboxları temizle
                for widget in self.frame_filters.winfo_children():
                    widget.destroy()
                
                # İsim eşleştirmeleri (Daha anlaşılır olması için)
                friendly_names = {
                    "SMART_LEARNING_ENABLED": "🧠 Akıllı Öğrenme (Smart Learning)",
                    "FILTER_STOCH_ENABLED": "📉 Stochastic Filtresi (Aşırı Alım/Satım)",
                    "FILTER_PRICE_DIST_ENABLED": "📏 Fiyat Mesafesi (Destek/Direnç)",
                    "FILTER_VOLATILITY_RSI_ENABLED": "⚡ Volatilite & RSI Kilidi",
                    "FILTER_CORR_TREND_ENABLED": "🔗 BTC Korelasyonu & Trend",
                    "FILTER_RISK_MGT_ENABLED": "🛡️ Risk Yönetimi (ATR/BB)",
                    "ENABLE_RF_MODEL": "🌲 Random Forest Modeli (Ekstra Zeka)"
                }
                
                # Checkboxları oluştur
                for key, value in enabled_features.items():
                    var = tk.BooleanVar(value=value)
                    self.check_vars[key] = var
                    
                    text = friendly_names.get(key, key)
                    cb = ttk.Checkbutton(self.frame_filters, text=text, variable=var)
                    cb.pack(anchor="w", pady=5)
                    
            else:
                messagebox.showerror("Hata", "config.json bulunamadı!")
                
        except Exception as e:
            messagebox.showerror("Hata", f"Config yüklenirken hata: {e}")

    def _save_config(self):
        try:
            # Değerleri güncelle
            if "enabled_features" not in self.config_data:
                self.config_data["enabled_features"] = {}
                
            for key, var in self.check_vars.items():
                self.config_data["enabled_features"][key] = var.get()
            
            # Kaydet
            with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
                json.dump(self.config_data, f, indent=4, ensure_ascii=False)
                
            messagebox.showinfo("Başarılı", "✅ Ayarlar kaydedildi!\nDeğişikliklerin tam etkili olması için botu yeniden başlatmanız önerilir.")
            self.window.destroy()
            
        except Exception as e:
            messagebox.showerror("Hata", f"Kaydederken hata: {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = FilterEditorWindow(root)
    root.mainloop()
