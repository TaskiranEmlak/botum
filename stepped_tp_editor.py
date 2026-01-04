"""
Stepped TP Config Editor - Basit yapılandırma editörü
"""
import tkinter as tk
from tkinter import ttk, messagebox
import json
import os

class SteppedTPEditorWindow:
    def __init__(self, parent):
        self.root = tk.Toplevel(parent)
        self.root.title("Stepped TP Ayarları")
        self.root.geometry("500x400")
        self.config_file = "config.json"
        
        self.config = self.load_config()
        self.create_ui()
        
    def load_config(self):
        """Config dosyasını yükle"""
        if os.path.exists(self.config_file):
            with open(self.config_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}
    
    def save_config(self):
        """Config dosyasını kaydet"""
        try:
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, indent=4, ensure_ascii=False)
            messagebox.showinfo("Başarılı", "Ayarlar kaydedildi!\nBotu yeniden başlatın.")
        except Exception as e:
            messagebox.showerror("Hata", f"Kaydetme hatası: {e}")
    
    def create_ui(self):
        """Arayüzü oluştur"""
        # Ana frame
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Başlık
        title = ttk.Label(main_frame, text="Kademeli TP (Stepped Trailing TP) Ayarları", 
                         font=('Arial', 14, 'bold'))
        title.pack(pady=(0, 20))
        
        # Açıklama
        info = ttk.Label(main_frame, 
                        text="SL sabit kalır, sadece TP yukarı çekilir.\n"
                             "Fiyat bir seviyeyi geçtiğinde TP o seviyeye çekilir.",
                        justify=tk.LEFT)
        info.pack(pady=(0, 20))
        
        # Aktif/Pasif
        enabled_frame = ttk.Frame(main_frame)
        enabled_frame.pack(fill=tk.X, pady=10)
        
        ttk.Label(enabled_frame, text="Stepped TP Aktif:").pack(side=tk.LEFT)
        self.enabled_var = tk.BooleanVar(
            value=self.config.get('filters', {}).get('STEPPED_TRAILING_ENABLED', False)
        )
        ttk.Checkbutton(enabled_frame, variable=self.enabled_var).pack(side=tk.LEFT, padx=10)
        
        # Seviyeler
        levels_frame = ttk.Frame(main_frame)
        levels_frame.pack(fill=tk.X, pady=10)
        
        ttk.Label(levels_frame, text="Seviyeler (virgülle ayırın):").pack(anchor=tk.W)
        
        self.levels_var = tk.StringVar(
            value=self.config.get('filters', {}).get('STEPPED_TRAILING_LEVELS', '1.0, 1.2, 1.5, 1.8, 2.0')
        )
        levels_entry = ttk.Entry(levels_frame, textvariable=self.levels_var, width=40)
        levels_entry.pack(fill=tk.X, pady=5)
        
        ttk.Label(levels_frame, text="Örnek: 0.8, 1.0, 1.5, 2.0, 2.5", 
                 foreground='gray').pack(anchor=tk.W)
        
        # Trailing Stop uyarısı
        warning_frame = ttk.Frame(main_frame)
        warning_frame.pack(fill=tk.X, pady=20)
        
        warning = ttk.Label(warning_frame, 
                           text="⚠️ Stepped TP aktifken Normal Trailing Stop'u kapatın!",
                           foreground='orange', font=('Arial', 10, 'bold'))
        warning.pack()
        
        trailing_enabled = self.config.get('filters', {}).get('TRAILING_STOP_ENABLED', False)
        self.trailing_var = tk.BooleanVar(value=trailing_enabled)
        
        trailing_check = ttk.Checkbutton(warning_frame, 
                                        text="Normal Trailing Stop",
                                        variable=self.trailing_var)
        trailing_check.pack(pady=5)
        
        # Nasıl çalışır
        how_frame = ttk.LabelFrame(main_frame, text="Nasıl Çalışır?", padding=10)
        how_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        how_text = tk.Text(how_frame, height=8, wrap=tk.WORD, font=('Arial', 9))
        how_text.pack(fill=tk.BOTH, expand=True)
        
        how_text.insert('1.0', 
            "1. İşlem açılır → SL sabit (örn: -%1.0)\n"
            "2. Fiyat %1.0 kar yapar → TP %1.0 olur\n"
            "3. Fiyat %1.3'e çıkar → TP %1.2 olur\n"
            "4. Fiyat geri %1.2'ye düşer → Kapanır (SUCCESS)\n"
            "5. Fiyat %1.5'e çıkar → TP %1.5 olur\n"
            "6. Fiyat %2.0'a ulaşır → TP %2.0 olur\n\n"
            "Her seviyeyi geçtikçe TP o seviyeye sabitlenir."
        )
        how_text.config(state='disabled')
        
        # Kaydet butonu
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=10)
        
        save_btn = ttk.Button(button_frame, text="💾 Kaydet ve Kapat", 
                             command=self.save_and_close, 
                             style='success.TButton')
        save_btn.pack(side=tk.RIGHT)
        
        cancel_btn = ttk.Button(button_frame, text="❌ İptal", 
                               command=self.root.destroy)
        cancel_btn.pack(side=tk.RIGHT, padx=5)
    
    def save_and_close(self):
        """Ayarları kaydet ve kapat"""
        try:
            # Seviyeleri parse et ve doğrula
            levels_str = self.levels_var.get().strip()
            levels = [float(x.strip()) for x in levels_str.split(',')]
            
            if not levels:
                messagebox.showerror("Hata", "En az bir seviye girmelisiniz!")
                return
            
            # Config'i güncelle
            if 'filters' not in self.config:
                self.config['filters'] = {}
            
            self.config['filters']['STEPPED_TRAILING_ENABLED'] = self.enabled_var.get()
            self.config['filters']['STEPPED_TRAILING_LEVELS'] = levels_str
            self.config['filters']['TRAILING_STOP_ENABLED'] = self.trailing_var.get()
            
            self.save_config()
            self.root.destroy()
            
        except ValueError:
            messagebox.showerror("Hata", "Geçersiz seviye formatı!\nÖrnek: 1.0, 1.2, 1.5")
    
    def run(self):
        """Pencereyi çalıştır"""
        self.root.mainloop()

if __name__ == "__main__":
    root = tk.Tk()
    editor = SteppedTPEditorWindow(root)
    root.mainloop()
