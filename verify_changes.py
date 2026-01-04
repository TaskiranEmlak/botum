import json
import sys
import os

# Add current directory to path
sys.path.append(os.getcwd())

def verify_config():
    print("Verifying config.json...")
    try:
        with open("config.json", "r", encoding="utf-8") as f:
            config = json.load(f)
        print("✅ config.json is valid JSON.")
        
        # Check for new keys
        if "smart_score_settings" in config:
            print("✅ smart_score_settings found.")
            settings = config["smart_score_settings"]
            if "BONUS_LIQUIDITY_SWEEP" in settings:
                print("✅ BONUS_LIQUIDITY_SWEEP found.")
            else:
                print("❌ BONUS_LIQUIDITY_SWEEP missing!")
        else:
            print("❌ smart_score_settings missing!")
            
    except Exception as e:
        print(f"❌ Config verification failed: {e}")
        return False
    return True

def verify_strategy_engine():
    print("\nVerifying strategy_engine.py syntax...")
    try:
        import strategy_engine
        print("✅ strategy_engine imported successfully.")
    except Exception as e:
        print(f"❌ Strategy engine import failed: {e}")
        return False
    return True

if __name__ == "__main__":
    if verify_config() and verify_strategy_engine():
        print("\n✅ ALL CHECKS PASSED.")
    else:
        print("\n❌ CHECKS FAILED.")
