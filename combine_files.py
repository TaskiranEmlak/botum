import os

# List of files to combine
files_to_combine = [
    "strategy_engine.py",
    "freqai_adapter.py",
    "god_mode_brain.py",
    "nexus_ai.py",
    "omega_scalper.py",
    "signal_tracker.py",
    "market_intelligence.py"
]

output_path = r"c:\Users\Windows\Desktop\NeuroBot_Core_Codebase.txt"

try:
    with open(output_path, "w", encoding="utf-8") as outfile:
        outfile.write("NEUROBOT X - CORE SOURCE CODE\n")
        outfile.write("==============================\n\n")
        
        for filename in files_to_combine:
            if os.path.exists(filename):
                outfile.write(f"\n\n{'='*50}\n")
                outfile.write(f"FILE: {filename}\n")
                outfile.write(f"{'='*50}\n\n")
                
                try:
                    with open(filename, "r", encoding="utf-8") as infile:
                        outfile.write(infile.read())
                    print(f"Added {filename}")
                except Exception as e:
                    outfile.write(f"Error reading file: {e}\n")
                    print(f"Error reading {filename}: {e}")
            else:
                print(f"File not found: {filename}")
                outfile.write(f"\n\nFILE NOT FOUND: {filename}\n\n")

    print(f"Successfully created {output_path}")

except Exception as e:
    print(f"Critical error: {e}")
