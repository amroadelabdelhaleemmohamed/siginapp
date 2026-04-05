import json

file_path = r"c:\Users\amro adel\Desktop\figer\Finger_Sign_Recognition_for_Mobile_Translation_Using_ArASL (1).ipynb"

with open(file_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

for cell in nb.get("cells", []):
    if cell.get("cell_type") == "code":
        source = cell.get("source", [])
        for i, line in enumerate(source):
            if line.strip() == "!pip -q install kagglehub":
                source[i] = "%pip install -q kagglehub\n"
            elif "!pip" in line:
                source[i] = line.replace("!pip", "%pip")

with open(file_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)
    f.write("\n")

print("Notebook properly patched!")
