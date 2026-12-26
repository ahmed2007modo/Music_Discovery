import json
from pathlib import Path

# Write empty songs list
songs_path = Path("data/songs.json")
songs_path.write_text(json.dumps([], indent=2) + "\n", encoding="utf-8")
print("Wrote empty songs.json")

# Write minimal catalog with no songs
catalog = {
    "genres": {},
    "artists": {},
    "albums": {},
    "producers": {},
    "labels": {"user": "User Provided"},
}
catalog_path = Path("data/catalog.json")
catalog_path.write_text(
    json.dumps(catalog, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
print("Wrote minimal catalog.json")

# Verify
s = json.load(open(songs_path, encoding="utf-8"))
c = json.load(open(catalog_path, encoding="utf-8"))
print("Songs:", len(s))
print("Catalog: {} artists, {} albums".format(len(c["artists"]), len(c["albums"])))
